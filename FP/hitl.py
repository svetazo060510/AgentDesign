"""Human-in-the-Loop (HITL) гейт для ризикових дій (LangGraph interrupt + Command).

Забезпечує:
- сценарії approve / edit / reject;
- fail-closed перевірку SHA-256 відбитка (захист від підміни стану під час паузи);
- ідемпотентний реєстр обробників за tool_name з примусовим idempotency_key.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
import hmac
import inspect
import json
import logging
from typing import Any, Literal
import uuid

from langgraph.types import Command, interrupt

import config
import guardrails as gr

logger = logging.getLogger(__name__)

HITLAction = Literal["approve", "edit", "reject"]
VALID_HITL_ACTIONS: frozenset[str] = frozenset({"approve", "edit", "reject"})

# Службові поля, які не можна змінювати під час сценарію edit
PROTECTED_ARG_FIELDS: frozenset[str] = frozenset({"idempotency_key"})

# Дозволені поля для редагування людиною по кожному ризиковому інструменту
EDITABLE_FIELDS_BY_TOOL: dict[str, frozenset[str]] = {
    "submit_application": frozenset(
        {
            "university",
            "program",
            "applicant_name",
            "applicant_email",
            "gpa",
            "ielts",
        }
    ),
}

ToolHandler = Callable[..., Any] | Callable[..., Awaitable[Any]]


@dataclass(slots=True)
class HITLDecision:
    """Нормалізоване рішення оператора, отримане з Command(resume=...)."""

    action: HITLAction
    edited_args: dict[str, Any] = field(default_factory=dict)
    comment: str = ""
    fingerprint: str | None = None
    parse_error: str | None = None


def _fingerprint_payload(pending_action: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """Формує канонічну пару (payload, context_text) для SHA-256 відбитка."""
    payload = {
        "agent_name": pending_action.get("agent_name", ""),
        "tool_name": pending_action.get("tool_name", ""),
        "args": pending_action.get("args") or {},
        "idempotency_key": pending_action.get("idempotency_key", ""),
        "thread_id": pending_action.get("thread_id", ""),
        "tool_call_id": pending_action.get("tool_call_id", ""),
    }
    context_text = str(pending_action.get("context_text") or "")
    return payload, context_text


def compute_action_fingerprint(pending_action: Mapping[str, Any]) -> str:
    """Обчислює повний SHA-256 відбиток ризикової дії та її контексту."""
    payload, context_text = _fingerprint_payload(pending_action)
    return config.fingerprint(payload, context_text)


def build_pending_action(
    *,
    agent_name: str,
    tool_name: str,
    args: Mapping[str, Any],
    thread_id: str,
    tool_call_id: str | None = None,
    context_text: str = "",
) -> tuple[dict[str, Any], str]:
    """Готує канонічний словник pending_action та його SHA-256 відбиток для MASState."""
    clean_thread = (thread_id or "default").strip() or "default"
    clean_call_id = (tool_call_id or uuid.uuid4().hex[:12]).strip()
    idempotency_key = f"{clean_thread}:{clean_call_id}"

    clean_args = {
        k: v for k, v in (args or {}).items() if k not in PROTECTED_ARG_FIELDS
    }
    pending_action: dict[str, Any] = {
        "agent_name": (agent_name or "").strip(),
        "tool_name": (tool_name or "").strip(),
        "args": clean_args,
        "thread_id": clean_thread,
        "tool_call_id": clean_call_id,
        "idempotency_key": idempotency_key,
        "context_text": (context_text or "").strip(),
    }
    action_fp = compute_action_fingerprint(pending_action)
    return pending_action, action_fp


def verify_action_fingerprint(
    pending_action: Mapping[str, Any] | None,
    stored_fingerprint: str | None,
) -> tuple[bool, str]:
    """Fail-closed перевірка цілісності pending_action проти SHA-256 відбитка."""
    if not isinstance(pending_action, Mapping) or not pending_action:
        return False, "Відсутній pending_action для HITL-перевірки."
    if not isinstance(stored_fingerprint, str) or len(stored_fingerprint.strip()) != 64:
        return (
            False,
            "Відсутній або пошкоджений SHA-256 відбиток pending_action_fingerprint.",
        )

    actual_fp = compute_action_fingerprint(pending_action)
    if not hmac.compare_digest(actual_fp, stored_fingerprint.strip()):
        return (
            False,
            "Виявлено невідповідність SHA-256 відбитка "
            "(можлива підміна стану під час HITL-паузи).",
        )
    return True, actual_fp


def parse_hitl_decision(raw_decision: Any) -> HITLDecision:
    """Нормалізує відповідь з Command(resume=...) за принципом fail-closed."""
    if isinstance(raw_decision, str):
        action = raw_decision.strip().lower()
        if action in ("approve", "reject"):
            return HITLDecision(action=action)  # type: ignore[arg-type]
        return HITLDecision(
            action="reject",
            comment="Некоректна текстова команда HITL (fail-closed).",
            parse_error=f"Непідтримувана команда HITL: {raw_decision!r}",
        )

    if not isinstance(raw_decision, Mapping):
        return HITLDecision(
            action="reject",
            comment="Некоректний формат рішення HITL (fail-closed).",
            parse_error=(
                f"Очікувався dict або str, отримано {type(raw_decision).__name__}"
            ),
        )

    raw_action = str(raw_decision.get("action") or "").strip().lower()
    if raw_action not in VALID_HITL_ACTIONS:
        return HITLDecision(
            action="reject",
            comment="Невідома дія HITL (fail-closed).",
            parse_error=f"Неприпустиме значення action={raw_action!r}",
        )

    raw_edited = raw_decision.get("edited_args") or {}
    if raw_action == "edit":
        if not isinstance(raw_edited, Mapping) or not raw_edited:
            return HITLDecision(
                action="reject",
                comment=(
                    "Для сценарію edit потрібно передати непорожній словник "
                    "edited_args (fail-closed)."
                ),
                parse_error="Порожній або невалідний edited_args",
            )
    elif not isinstance(raw_edited, Mapping):
        raw_edited = {}

    raw_fp = raw_decision.get("fingerprint")
    clean_fp: str | None = None
    if raw_fp is not None:
        if not isinstance(raw_fp, str) or len(raw_fp.strip()) != 64:
            return HITLDecision(
                action="reject",
                comment="Некоректний формат fingerprint у рішенні HITL (fail-closed).",
                parse_error="Невалідний fingerprint",
            )
        clean_fp = raw_fp.strip()

    comment = str(raw_decision.get("comment") or "").strip()

    return HITLDecision(
        action=raw_action,  # type: ignore[arg-type]
        edited_args=dict(raw_edited),
        comment=comment,
        fingerprint=clean_fp,
    )


def build_resume_command(
    action: HITLAction,
    *,
    edited_args: Mapping[str, Any] | None = None,
    comment: str = "",
    action_fingerprint: str | None = None,
) -> Command:
    """Хелпер для формування Command(resume=...) у тестах і демо-сценаріях."""
    payload: dict[str, Any] = {"action": action, "comment": comment}
    if edited_args is not None:
        payload["edited_args"] = dict(edited_args)
    if action_fingerprint is not None:
        payload["fingerprint"] = action_fingerprint
    return Command(resume=payload)


def _normalize_tool_output(raw_result: Any) -> dict[str, Any]:
    """Приводить відповідь локального або MCP-інструмента до єдиного контракту."""
    if isinstance(raw_result, Mapping) and "status" in raw_result:
        return dict(raw_result)

    text = ""
    if isinstance(raw_result, str):
        text = raw_result.strip()
    elif isinstance(raw_result, list):
        parts: list[str] = []
        for item in raw_result:
            if isinstance(item, Mapping) and item.get("text"):
                parts.append(str(item["text"]))
            elif getattr(item, "text", None):
                parts.append(str(item.text))
            else:
                parts.append(str(item))
        text = "".join(parts).strip()
    elif raw_result is not None:
        text = str(raw_result).strip()

    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, Mapping) and "status" in parsed:
                return dict(parsed)
            return {"status": "ok", "data": parsed, "error": None, "hint": None}
        except json.JSONDecodeError:
            return {
                "status": "error",
                "data": None,
                "error": text,
                "hint": "Інструмент повернув текстову помилку або невалідний JSON.",
            }

    return {
        "status": "error",
        "data": None,
        "error": "Порожня відповідь обробника.",
        "hint": None,
    }


class RiskyToolRegistry:
    """Ідемпотентний реєстр обробників ризикових інструментів за tool_name."""

    def __init__(self) -> None:
        self._handlers: dict[str, ToolHandler] = {}
        self._executed_cache: dict[str, dict[str, Any]] = {}

    def register(self, tool_name: str, handler: ToolHandler) -> None:
        """Реєструє обробник для ризикового інструмента (лише з RISKY_TOOLS)."""
        clean_name = (tool_name or "").strip()
        if not gr.is_risky_tool(clean_name):
            raise ValueError(
                f"Інструмент '{clean_name}' не входить до guardrails.RISKY_TOOLS."
            )
        self._handlers[clean_name] = handler

    def register_langchain_tool(self, lc_tool: Any) -> None:
        """Реєструє LangChain/MCP StructuredTool (із методом ainvoke)."""
        name = getattr(lc_tool, "name", "")
        if not name:
            raise ValueError("Переданий інструмент не має атрибута .name.")

        async def _invoke(**kwargs: Any) -> Any:
            return await lc_tool.ainvoke(kwargs)

        self.register(name, _invoke)

    def has(self, tool_name: str) -> bool:
        return (tool_name or "").strip() in self._handlers

    async def execute(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Виконує зареєстрований ризиковий інструмент із захистом від повтору."""
        clean_name = (tool_name or "").strip()
        clean_key = (idempotency_key or "").strip()
        if not clean_key:
            return {
                "status": "error",
                "data": None,
                "error": "Відсутній обов'язковий idempotency_key.",
                "hint": "Передай непустий idempotency_key формату 'thread_id:tool_call_id'.",
            }

        handler = self._handlers.get(clean_name)
        if handler is None:
            return {
                "status": "error",
                "data": None,
                "error": (
                    f"Обробник для ризикового інструмента '{clean_name}' "
                    "не зареєстровано."
                ),
                "hint": "Зареєструй обробник у RiskyToolRegistry перед запуском графа.",
            }

        cache_key = f"{clean_name}:{clean_key}"
        if cache_key in self._executed_cache:
            cached = dict(self._executed_cache[cache_key])
            if isinstance(cached.get("data"), Mapping):
                cached["data"] = {**cached["data"], "idempotent_replay": True}
            return cached

        call_args = dict(args or {})
        call_args["idempotency_key"] = clean_key

        try:
            raw_res = handler(**call_args)
            if inspect.isawaitable(raw_res):
                raw_res = await raw_res
        except Exception as exc:
            logger.exception(
                "Помилка виконання ризикового інструмента '%s'", clean_name
            )
            return {
                "status": "error",
                "data": None,
                "error": f"Збій виконання '{clean_name}': {type(exc).__name__}: {exc}",
                "hint": "Перевір аргументи або стан зовнішнього сховища.",
            }

        normalized = _normalize_tool_output(raw_res)
        if normalized.get("status") == "ok":
            self._executed_cache[cache_key] = normalized
        return normalized


def _apply_edits(
    tool_name: str,
    original_args: Mapping[str, Any],
    edited_args: Mapping[str, Any],
) -> tuple[bool, dict[str, Any], str]:
    """Застосовує лише дозволені зміни до аргументів, відкидаючи захищені поля."""
    allowed_fields = EDITABLE_FIELDS_BY_TOOL.get(tool_name)
    if allowed_fields is None:
        return (
            False,
            {},
            f"Для інструмента '{tool_name}' редагування не налаштовано (fail-closed).",
        )

    forbidden = [
        k for k in edited_args if k in PROTECTED_ARG_FIELDS or k not in allowed_fields
    ]
    if forbidden:
        return (
            False,
            {},
            f"Заборонено змінювати поля {', '.join(sorted(forbidden))} для '{tool_name}'.",
        )

    merged = dict(original_args)
    for key, val in edited_args.items():
        if isinstance(val, str) and not val.strip():
            return False, {}, f"Поле '{key}' не може бути порожнім рядком."
        merged[key] = val
    return True, merged, "ok"


def _preview_args(args: Mapping[str, Any]) -> dict[str, Any]:
    """Аргументи для екрана підтвердження: повні, без маскування.

    Людина схвалює власні дані, тому має бачити саме те, що буде записано
    (інакше помилку в email неможливо помітити). Маскування діє там, де дані
    зберігаються або передаються далі: траєкторії, LangSmith, відповіді.
    """
    return dict(args)


def make_hitl_gate_node(
    registry: RiskyToolRegistry,
    *,
    on_event: Callable[[str, str, str], None] | None = None,
) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """Фабрика асинхронного вузла HITL із interrupt() та fail-closed контролем."""

    def _emit(action: str, decision: str, fp: str) -> None:
        if on_event is not None:
            on_event(action, decision, fp)

    def _blocked_update(
        reason: str,
        *,
        status: str = "blocked",
        fp: str = "",
        tool_name: str = "",
    ) -> dict[str, Any]:
        _emit(tool_name or "unknown", status, fp)
        return {
            "pending_action": None,
            "pending_action_fingerprint": "",
            "hitl_status": status,
            "hitl_result": {
                "status": status,
                "tool_name": tool_name,
                "reason": reason,
                "fingerprint": fp,
            },
            "final_answer": f"Дію заблоковано HITL-перевіркою: {reason}",
        }

    async def hitl_gate_node(state: dict[str, Any]) -> dict[str, Any]:
        pending_action = state.get("pending_action")
        stored_fp = state.get("pending_action_fingerprint")

        # 1. Fail-closed перевірка SHA-256 відбитка
        fp_ok, fp_or_err = verify_action_fingerprint(pending_action, stored_fp)
        if not fp_ok or not isinstance(pending_action, Mapping):
            tool_name = (
                str(pending_action.get("tool_name", ""))
                if isinstance(pending_action, Mapping)
                else ""
            )
            return _blocked_update(
                fp_or_err,
                status="blocked_tampered",
                fp=str(stored_fp or ""),
                tool_name=tool_name,
            )

        verified_fp = fp_or_err
        agent_name = str(pending_action.get("agent_name") or "")
        tool_name = str(pending_action.get("tool_name") or "")
        args = dict(pending_action.get("args") or {})
        idem_key = str(pending_action.get("idempotency_key") or "")

        # 2. Перевірка, що інструмент ризиковий і дозволений цьому агенту
        if not gr.is_risky_tool(tool_name):
            return _blocked_update(
                f"Інструмент '{tool_name}' не належить до переліку ризикових дій.",
                status="blocked_policy",
                fp=verified_fp,
                tool_name=tool_name,
            )

        perm = gr.check_tool_permission(agent_name, tool_name, args)
        if not perm.allowed:
            return _blocked_update(
                perm.reason,
                status="blocked_policy",
                fp=verified_fp,
                tool_name=tool_name,
            )

        # 3. Зупинка графа для підтвердження людиною
        review_payload = {
            "type": "hitl_approval_required",
            "agent_name": agent_name,
            "tool_name": tool_name,
            "args_preview": _preview_args(args),
            "editable_fields": sorted(
                EDITABLE_FIELDS_BY_TOOL.get(tool_name, frozenset())
            ),
            "allowed_actions": ["approve", "edit", "reject"],
            "fingerprint": verified_fp,
            "idempotency_key": idem_key,
            "message": (
                f"Агент '{agent_name}' запитує підтвердження ризикової дії "
                f"'{tool_name}'. Обери approve, edit або reject."
            ),
        }
        _emit(tool_name, "awaiting_approval", verified_fp)
        raw_decision = interrupt(review_payload)

        # 4. Розбір рішення людини (fail-closed)
        decision = parse_hitl_decision(raw_decision)
        if decision.parse_error:
            return _blocked_update(
                decision.parse_error,
                status="blocked_invalid_decision",
                fp=verified_fp,
                tool_name=tool_name,
            )
        if decision.fingerprint and not hmac.compare_digest(
            decision.fingerprint, verified_fp
        ):
            return _blocked_update(
                "Переданий у рішенні HITL відбиток не збігається з поточною дією.",
                status="blocked_tampered",
                fp=verified_fp,
                tool_name=tool_name,
            )

        if decision.action == "reject":
            reason = decision.comment or "Користувач відхилив дію."
            _emit(tool_name, "rejected", verified_fp)
            return {
                "pending_action": None,
                "pending_action_fingerprint": "",
                "hitl_status": "rejected",
                "hitl_result": {
                    "status": "rejected",
                    "tool_name": tool_name,
                    "reason": reason,
                    "fingerprint": verified_fp,
                },
                "final_answer": f"Подачу заявки скасовано: {reason}",
            }

        # 5. Застосування редагувань + повторна перевірка guardrails
        final_args = args
        edited = False
        if decision.action == "edit":
            edit_ok, merged_args, edit_err = _apply_edits(
                tool_name, args, decision.edited_args
            )
            if not edit_ok:
                return _blocked_update(
                    edit_err,
                    status="blocked_invalid_edit",
                    fp=verified_fp,
                    tool_name=tool_name,
                )
            edit_perm = gr.check_tool_permission(agent_name, tool_name, merged_args)
            if not edit_perm.allowed:
                return _blocked_update(
                    edit_perm.reason,
                    status="blocked_policy",
                    fp=verified_fp,
                    tool_name=tool_name,
                )
            final_args = merged_args
            edited = True

        # 6. Ідемпотентне виконання ризикового інструмента
        tool_result = await registry.execute(
            tool_name, final_args, idempotency_key=idem_key
        )
        updated_outputs = config.append_tool_output(
            state,
            tool_name=tool_name,
            canonical_args=final_args,
            parsed_result=tool_result,
            cache_hit=False,
        )

        outcome_status = (
            "executed_edited"
            if (tool_result.get("status") == "ok" and edited)
            else (
                "executed"
                if tool_result.get("status") == "ok"
                else "execution_error"
            )
        )
        _emit(tool_name, outcome_status, verified_fp)

        if tool_result.get("status") == "ok":
            data = tool_result.get("data") or {}
            app_id = data.get("application_id", "N/A")
            uni_name = data.get("university_name", final_args.get("university", ""))
            program = data.get("program", final_args.get("program", ""))
            answer = (
                f"Заявку підтверджено і зареєстровано (ID: {app_id}): "
                f"{uni_name}, програма «{program}»."
            )
        else:
            answer = (
                "Підтверджену дію не вдалося виконати: "
                f"{tool_result.get('error') or 'невідома помилка'}."
            )

        return {
            "pending_action": None,
            "pending_action_fingerprint": "",
            "hitl_status": outcome_status,
            "hitl_result": {
                "status": outcome_status,
                "tool_name": tool_name,
                "edited": edited,
                "fingerprint": verified_fp,
                "tool_result": tool_result,
            },
            "run_tool_outputs": updated_outputs,
            "final_answer": answer,
        }

    return hitl_gate_node



async def _demo_three_scenarios() -> None:
    """Демо approve / reject / edit на MCP-tool submit_application (без LLM і ключів)."""
    import sqlite3
    import tempfile
    from contextlib import AsyncExitStack
    from pathlib import Path

    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    import mas_langgraph as mas

    args = {
        "university": "tum", "program": "MSc Artificial Intelligence",
        "applicant_name": "Olena Koval", "applicant_email": "olena@example.com",
        "gpa": 3.7, "ielts": 7.5,
    }
    scenarios: list[tuple[str, dict[str, Any]]] = [
        ("approve", {}),
        ("reject", {"comment": "Ще не готовий мотиваційний лист"}),
        ("edit", {"edited_args": {"program": "MSc Data Science"}}),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        apps_db = Path(tmp) / "apps.db"
        async with AsyncExitStack() as stack:
            tools, _ = await mas.load_mcp_tools(apps_db, stack)
            registry = RiskyToolRegistry()
            registry.register_langchain_tool(tools["submit_application"])
            graph = StateGraph(mas.MASState)
            graph.add_node("approval_gate", make_hitl_gate_node(registry))
            graph.add_edge(START, "approval_gate")
            graph.add_edge("approval_gate", END)
            app = graph.compile(checkpointer=MemorySaver())

            for action, extra in scenarios:
                cfg = {"configurable": {"thread_id": f"hitl-{action}"}}
                pending, fp = build_pending_action(
                    agent_name="application_planner", tool_name="submit_application",
                    args=args, thread_id=f"hitl-{action}",
                )
                paused = await app.ainvoke(
                    {"pending_action": pending, "pending_action_fingerprint": fp}, cfg
                )
                print(f"\n=== {action.upper()} ===")
                print("interrupt():", paused["__interrupt__"][0].value["args_preview"])
                result = await app.ainvoke(
                    build_resume_command(action, action_fingerprint=fp, **extra), cfg
                )
                print("Command(resume) -> hitl_status:", result["hitl_status"])
                print(result["final_answer"])

        conn = sqlite3.connect(str(apps_db))
        try:
            rows = conn.execute("SELECT program FROM applications").fetchall()
        finally:
            conn.close()
        print("\nЗаписані заявки (reject не пише в БД):", [r[0] for r in rows])


if __name__ == "__main__":
    import asyncio

    logging.disable(logging.CRITICAL)
    asyncio.run(_demo_three_scenarios())
