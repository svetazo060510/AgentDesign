"""Вузли Human-in-the-Loop (HITL): hitl_gate (interrupt) та hitl_execute (ідемпотентне виконання)."""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import ValidationError

from tools import DEFAULT_DB_PATH, SubmitApplicationInput, submit_application_idempotent

# Набір ризикових інструментів, які завжди потребують підтвердження людини
RISKY_TOOLS: set[str] = {"submit_application"}

# Максимум повторних запитів interrupt() при fail-safe reject
MAX_EDIT_RETRIES = 2


def hitl_gate_node(state: dict[str, Any]) -> dict[str, Any]:
    """Вузол зупинки перед ризиковою дією.

    Не містить жодних викликів LLM чи побічних ефектів до interrupt():
    при Command(resume=...) LangGraph перезапускає лише цей вузол із початку.
    """
    pending = state.get("pending_tool_call")
    if not pending:
        return {"hitl_decision": None}

    tool_name = pending["name"]
    original_args = dict(pending.get("args") or {})
    last_error: str | None = None

    # Початковий interrupt + до MAX_EDIT_RETRIES повторних спроб при невалідному edit
    for attempt in range(MAX_EDIT_RETRIES + 1):
        payload: dict[str, Any] = {
            "action": tool_name,
            "args": original_args,
            "warning": "Незворотна дія: подача офіційної заявки зі сплатою реєстраційного збору.",
            "options": ["approve", "edit", "reject"],
        }
        if last_error:
            payload["validation_error"] = last_error
            payload["attempt"] = attempt

        response = interrupt(payload)

        if not isinstance(response, dict):
            return {
                "hitl_decision": {
                    "decision": "reject",
                    "reason": "Некоректний формат рішення оператора (fail-safe: відхилено).",
                }
            }

        decision = str(response.get("decision", "")).strip().lower()

        if decision == "approve":
            return {
                "hitl_decision": {
                    "decision": "approve",
                    "args": original_args,
                }
            }

        if decision == "reject":
            reason = str(response.get("reason") or "Відхилено оператором без зазначення причини.")
            return {
                "hitl_decision": {
                    "decision": "reject",
                    "reason": reason,
                }
            }

        if decision == "edit":
            updated_args = response.get("updated_args")
            if not isinstance(updated_args, dict):
                last_error = "Для рішення 'edit' потрібно передати словник 'updated_args'."
                continue

            merged_args = {**original_args, **updated_args}
            try:
                validated = SubmitApplicationInput(**merged_args)
                return {
                    "hitl_decision": {
                        "decision": "edit",
                        "args": validated.model_dump(),
                    }
                }
            except ValidationError as exc:
                first_msg = exc.errors()[0]["msg"]
                last_error = f"Помилка валідації відредагованих параметрів: {first_msg}"
                continue

        # Будь-яке невідоме значення decision -> fail-safe reject
        return {
            "hitl_decision": {
                "decision": "reject",
                "reason": f"Невідоме рішення '{decision}' (fail-safe: відхилено).",
            }
        }

    # Вичерпано спроби виправити невалідний edit -> fail-safe reject
    return {
        "hitl_decision": {
            "decision": "reject",
            "reason": f"Перевищено ліміт спроб редагування ({MAX_EDIT_RETRIES}). {last_error or ''}".strip(),
        }
    }


def make_hitl_execute_node(db_path: str = DEFAULT_DB_PATH):
    """Фабрика вузла hitl_execute із прив'язкою до шляху SQLite БД."""

    def hitl_execute_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
        """Виконує підтверджену дію (ідемпотентно) або фіксує відмову без виклику tool."""
        pending = state.get("pending_tool_call")
        decision_info = state.get("hitl_decision") or {"decision": "reject", "reason": "Рішення відсутнє."}
        results = list(state.get("results") or [])
        step_num = len(results) + 1
        next_step = state.get("current_step", 0) + 1

        if not pending:
            return {"pending_tool_call": None, "hitl_decision": None}

        decision = decision_info.get("decision", "reject")
        tool_name = pending["name"]

        if decision in ("approve", "edit"):
            thread_id = config.get("configurable", {}).get("thread_id", "default")
            idempotency_key = f"{thread_id}:{step_num}"
            final_args = decision_info.get("args") or pending.get("args") or {}

            tool_output = submit_application_idempotent(
                args=final_args,
                idempotency_key=idempotency_key,
                db_path=db_path,
            )
            entry = f"Крок {step_num} [HITL:{decision}] {tool_name}: {tool_output}"
            return {
                "current_step": next_step,
                "results": [*results, entry],
                "messages": [AIMessage(content=entry)],
                "pending_tool_call": None,
                "hitl_decision": None,
            }

        # Сценарій reject (або fail-safe): tool НЕ викликається, ставимо user_rejected=True
        reason = decision_info.get("reason", "Відхилено оператором.")
        entry = f"Крок {step_num} [HITL:reject] Дію {tool_name} скасовано. Причина: {reason}"
        return {
            "current_step": next_step,
            "results": [*results, entry],
            "messages": [AIMessage(content=entry)],
            "pending_tool_call": None,
            "hitl_decision": None,
            "user_rejected": True,
            "stop_reason": "user_rejected",
        }

    return hitl_execute_node