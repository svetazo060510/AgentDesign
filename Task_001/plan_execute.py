"""Plan-and-Execute агент у LangGraph із SqliteSaver, вкладеним ReAct та HITL (interrupt_before)."""

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from config import call_with_retry
from data import DEFAULT_DB_PATH
from react_agent import run_react_agent
from safety import (
    MAX_REACT_STEPS,
    MAX_REPLANS,
    PLAN_TOTAL_TIMEOUT_SEC,
    REACT_TIMEOUT_SEC,
    Deadline,
    TrajectoryLogger,
)
from tools import execute_delete_records

logger = logging.getLogger(__name__)

DEFAULT_STATE_DB_PATH = Path("agent_state.db")


class Plan(BaseModel):
    """Структурований початковий план аналізу (1–6 конкретних кроків)."""

    steps: list[str] = Field(
        description="Упорядкований список від 1 до 6 коротких, конкретних кроків виконання."
    )

    @field_validator("steps")
    @classmethod
    def validate_steps(cls, v: list[str]) -> list[str]:
        cleaned = [s.strip() for s in v if isinstance(s, str) and s.strip()]
        if not (1 <= len(cleaned) <= 6):
            raise ValueError("План має містити від 1 до 6 непорожніх кроків.")
        return cleaned


class ReplanDecision(BaseModel):
    """Рішення replanner після виконання кроку: продовжити, перепланувати чи завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="Дія: 'continue' (наступний крок), 'replan' (оновити план), 'finish' (готова відповідь)."
    )
    reason: str = Field(description="Коротке обґрунтування рішення українською.")
    new_steps: Optional[list[str]] = Field(
        default=None,
        description="Новий список кроків (обов'язковий і непорожній, якщо action='replan').",
    )
    final_answer: Optional[str] = Field(
        default=None,
        description="Повна структурована відповідь користувачу (обов'язкова, якщо action='finish').",
    )

    @model_validator(mode="after")
    def validate_action_fields(self) -> "ReplanDecision":
        if self.action == "replan":
            cleaned = [s.strip() for s in (self.new_steps or []) if s.strip()]
            if not (1 <= len(cleaned) <= 6):
                raise ValueError("Для action='replan' потрібен список new_steps (1–6 кроків).")
            self.new_steps = cleaned
        if self.action == "finish":
            if not (self.final_answer or "").strip():
                raise ValueError("Для action='finish' потрібне непорожнє поле final_answer.")
        return self


class PlanExecuteState(TypedDict):
    """Стан графа Plan-and-Execute: лише прості типи + messages для чистої серіалізації в SQLite."""

    messages: Annotated[list[BaseMessage], add_messages]
    goal: str
    plan: list[str]
    current_step: int
    past_steps: list[dict[str, Any]]
    replan_count: int
    pending_tool_call: Optional[dict[str, Any]]
    hitl_decision: Optional[str]
    final_answer: Optional[str]
    stop_reason: Optional[str]
    llm_calls: int
    tool_calls_count: int
    fallback_count: int
    token_usage: dict[str, int]


def make_initial_state(query: str) -> PlanExecuteState:
    """Формує вхідний стан нового запиту: скидає поля прогону, але зберігає історію messages."""
    return {
        "messages": [HumanMessage(content=query)],
        "goal": query,
        "plan": [],
        "current_step": 0,
        "past_steps": [],
        "replan_count": 0,
        "pending_tool_call": None,
        "hitl_decision": None,
        "final_answer": None,
        "stop_reason": None,
        "llm_calls": 0,
        "tool_calls_count": 0,
        "fallback_count": 0,
        "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }


def open_saver(db_path: Path | str = DEFAULT_STATE_DB_PATH) -> tuple[sqlite3.Connection, SqliteSaver]:
    """Відкриває файловий SqliteSaver для збереження чекпоінтів між процесами."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return conn, SqliteSaver(conn)


def close_saver(conn: sqlite3.Connection) -> None:
    """Скидає WAL у головний файл БД і коректно закриває з'єднання."""
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.Error as exc:
        logger.warning("Не вдалося виконати wal_checkpoint: %s", exc)
    finally:
        conn.close()


def _invoke_structured(
    llm: Any,
    schema: type[BaseModel],
    prompt: str,
    deadline: Deadline,
) -> BaseModel:
    """Викликає llm.with_structured_output(schema) з одним повтором при помилці парсингу."""
    structured = llm.with_structured_output(schema)
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            # Кожна спроба отримує свіжий timeout = min(залишок дедлайну, 60 с)
            res = call_with_retry(
                lambda p: structured.invoke(p, timeout=deadline.llm_timeout()),
                prompt,
                deadline=deadline,
            )
            if isinstance(res, schema):
                return res
            if isinstance(res, dict):
                return schema.model_validate(res)
            raise ValueError(f"Очікували {schema.__name__}, отримано {type(res).__name__}")
        except (ValidationError, ValueError) as exc:
            last_exc = exc
            logger.warning(
                "Помилка валідації %s (спроба %d/2): %s", schema.__name__, attempt + 1, exc
            )
            prompt = (
                f"{prompt}\n\nУВАГА: попередня відповідь не пройшла валідацію ({exc}). "
                "Поверни строго валідну структуру."
            )
    assert last_exc is not None
    raise last_exc


def _format_history(messages: list[BaseMessage], limit: int = 6) -> str:
    """Форматує останні повідомлення діалогу для контексту між запитами в одному thread_id."""
    recent = messages[-limit:]
    lines = []
    for m in recent:
        role = "Користувач" if isinstance(m, HumanMessage) else "Асистент"
        txt = str(m.content).strip()
        if txt:
            lines.append(f"- {role}: {txt[:400]}")
    return "\n".join(lines) if lines else "(історія порожня)"


def _format_past_steps(past_steps: list[dict[str, Any]]) -> str:
    """Форматує вже виконані кроки плану для передачі в executor і replanner."""
    if not past_steps:
        return "(ще не виконано жодного кроку)"
    return "\n".join(
        f"Крок {item['step_num']}: {item['step']}\nРезультат: {item['result']}"
        for item in past_steps
    )


def build_plan_execute_graph(
    llm: Any,
    tools: list[StructuredTool],
    *,
    checkpointer: Optional[Any] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    trajectory: Optional[TrajectoryLogger] = None,
    total_timeout_sec: float = PLAN_TOTAL_TIMEOUT_SEC,
    step_timeout_sec: float = REACT_TIMEOUT_SEC,
    max_replans: int = MAX_REPLANS,
    enable_hitl: bool = True,
    clock: Any = time.monotonic,
) -> Any:
    """Збирає граф Plan-and-Execute із вкладеним ReAct, SqliteSaver та interrupt_before."""
    deadline = Deadline(timeout_sec=total_timeout_sec, clock=clock)
    active_traj = trajectory or TrajectoryLogger(agent_type="plan_execute")
    tool_names = ", ".join(t.name for t in tools)

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        # Новий запит у тому самому графі отримує повний бюджет часу (а не залишок від попереднього)
        deadline.reset()
        if deadline.expired():
            msg = "Планування зупинено: перевищено загальний ліміт часу."
            active_traj.stop_reason = "timeout"
            return {
                "final_answer": msg,
                "stop_reason": "timeout",
                "messages": [AIMessage(content=msg)],
            }

        prompt = (
            "Ти — планувальник аналітичного агента (Data Analyst). "
            f"Доступні інструменти: {tool_names}.\n"
            f"Попередній контекст діалогу:\n{_format_history(state.get('messages', [])[:-1])}\n\n"
            f"Поточна мета користувача: {state['goal']}\n\n"
            "Склади чіткий покроковий план (від 1 до 6 кроків українською). "
            "Для аналізу продажів за 2025 рік розбий задачу на логічні кроки: "
            "вибірка щомісячної виручки з MoM -> детекція аномалій -> лінійний прогноз "
            "(для прогнозу без аномалій linear_forecast приймає повний ряд та ignore_indices)."
        )

        t0 = time.perf_counter()
        try:
            plan_obj = _invoke_structured(llm, Plan, prompt, deadline)
            steps = plan_obj.steps
        except Exception as exc:
            logger.warning("Fallback плану після помилки structured output: %s", exc)
            steps = [state["goal"]]

        active_traj.log_event(
            node="planner",
            step_id=0,
            event_type="plan_created",
            status="ok",
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail=f"steps={len(steps)}",
        )
        return {
            "plan": steps,
            "current_step": 0,
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        if deadline.expired():
            msg = "Виконання кроку зупинено: перевищено загальний ліміт часу."
            active_traj.stop_reason = "timeout"
            return {
                "final_answer": msg,
                "stop_reason": "timeout",
                "messages": [AIMessage(content=msg)],
            }

        plan = state.get("plan", [])
        idx = state.get("current_step", 0)
        if idx >= len(plan):
            return {}

        step_text = plan[idx]
        past_steps = list(state.get("past_steps", []))
        step_num = len(past_steps) + 1

        step_prompt = (
            f"Загальна мета: {state['goal']}\n"
            f"Уже виконані кроки:\n{_format_past_steps(past_steps)}\n\n"
            f"Виконай ЛИШЕ поточний крок №{step_num}: {step_text}\n"
            "Поверни точні числа і результати цього кроку українською."
        )

        step_budget = min(step_timeout_sec, max(1.0, deadline.remaining()))
        res = run_react_agent(
            query=step_prompt,
            llm=llm,
            tools=tools,
            timeout_sec=step_budget,
            max_steps=MAX_REACT_STEPS,
            clock=clock,
            intercept_tools={"delete_records"} if enable_hitl else None,
            db_path=db_path,
        )

        # Вкладені події ReAct (виклики tools, fallback) потрапляють у зведену траєкторію Plan-and-Execute
        active_traj.add_nested(res["trajectory"]["events"], plan_step=step_num)

        prev_tok = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        step_tok = res.get("token_usage") or {}
        new_tok = {
            k: prev_tok.get(k, 0) + int(step_tok.get(k, 0))
            for k in ("input_tokens", "output_tokens", "total_tokens")
        }

        # Якщо ReAct перехопив delete_records -> передаємо в risky_tool_node (де спрацює interrupt_before)
        if res.get("pending_tool_call"):
            pending = dict(res["pending_tool_call"])
            pending["step_num"] = step_num
            pending["step_text"] = step_text
            active_traj.log_event(
                node="executor",
                step_id=step_num,
                event_type="hitl_paused",
                tool=pending.get("name"),
                args=pending.get("args"),
                status="pending_approval",
                duration_ms=res["duration_ms"],
            )
            return {
                "pending_tool_call": pending,
                "llm_calls": state.get("llm_calls", 0) + res["llm_calls"],
                "tool_calls_count": state.get("tool_calls_count", 0) + res["tool_calls_count"],
                "fallback_count": state.get("fallback_count", 0) + res["fallback_count"],
                "token_usage": new_tok,
            }

        past_steps.append(
            {
                "step_num": step_num,
                "step": step_text,
                "result": res["answer"] or f"(крок завершено зі статусом {res['stop_reason']})",
                "stop_reason": res["stop_reason"],
            }
        )
        active_traj.log_event(
            node="executor",
            step_id=step_num,
            event_type="step_executed",
            status="ok",
            duration_ms=res["duration_ms"],
            fallback_used=res["fallback_count"] > 0,
            detail=step_text[:120],
        )
        return {
            "past_steps": past_steps,
            "current_step": idx + 1,
            "pending_tool_call": None,
            "llm_calls": state.get("llm_calls", 0) + res["llm_calls"],
            "tool_calls_count": state.get("tool_calls_count", 0) + res["tool_calls_count"],
            "fallback_count": state.get("fallback_count", 0) + res["fallback_count"],
            "token_usage": new_tok,
        }

    def risky_tool_node(state: PlanExecuteState, config: RunnableConfig) -> dict[str, Any]:
        """Виконує ризиковий delete_records лише після підтвердження людини (approve)."""
        pending = state.get("pending_tool_call")
        if not pending:
            return {"hitl_decision": "approved"}

        thread_id = str((config or {}).get("configurable", {}).get("thread_id", "default"))
        step_num = int(pending.get("step_num", len(state.get("past_steps", [])) + 1))
        args = dict(pending.get("args") or {})
        idem_key = f"{thread_id}:{step_num}"

        t0 = time.perf_counter()
        result_json = execute_delete_records(
            db_path=db_path,
            table=str(args.get("table", "")),
            where_clause=str(args.get("where_clause", "")),
            idempotency_key=idem_key,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        past_steps = list(state.get("past_steps", []))
        past_steps.append(
            {
                "step_num": step_num,
                "step": str(pending.get("step_text", "Видалення записів")),
                "result": f"Підтверджено користувачем (approve). Результат delete_records: {result_json}",
                "stop_reason": "completed",
            }
        )
        active_traj.log_event(
            node="risky_tool_node",
            step_id=step_num,
            event_type="hitl_approved_execute",
            tool="delete_records",
            args=args,
            status="ok",
            duration_ms=elapsed_ms,
            detail=f"idempotency_key={idem_key}",
        )
        return {
            "past_steps": past_steps,
            "current_step": state.get("current_step", 0) + 1,
            "pending_tool_call": None,
            "hitl_decision": "approved",
            "tool_calls_count": state.get("tool_calls_count", 0) + 1,
        }

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        # Детермінований вихід при reject — БЕЗ виклику LLM
        if state.get("hitl_decision") == "rejected":
            ans = state.get("final_answer") or (
                "Операцію видалення відхилено користувачем (HITL reject). Дані в БД не змінено."
            )
            active_traj.stop_reason = "hitl_rejected"
            active_traj.log_event("replanner", len(state.get("past_steps", [])), "hitl_rejected", status="ok")
            return {
                "final_answer": ans,
                "stop_reason": "hitl_rejected",
                "messages": [AIMessage(content=ans)],
            }

        if state.get("stop_reason") == "timeout" or deadline.expired():
            ans = state.get("final_answer") or (
                "Виконання зупинено за таймаутом. Зібрані результати:\n"
                + _format_past_steps(state.get("past_steps", []))
            )
            active_traj.stop_reason = "timeout"
            return {
                "final_answer": ans,
                "stop_reason": "timeout",
                "messages": [AIMessage(content=ans)],
            }

        plan = state.get("plan", [])
        idx = state.get("current_step", 0)
        remaining = plan[idx:]
        replan_count = state.get("replan_count", 0)

        prompt = (
            "Ти — replanner аналітичного агента.\n"
            f"Мета користувача: {state['goal']}\n"
            f"Виконані кроки та результати:\n{_format_past_steps(state.get('past_steps', []))}\n\n"
            f"Залишок поточного плану: {json.dumps(remaining, ensure_ascii=False)}\n"
            f"Використано перепланувань: {replan_count} із {max_replans}.\n\n"
            "Обери дію:\n"
            "- 'continue', якщо залишилися потрібні кроки в плані;\n"
            "- 'replan', якщо результати вимагають змінити стратегію (наприклад, виявлено аномалії "
            "і варто додати прогноз без аномалій: linear_forecast з повним рядом та ignore_indices);\n"
            "- 'finish', якщо всі частини мети вже виконано — тоді сформуй повну, точну відповідь "
            "українською з усіма цифрами у final_answer."
        )

        t0 = time.perf_counter()
        try:
            decision = _invoke_structured(llm, ReplanDecision, prompt, deadline)
        except Exception as exc:
            logger.warning("Fallback replanner -> finish після помилки: %s", exc)
            summary = _format_past_steps(state.get("past_steps", []))
            active_traj.stop_reason = "completed"
            return {
                "final_answer": summary,
                "stop_reason": "completed",
                "messages": [AIMessage(content=summary)],
                "llm_calls": state.get("llm_calls", 0) + 1,
            }

        elapsed_ms = (time.perf_counter() - t0) * 1000
        llm_calls = state.get("llm_calls", 0) + 1

        if decision.action == "finish":
            active_traj.stop_reason = "completed"
            active_traj.log_event("replanner", len(state.get("past_steps", [])), "finish", duration_ms=elapsed_ms)
            return {
                "final_answer": decision.final_answer,
                "stop_reason": "completed",
                "messages": [AIMessage(content=str(decision.final_answer))],
                "llm_calls": llm_calls,
            }

        if decision.action == "replan":
            if replan_count >= max_replans:
                ans = decision.final_answer or (
                    "Досягнуто ліміт перепланувань. Підсумок виконаних кроків:\n"
                    + _format_past_steps(state.get("past_steps", []))
                )
                active_traj.stop_reason = "max_replans"
                active_traj.log_event("replanner", len(state.get("past_steps", [])), "max_replans", duration_ms=elapsed_ms)
                return {
                    "final_answer": ans,
                    "stop_reason": "max_replans",
                    "messages": [AIMessage(content=ans)],
                    "llm_calls": llm_calls,
                }
            active_traj.log_event(
                "replanner",
                len(state.get("past_steps", [])),
                "replan",
                duration_ms=elapsed_ms,
                detail=f"reason={decision.reason}; new_steps={len(decision.new_steps or [])}",
            )
            return {
                "plan": decision.new_steps or [],
                "current_step": 0,
                "replan_count": replan_count + 1,
                "llm_calls": llm_calls,
            }

        # action == "continue": якщо план уже вичерпано, примусово завершуємо
        if not remaining:
            ans = decision.final_answer or _format_past_steps(state.get("past_steps", []))
            active_traj.stop_reason = "completed"
            return {
                "final_answer": ans,
                "stop_reason": "completed",
                "messages": [AIMessage(content=ans)],
                "llm_calls": llm_calls,
            }

        active_traj.log_event("replanner", len(state.get("past_steps", [])), "continue", duration_ms=elapsed_ms)
        return {"llm_calls": llm_calls}

    def route_after_planner(state: PlanExecuteState) -> str:
        if state.get("stop_reason") or not state.get("plan"):
            return END
        return "executor"

    def route_after_executor(state: PlanExecuteState) -> str:
        if state.get("pending_tool_call"):
            return "risky_tool_node"
        return "replanner"

    def route_after_replanner(state: PlanExecuteState) -> str:
        if state.get("stop_reason") in ("completed", "hitl_rejected", "timeout", "max_replans"):
            return END
        if state.get("current_step", 0) >= len(state.get("plan", [])):
            return END
        return "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("risky_tool_node", risky_tool_node)
    graph.add_node("replanner", replanner_node)

    graph.set_entry_point("planner")
    graph.add_conditional_edges("planner", route_after_planner, {"executor": "executor", END: END})
    graph.add_conditional_edges(
        "executor",
        route_after_executor,
        {"risky_tool_node": "risky_tool_node", "replanner": "replanner"},
    )
    graph.add_edge("risky_tool_node", "replanner")
    graph.add_conditional_edges("replanner", route_after_replanner, {"executor": "executor", END: END})

    interrupt_nodes = ["risky_tool_node"] if (enable_hitl and checkpointer is not None) else None
    return graph.compile(checkpointer=checkpointer, interrupt_before=interrupt_nodes)


def resume_hitl_approve(app: Any, config: RunnableConfig) -> dict[str, Any]:
    """Продовжує виконання після паузи interrupt_before (користувач підтвердив видалення)."""
    snapshot = app.get_state(config)
    if "risky_tool_node" not in (snapshot.next or ()):
        raise RuntimeError(
            f"Граф не стоїть на паузі перед risky_tool_node (поточний next={snapshot.next})."
        )
    return app.invoke(None, config)


def resume_hitl_reject(
    app: Any,
    config: RunnableConfig,
    reason: str = "Відхилено користувачем (HITL reject).",
) -> dict[str, Any]:
    """Відхиляє ризикову дію через update_state(..., as_node='risky_tool_node') без зміни БД."""
    snapshot = app.get_state(config)
    if "risky_tool_node" not in (snapshot.next or ()):
        raise RuntimeError(
            f"Граф не стоїть на паузі перед risky_tool_node (поточний next={snapshot.next})."
        )

    values = dict(snapshot.values or {})
    pending = values.get("pending_tool_call") or {}
    past_steps = list(values.get("past_steps", []))
    step_num = int(pending.get("step_num", len(past_steps) + 1))
    past_steps.append(
        {
            "step_num": step_num,
            "step": str(pending.get("step_text", "Видалення записів")),
            "result": f"Операцію відхилено користувачем: {reason}",
            "stop_reason": "hitl_rejected",
        }
    )

    final_msg = (
        f"Операцію delete_records скасовано користувачем ({reason}). "
        "Жодного рядка в базі даних не видалено."
    )
    app.update_state(
        config,
        {
            "hitl_decision": "rejected",
            "pending_tool_call": None,
            "past_steps": past_steps,
            "final_answer": final_msg,
        },
        as_node="risky_tool_node",
    )
    return app.invoke(None, config)


def export_plan_execute_mermaid(
    app: Any,
    output_path: Path | str = "docs/plan_execute_graph.mmd",
) -> Path:
    """Експортує Mermaid-діаграму Plan-and-Execute графа через draw_mermaid()."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(app.get_graph().draw_mermaid(), encoding="utf-8")
    return target