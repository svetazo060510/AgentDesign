"""ReAct-агент у LangGraph із захисними механізмами, fallback-шаром та логуванням траєкторії."""

import json
import logging
import time
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from config import call_with_retry, extract_text
from data import DEFAULT_DB_PATH
from safety import (
    MAX_REACT_STEPS,
    REACT_TIMEOUT_SEC,
    Deadline,
    OscillationDetector,
    TrajectoryLogger,
    recursion_limit_for,
)
from tools import preview_delete_count, run_tool_with_fallback

logger = logging.getLogger(__name__)

DEFAULT_REACT_SYSTEM_PROMPT = (
    "Ти — уважний Data Analyst. Відповідай українською мовою, точно й лаконічно, "
    "спираючись виключно на результати інструментів.\n"
    "- Для вибірки даних із БД використовуй run_query (для щомісячної виручки та MoM-приросту "
    "обирай aggregation='group_by_month_mom').\n"
    "- Для статистики, аномалій і прогнозу використовуй describe_stats, detect_anomalies, linear_forecast.\n"
    "- Для прогнозу БЕЗ аномалій передай у linear_forecast ПОВНИЙ ряд values та індекси аномалій у "
    "ignore_indices (не видаляй місяці з values: це зсуває вісь часу).\n"
    "- Для теоретичних і методичних питань (формули, візуалізації, вибір методів) використовуй search_analytics_kb.\n"
    "- Не вигадуй числа: якщо інструмент повернув помилку з hint — скоригуй аргументи і повтори запит."
)


class ReActState(TypedDict):
    """Стан ReAct-графа (лише прості типи + повідомлення LangChain)."""

    messages: Annotated[list[BaseMessage], add_messages]
    steps: int
    llm_calls: int
    tool_calls_count: int
    fallback_count: int
    stop_reason: Optional[str]
    pending_tool_call: Optional[dict[str, Any]]
    token_usage: dict[str, int]


def _extract_tokens(msg: BaseMessage) -> dict[str, int]:
    """Дістає лічильники токенів із usage_metadata відповіді LLM (якщо доступні)."""
    meta = getattr(msg, "usage_metadata", None)
    if not isinstance(meta, dict):
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    return {
        "input_tokens": int(meta.get("input_tokens", 0) or 0),
        "output_tokens": int(meta.get("output_tokens", 0) or 0),
        "total_tokens": int(meta.get("total_tokens", 0) or 0),
    }


def summarize_partial_results(messages: list[BaseMessage], max_items: int = 4, max_chars: int = 400) -> str:
    """
    Детермінований (без LLM) підсумок останніх успішних результатів інструментів.
    Використовується, коли виконання зупинили запобіжники (max_steps / timeout / loop_detected),
    щоб користувач не лишився без відповіді.
    """
    lines: list[str] = []
    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage):
            continue
        try:
            parsed = json.loads(str(msg.content))
        except json.JSONDecodeError:
            continue
        if parsed.get("status") != "ok":
            continue
        body = json.dumps(parsed.get("data"), ensure_ascii=False)
        lines.append(f"- {msg.name}: {body[:max_chars]}{'…' if len(body) > max_chars else ''}")
        if len(lines) >= max_items:
            break
    if not lines:
        return "Успішних результатів інструментів зібрати не вдалося."
    return "Останні успішні результати інструментів:\n" + "\n".join(reversed(lines))


def _safe_call_tool(tool_obj: StructuredTool, args: dict[str, Any]) -> str:
    """Безпечно викликає функцію інструмента, перетворюючи помилки аргументів на JSON error."""
    try:
        if tool_obj.func is not None:
            return str(tool_obj.func(**args))
        return str(tool_obj.invoke(args))
    except (TypeError, ValidationError, ValueError) as exc:
        return json.dumps(
            {
                "status": "error",
                "error": f"Некоректні аргументи для {tool_obj.name}: {exc}",
                "hint": "Перевір назви та типи аргументів згідно зі схемою інструмента.",
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "error": f"Внутрішня помилка {tool_obj.name}: {exc}"},
            ensure_ascii=False,
        )


def build_react_graph(
    llm: Any,
    tools: list[StructuredTool],
    *,
    deadline: Optional[Deadline] = None,
    trajectory: Optional[TrajectoryLogger] = None,
    max_steps: int = MAX_REACT_STEPS,
    intercept_tools: Optional[set[str]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    system_prompt: str = DEFAULT_REACT_SYSTEM_PROMPT,
) -> Any:
    """Збирає і компілює ReAct-граф LangGraph із переданими llm, tools та запобіжниками."""
    active_deadline = deadline or Deadline(REACT_TIMEOUT_SEC)
    active_traj = trajectory or TrajectoryLogger(agent_type="react")
    detector = OscillationDetector()
    tool_map: dict[str, StructuredTool] = {t.name: t for t in tools}
    intercept_set: set[str] = set(intercept_tools or ())
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: ReActState) -> dict[str, Any]:
        step_id = state.get("steps", 0) + 1

        # 1. Перевірка дедлайну перед викликом LLM
        if active_deadline.expired():
            active_traj.stop_reason = "timeout"
            active_traj.log_event("agent_node", step_id, "timeout", status="error")
            return {
                "messages": [
                    AIMessage(content="Виконання зупинено: вичерпано ліміт часу (timeout).")
                ],
                "stop_reason": "timeout",
            }

        # 2. Перевірка ліміту кроків max_steps
        if state.get("steps", 0) >= max_steps:
            active_traj.stop_reason = "max_steps"
            active_traj.log_event("agent_node", step_id, "max_steps", status="error")
            return {
                "messages": [
                    AIMessage(
                        content="Досягнуто ліміт кроків ReAct (max_steps). Повертаю зібрані результати."
                    )
                ],
                "stop_reason": "max_steps",
            }

        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=system_prompt), *messages]

        t0 = time.perf_counter()
        try:
            # Кожна спроба отримує свіжий timeout = min(залишок дедлайну, 60 с)
            response = call_with_retry(
                lambda msgs: llm_with_tools.invoke(msgs, timeout=active_deadline.llm_timeout()),
                messages,
                deadline=active_deadline,
            )
        except TimeoutError as exc:
            active_traj.stop_reason = "timeout"
            active_traj.log_event(
                "agent_node",
                step_id,
                "timeout",
                status="error",
                duration_ms=(time.perf_counter() - t0) * 1000,
                detail=str(exc),
            )
            return {
                "messages": [AIMessage(content=f"Виконання перервано за таймаутом: {exc}")],
                "stop_reason": "timeout",
            }

        elapsed_ms = (time.perf_counter() - t0) * 1000
        tok = _extract_tokens(response)
        prev_tok = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        new_tok = {k: prev_tok.get(k, 0) + tok[k] for k in ("input_tokens", "output_tokens", "total_tokens")}

        tool_calls = getattr(response, "tool_calls", None) or []
        stop_reason = None if tool_calls else "completed"
        if stop_reason == "completed":
            active_traj.stop_reason = "completed"

        active_traj.log_event(
            node="agent_node",
            step_id=step_id,
            event_type="llm_decision",
            status="ok",
            duration_ms=elapsed_ms,
            detail=f"tool_calls={len(tool_calls)}",
        )

        return {
            "messages": [response],
            "llm_calls": state.get("llm_calls", 0) + 1,
            "stop_reason": stop_reason,
            "token_usage": new_tok,
        }

    def tools_node(state: ReActState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        step_id = state.get("steps", 0) + 1

        out_messages: list[ToolMessage] = []
        executed_count = 0
        fallback_inc = 0
        pending_call: Optional[dict[str, Any]] = None
        stop_reason: Optional[str] = None

        # Інваріант діалогу: КОЖЕН tool_call обов'язково отримує відповідний ToolMessage
        for tc in tool_calls:
            tc_id = str(tc.get("id") or f"call_{step_id}_{executed_count}")
            name = str(tc.get("name", ""))
            args = dict(tc.get("args") or {})

            # Якщо час вийшов або вже є зупинка — закриваємо решту викликів без виконання
            if active_deadline.expired() or stop_reason == "timeout":
                stop_reason = "timeout"
                active_traj.stop_reason = "timeout"
                payload = json.dumps(
                    {"status": "error", "error": "Виклик скасовано через перевищення дедлайну."},
                    ensure_ascii=False,
                )
                out_messages.append(ToolMessage(content=payload, tool_call_id=tc_id, name=name))
                active_traj.log_event("tools_node", step_id, "timeout", tool=name, args=args, status="error")
                continue

            # Перехоплення ризикового інструмента (для HITL у Plan-and-Execute)
            if name in intercept_set:
                t0 = time.perf_counter()
                try:
                    preview_cnt = preview_delete_count(
                        db_path=db_path,
                        table=str(args.get("table", "")),
                        where_clause=str(args.get("where_clause", "")),
                    )
                except (ValidationError, ValueError) as exc:
                    payload = json.dumps(
                        {
                            "status": "error",
                            "error": f"Невалідні параметри {name}: {exc}",
                            "hint": "Передай коректну таблицю та непорожній where_clause.",
                        },
                        ensure_ascii=False,
                    )
                    out_messages.append(ToolMessage(content=payload, tool_call_id=tc_id, name=name))
                    active_traj.log_event(
                        "tools_node",
                        step_id,
                        "tool_validation_error",
                        tool=name,
                        args=args,
                        status="error",
                        duration_ms=(time.perf_counter() - t0) * 1000,
                    )
                    continue

                pending_call = {
                    "name": name,
                    "args": args,
                    "step_id": step_id,
                    "affected_rows_preview": preview_cnt,
                }
                stop_reason = "hitl_intercept"
                payload = json.dumps(
                    {
                        "status": "pending_approval",
                        "message": "Операція перехоплена і очікує підтвердження людини (HITL).",
                        "affected_rows_preview": preview_cnt,
                    },
                    ensure_ascii=False,
                )
                out_messages.append(ToolMessage(content=payload, tool_call_id=tc_id, name=name))
                active_traj.log_event(
                    "tools_node",
                    step_id,
                    "hitl_intercept",
                    tool=name,
                    args=args,
                    status="pending_approval",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    detail=f"affected_rows_preview={preview_cnt}",
                )
                continue

            # Перевірка на невідомий інструмент
            if name not in tool_map:
                payload = json.dumps(
                    {
                        "status": "error",
                        "error": f"Невідомий інструмент '{name}'.",
                        "hint": f"Доступні інструменти: {', '.join(tool_map.keys())}.",
                    },
                    ensure_ascii=False,
                )
                out_messages.append(ToolMessage(content=payload, tool_call_id=tc_id, name=name))
                active_traj.log_event("tools_node", step_id, "unknown_tool", tool=name, args=args, status="error")
                continue

            # Детекція повторів / осциляцій
            if detector.record_and_check(name, args):
                if detector.consecutive_detections >= 2:
                    stop_reason = "loop_detected"
                    active_traj.stop_reason = "loop_detected"
                    payload = json.dumps(
                        {
                            "status": "error",
                            "error": "Виявлено стійке зациклення викликів. Виконання зупинено.",
                        },
                        ensure_ascii=False,
                    )
                else:
                    payload = json.dumps(
                        {
                            "status": "error",
                            "error": "Повторний виклик того самого інструмента заблоковано.",
                            "hint": "Зміни аргументи, обери інший інструмент або дай фінальну відповідь.",
                        },
                        ensure_ascii=False,
                    )
                out_messages.append(ToolMessage(content=payload, tool_call_id=tc_id, name=name))
                active_traj.log_event("tools_node", step_id, "loop_guard", tool=name, args=args, status="blocked")
                continue

            # Виконання інструмента з детермінованим fallback-шаром
            t0 = time.perf_counter()
            tool_obj = tool_map[name]
            result_str, used_fb = run_tool_with_fallback(
                lambda **kw: _safe_call_tool(tool_obj, kw),
                name,
                args,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            executed_count += 1
            if used_fb:
                fallback_inc += 1

            status = "ok"
            try:
                status = str(json.loads(result_str).get("status", "ok"))
            except json.JSONDecodeError:
                pass

            out_messages.append(ToolMessage(content=result_str, tool_call_id=tc_id, name=name))
            active_traj.log_event(
                node="tools_node",
                step_id=step_id,
                event_type="tool_call",
                tool=name,
                args=args,
                status=status,
                duration_ms=elapsed_ms,
                fallback_used=used_fb,
            )

        return {
            "messages": out_messages,
            "steps": step_id,
            "tool_calls_count": state.get("tool_calls_count", 0) + executed_count,
            "fallback_count": state.get("fallback_count", 0) + fallback_inc,
            "pending_tool_call": pending_call,
            "stop_reason": stop_reason,
        }

    def route_after_agent(state: ReActState) -> str:
        if state.get("stop_reason") in ("completed", "timeout", "max_steps", "loop_detected"):
            return END
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools_node"
        return END

    def route_after_tools(state: ReActState) -> str:
        if state.get("stop_reason") in ("timeout", "loop_detected", "hitl_intercept"):
            return END
        return "agent_node"

    graph = StateGraph(ReActState)
    graph.add_node("agent_node", agent_node)
    graph.add_node("tools_node", tools_node)
    graph.set_entry_point("agent_node")
    graph.add_conditional_edges("agent_node", route_after_agent, {"tools_node": "tools_node", END: END})
    graph.add_conditional_edges("tools_node", route_after_tools, {"agent_node": "agent_node", END: END})
    return graph.compile()


def export_react_mermaid(app: Any, output_path: Path | str = "docs/react_graph.mmd") -> Path:
    """Експортує Mermaid-діаграму ReAct-графа через draw_mermaid()."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(app.get_graph().draw_mermaid(), encoding="utf-8")
    return target


def run_react_agent(
    query: str,
    llm: Any,
    tools: list[StructuredTool],
    *,
    timeout_sec: float = REACT_TIMEOUT_SEC,
    max_steps: int = MAX_REACT_STEPS,
    thread_id: str = "react-default",
    run_id: Optional[str] = None,
    save_trajectory_path: Optional[Path | str] = None,
    also_copy_canonical: Optional[Path | str] = None,
    clock: Any = time.monotonic,
    intercept_tools: Optional[set[str]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    system_prompt: str = DEFAULT_REACT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Запускає ReAct-агент на одному запиті й повертає структурований підсумок і траєкторію."""
    deadline = Deadline(timeout_sec=timeout_sec, clock=clock)
    trajectory = TrajectoryLogger(agent_type="react", thread_id=thread_id, run_id=run_id)
    app = build_react_graph(
        llm=llm,
        tools=tools,
        deadline=deadline,
        trajectory=trajectory,
        max_steps=max_steps,
        intercept_tools=intercept_tools,
        db_path=db_path,
        system_prompt=system_prompt,
    )

    init_state: ReActState = {
        "messages": [HumanMessage(content=query)],
        "steps": 0,
        "llm_calls": 0,
        "tool_calls_count": 0,
        "fallback_count": 0,
        "stop_reason": None,
        "pending_tool_call": None,
        "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }

    t0 = time.perf_counter()
    try:
        final_state = app.invoke(
            init_state,
            config={"recursion_limit": recursion_limit_for(max_steps)},
        )
    except GraphRecursionError:
        trajectory.stop_reason = "max_steps"
        final_state = {**init_state, "stop_reason": "max_steps"}
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)

    answer = ""
    for msg in reversed(final_state.get("messages", [])):
        if isinstance(msg, AIMessage):
            txt = extract_text(msg.content)
            if txt:
                answer = txt
                break

    stop_reason = final_state.get("stop_reason") or trajectory.stop_reason or "completed"
    trajectory.stop_reason = stop_reason

    # Запобіжник зупинив цикл -> додаємо детермінований підсумок зібраних результатів
    if stop_reason in ("max_steps", "timeout", "loop_detected"):
        partial = summarize_partial_results(list(final_state.get("messages", [])))
        answer = f"{answer}\n\n{partial}".strip() if answer else partial

    if save_trajectory_path is not None:
        trajectory.save(save_trajectory_path, also_copy_to=also_copy_canonical)

    return {
        "answer": answer,
        "stop_reason": stop_reason,
        "steps": final_state.get("steps", 0),
        "llm_calls": final_state.get("llm_calls", 0),
        "tool_calls_count": final_state.get("tool_calls_count", 0),
        "fallback_count": final_state.get("fallback_count", 0),
        "duration_ms": duration_ms,
        "token_usage": final_state.get("token_usage", {}),
        "pending_tool_call": final_state.get("pending_tool_call"),
        "trajectory": trajectory.to_dict(),
    }