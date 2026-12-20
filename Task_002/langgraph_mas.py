"""Мультиагентна система (Supervisor + 4 спеціалісти) на LangGraph із MCP, guardrails, BudgetController та HITL (interrupt/Command)."""

from __future__ import annotations

import json
import logging
import operator
import sys
import time
from pathlib import Path
from typing import Annotated, Any, Iterable, Literal, Optional
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import BaseModel, Field, ValidationError

from config import (
    BudgetController,
    LLM_CALL_TIMEOUT_SEC,
    MAX_STEPS,
    MAX_TIME_SECONDS,
    MAX_TOKENS,
    OscillationDetector,
    ROUTING_MODE,
    acall_with_retry,
    configure_langsmith,
    extract_token_usage,
    get_model_candidates,
    init_llm,
    message_text,
)
from domain import REQUIRED_REPORT_METRICS, canonical_json, fingerprint, report_name_for
from guardrails import (
    TOOL_PERMISSIONS,
    check_input_injection,
    check_input_scope,
    check_tool_call,
    sanitize_and_validate_output,
    validate_domain_output,
)

logger = logging.getLogger(__name__)

MCP_SERVER_PATH = Path(__file__).resolve().parent / "mcp_server.py"
DEFAULT_STATE_DB_PATH = Path(__file__).resolve().parent / "langgraph_state.db"
MERMAID_PATH = Path(__file__).resolve().parent / "docs" / "langgraph_mas.mmd"

AgentName = Literal[
    "data_loader",
    "sales_analyst",
    "anomaly_detector",
    "report_reviewer",
    "export_hitl_node",
    "FINISH",
]


# Обов'язкові виклики кожного вузла (оркестратор гарантує покриття; LLM лише пропонує план)
REQUIRED_REGIONS: tuple[str, ...] = ("West", "Central")
REQUIRED_ANOMALY_METRICS: tuple[str, ...] = ("revenue", "conversion_rate")
METRIC_LABELS_UK = {"revenue": "виручки", "conversion_rate": "конверсії", "orders": "кількості замовлень", "avg_check": "середнього чека"}


def merge_dicts(left: Optional[dict[str, Any]], right: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Reducer для shared_context: вкладені словники зливаються, решта значень (зокрема списки) замінюються.

    Вузли повертають повний актуальний shared_context, тому конкатенація списків дублювала б записи
    (наприклад, executed_tools) на кожному кроці.
    """
    merged = dict(left or {})
    for key, val in (right or {}).items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            nested = dict(merged[key])
            nested.update(val)
            merged[key] = nested
        else:
            merged[key] = val
    return merged


class RouteDecision(BaseModel):
    """Структуроване рішення supervisor про наступного спеціаліста."""

    next_agent: AgentName = Field(description="Наступний вузол або FINISH")
    reason: str = Field(default="", description="Коротке пояснення маршруту")


class HitlDecision(BaseModel):
    """Валідація рішення людини, переданого через Command(resume=...).

    Для approve оператор повертає fingerprint із payload інтерапту: так підтверджується,
    що рішення стосується саме тих параметрів і того тексту звіту, які він бачив.
    """

    decision: Literal["approve", "reject"]
    fingerprint: str = ""
    comment: str = ""


class AgentState(TypedDict):
    """Стан графа LangGraph — лише прості серіалізовані поля для сумісності з AsyncSqliteSaver."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    period: str
    next_agent: AgentName
    route_history: Annotated[list[str], operator.add]
    shared_context: Annotated[dict[str, Any], merge_dicts]
    guardrail_events: Annotated[list[dict[str, Any]], operator.add]
    pending_export: Optional[dict[str, Any]]
    export_result: Optional[dict[str, Any]]
    final_answer: str
    current_step: int
    tokens_used: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    elapsed_active_s: float
    llm_calls: int
    status: Literal[
        "success",
        "retry",
        "failed",
        "degraded",
        "budget_exhausted",
        "blocked_input",
        "out_of_scope",
        "blocked_tool",
        "blocked_output",
        "review_failed",
        "hitl_rejected",
    ]


def _budget_from_state(state: AgentState, model_name: str) -> BudgetController:
    return BudgetController(
        max_steps=MAX_STEPS,
        max_tokens=MAX_TOKENS,
        max_time_seconds=MAX_TIME_SECONDS,
        model_name=model_name,
        current_step=state.get("current_step", 0),
        tokens_used=state.get("tokens_used", 0),
        prompt_tokens=state.get("prompt_tokens", 0),
        completion_tokens=state.get("completion_tokens", 0),
        cost_usd=state.get("cost_usd", 0.0),
        elapsed_active_s=state.get("elapsed_active_s", 0.0),
        llm_calls=state.get("llm_calls", 0),
    )


def expected_route(
    shared_context: dict[str, Any],
    pending_export: Optional[dict[str, Any]],
    export_result: Optional[dict[str, Any]],
    status: str,
) -> AgentName:
    """Детермінований наступний вузол за станом кешу (handoff-правила)."""
    if status in ("budget_exhausted", "blocked_input", "hitl_rejected", "blocked_tool", "review_failed"):
        return "FINISH"

    review = shared_context.get("review_summary") or {}
    if not shared_context.get("sales_data"):
        return "data_loader"
    if not shared_context.get("kpis"):
        return "sales_analyst"
    if not shared_context.get("anomalies"):
        return "anomaly_detector"
    if not review:
        return "report_reviewer"
    if review.get("approved_for_export") and pending_export and not export_result:
        return "export_hitl_node"
    return "FINISH"


def allowed_routes(
    shared_context: dict[str, Any],
    pending_export: Optional[dict[str, Any]],
    export_result: Optional[dict[str, Any]],
    status: str,
) -> tuple[AgentName, ...]:
    """Дозволені наступні вузли за handoff-правилами.

    Після завантаження sales_data аналіз KPI та пошук аномалій незалежні, тож LLM-supervisor
    може обрати будь-який із них, але не може пропустити обов'язкові етапи перед HITL.
    """
    if status in ("budget_exhausted", "blocked_input", "hitl_rejected", "blocked_tool", "review_failed"):
        return ("FINISH",)

    review = shared_context.get("review_summary") or {}
    if not shared_context.get("sales_data"):
        return ("data_loader",)
    pending_analysis: list[AgentName] = []
    if not shared_context.get("kpis"):
        pending_analysis.append("sales_analyst")
    if not shared_context.get("anomalies"):
        pending_analysis.append("anomaly_detector")
    if pending_analysis:
        return tuple(pending_analysis)
    if not review:
        return ("report_reviewer",)
    if review.get("approved_for_export") and pending_export and not export_result:
        return ("export_hitl_node",)
    return ("FINISH",)


def validate_route(
    proposed: Optional[AgentName],
    shared_context: dict[str, Any],
    pending_export: Optional[dict[str, Any]],
    export_result: Optional[dict[str, Any]],
    status: str,
) -> AgentName:
    """Приймає пропозицію LLM-supervisor, якщо вона входить у дозволені переходи; інакше повертає дефолтний етап."""
    allowed = allowed_routes(shared_context, pending_export, export_result, status)
    if proposed in allowed:
        return proposed
    return allowed[0]


def _build_fallback_report(ctx: dict[str, Any], period: str) -> str:
    """Детермінований звіт лише з підтверджених даних (якщо чернетка LLM не пройшла перевірку)."""
    totals = (ctx.get("kpis") or {}).get("totals", {})
    parts = [
        f"Звіт за {period}: загальна виручка {float(totals.get('revenue', 0)):.2f}, "
        f"кількість замовлень {int(totals.get('orders', 0))}, середній чек {float(totals.get('avg_check', 0)):.2f}."
    ]
    findings: list[str] = []
    for metric, items in (ctx.get("anomalies") or {}).items():
        for item in items or []:
            kind = "сплеск" if item.get("direction") == "spike" else "падіння"
            findings.append(
                f"{kind} {METRIC_LABELS_UK.get(metric, metric)} у {item.get('month')} "
                f"({float(item.get('deviation_pct', 0)):+.1f}% до медіани кварталу)"
            )
    parts.append("Виявлені аномалії: " + "; ".join(findings) + "." if findings else "Аномалій не виявлено.")
    return " ".join(parts)


def _plan_event(agent: str, tool: str, llm_planned: list[Any], required: Iterable[Any]) -> dict[str, Any]:
    """Подія про план викликів: що запропонував LLM, що доповнив оркестратор, що проігноровано."""
    required_list = list(required)
    planned = [v for v in dict.fromkeys(llm_planned) if v in required_list]
    supplemented = [v for v in required_list if v not in planned]
    ignored = [v for v in dict.fromkeys(llm_planned) if v not in required_list]
    return {
        "stage": "plan",
        "allowed": True,
        "reason": "ok" if not supplemented else "plan_supplemented",
        "matched_patterns": [],
        "agent": agent,
        "tool": tool,
        "llm_planned": planned,
        "supplemented": supplemented,
        "ignored": ignored,
    }


def _llm_tool_args(resp: Any, tool_name: str, key: str) -> list[Any]:
    """Значення аргументу `key` з tool_calls відповіді LLM для заданого інструмента."""
    values: list[Any] = []
    for call in getattr(resp, "tool_calls", None) or []:
        if call.get("name") == tool_name:
            value = (call.get("args") or {}).get(key)
            if value is not None:
                values.append(value)
    return values


def _compact_context_summary(shared_context: dict[str, Any]) -> str:
    """Формує стислий огляд кешу."""
    parts: list[str] = []
    if "sales_data" in shared_context:
        sd = shared_context["sales_data"]
        parts.append(f"sales_data={json.dumps({k: v.get('summary') for k, v in sd.items() if isinstance(v, dict)}, ensure_ascii=False)}")
    if "kpis" in shared_context:
        kp = shared_context["kpis"]
        parts.append(f"kpis_totals={json.dumps(kp.get('totals'), ensure_ascii=False)}, by_group={json.dumps(kp.get('metric_by_group'), ensure_ascii=False)}")
    if "anomalies" in shared_context:
        an = shared_context["anomalies"]
        parts.append(f"anomalies={json.dumps(an, ensure_ascii=False)}")
    if "review_summary" in shared_context:
        parts.append(f"review={json.dumps(shared_context['review_summary'], ensure_ascii=False)}")
    return " | ".join(parts) if parts else "порожньо"


def _count(ctx_counter: Optional[dict[str, int]], tool: str) -> dict[str, int]:
    counter = dict(ctx_counter or {})
    counter[tool] = counter.get(tool, 0) + 1
    return counter


def _mcp_result_text(raw_result: Any) -> str:
    """Приводить відповідь MCP-адаптера (str або список content-блоків) до тексту."""
    if isinstance(raw_result, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else getattr(item, "text", str(item))
            for item in raw_result
        ]
        return "\n".join(p for p in parts if p)
    if isinstance(raw_result, str):
        return raw_result
    return json.dumps(raw_result, ensure_ascii=False)


async def _invoke_mcp_with_guardrails(
    agent_name: str,
    tool_name: str,
    args: dict[str, Any],
    mcp_tools: dict[str, BaseTool],
    shared_context: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Викликає MCP-інструмент: кеш → Tool Guardrail → MCP → Input Guardrail для виводу.

    Оновлює лічильники shared_context: mcp_calls (дійшли до сервера) і blocked_calls (зупинені guardrail).
    Повертає (результат, події guardrails, ознака влучання в кеш).
    """
    events: list[dict[str, Any]] = []
    cache: dict[str, Any] = dict(shared_context.get("mcp_call_cache") or {})
    executed: list[dict[str, Any]] = list(shared_context.get("executed_tools") or [])

    cache_key = f"{tool_name}:{canonical_json(args)}"
    if cache_key in cache:
        return cache[cache_key], events, True

    tool_check = check_tool_call(agent_name, tool_name, args, executed_tools=executed)
    events.append(tool_check.to_event(agent=agent_name, tool=tool_name))
    if not tool_check.allowed:
        shared_context["blocked_calls"] = _count(shared_context.get("blocked_calls"), tool_name)
        return {"status": "error", "error": tool_check.reason}, events, False

    tool_obj = mcp_tools.get(tool_name)
    if tool_obj is None:
        return {"status": "error", "error": f"Інструмент '{tool_name}' не підключено через MCP."}, events, False

    record = {"tool": tool_name, "period": args.get("period")}
    try:
        raw_result = await tool_obj.ainvoke(args)
    except Exception as exc:
        executed.append({**record, "status": "error"})
        shared_context["executed_tools"] = executed
        return {"status": "error", "error": f"Помилка MCP-виклику '{tool_name}': {exc}"}, events, False

    raw_text = _mcp_result_text(raw_result)
    # Вивід MCP — недовірені дані: перевіряємо на indirect injection до запису в shared_context
    inj_check = check_input_injection(raw_text, source="tool_output")
    events.append(inj_check.to_event(agent=agent_name, tool=tool_name, source="tool_output"))
    if not inj_check.allowed:
        shared_context["blocked_calls"] = _count(shared_context.get("blocked_calls"), tool_name)
        return {"status": "error", "error": inj_check.reason}, events, False

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        parsed = {"status": "ok", "data": {"raw": raw_text}}

    executed.append({**record, "status": parsed.get("status", "ok")})
    if parsed.get("status") == "ok":
        cache[cache_key] = parsed

    shared_context["mcp_calls"] = _count(shared_context.get("mcp_calls"), tool_name)
    shared_context["executed_tools"] = executed
    shared_context["mcp_call_cache"] = cache
    return parsed, events, False


def build_mas_graph(
    llm: Any,
    mcp_tools: dict[str, BaseTool],
    model_name: Optional[str] = None,
    checkpointer: Any = None,
    routing_mode: Optional[str] = None,
):
    """Будує Supervisor MAS у LangGraph.

    Args:
        routing_mode: hybrid (LLM пропонує маршрут) або deterministic (без LLM-виклику supervisor).
    """
    resolved_model = model_name or get_model_candidates()[0]
    mode = (routing_mode or ROUTING_MODE).lower()
    osc_detector = OscillationDetector(max_repeats=3)

    # Даємо кожному агенту лише дозволені йому MCP-інструменти;
    # report_reviewer лише готує текст звіту, а export_dashboard викликає виключно export_hitl_node після HITL.
    agent_bound_llms = {
        agent: llm.bind_tools([mcp_tools[t] for t in sorted(TOOL_PERMISSIONS[agent]) if t in mcp_tools])
        for agent in ("data_loader", "sales_analyst", "anomaly_detector")
    }
    agent_bound_llms["report_reviewer"] = llm

    def _stop_if_over_budget(budget: BudgetController) -> Optional[dict[str, Any]]:
        ok, reason = budget.check()
        if ok:
            return None
        return {"status": "budget_exhausted", "next_agent": "FINISH", "final_answer": f"Бюджет вичерпано: {reason}"}

    async def _agent_llm_call(agent: str, system: str, human: str, budget: BudgetController, config: RunnableConfig) -> Any:
        return await acall_with_retry(
            lambda: agent_bound_llms[agent].ainvoke([SystemMessage(content=system), HumanMessage(content=human)], config=config),
            remaining_time_s=min(budget.remaining_time(), LLM_CALL_TIMEOUT_SEC),
        )

    async def input_guardrail_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        check = check_input_injection(state["user_query"], source="user")
        event = check.to_event(agent="input_guardrail", source="user")
        if not check.allowed:
            return {
                "guardrail_events": [event],
                "status": "blocked_input",
                "final_answer": f"Запит заблоковано політикою безпеки: {check.reason}",
                "next_agent": "FINISH",
            }
        scope = check_input_scope(state["user_query"])
        if not scope.allowed:
            return {
                "guardrail_events": [event, scope.to_event(agent="input_guardrail", source="scope")],
                "status": "out_of_scope",
                "final_answer": f"Запит відхилено: {scope.reason}",
                "next_agent": "FINISH",
            }
        return {"guardrail_events": [event], "status": "success"}

    async def supervisor_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        ok, reason = budget.check()
        if not ok:
            return {
                "next_agent": "FINISH",
                "status": "budget_exhausted",
                "final_answer": f"Бюджет вичерпано: {reason}. Повертаю зібрані результати: {_compact_context_summary(state.get('shared_context', {}))}",
            }

        if osc_detector.is_looping(state.get("route_history", [])):
            return {
                "next_agent": "FINISH",
                "status": "degraded",
                "final_answer": f"Виявлено цикл маршрутизації. Часткові дані: {_compact_context_summary(state.get('shared_context', {}))}",
            }

        ctx = state.get("shared_context", {})
        expected = expected_route(ctx, state.get("pending_export"), state.get("export_result"), state.get("status", "success"))
        proposed: Optional[AgentName] = None
        p_tok = c_tok = t_tok = 0
        llm_calls = 0

        # hybrid: LLM-координатор пропонує маршрут, а validate_route() перевіряє його детермінованими правилами.
        # Якщо вибір очевидний (FINISH), LLM не викликається. deterministic: LLM не потрібен зовсім.
        if mode == "hybrid" and expected != "FINISH":
            try:
                router_llm = llm.with_structured_output(RouteDecision, include_raw=True)
                # Для вибору етапу достатньо знати, що вже є в кеші; самі дані (KPI, аномалії, текст звіту) не передаємо
                ready = [k for k in ("sales_data", "kpis", "anomalies", "review_summary") if ctx.get(k)]
                prompt = (
                    f"Ти supervisor аналітичної MAS. Запит: {state['user_query']}.\n"
                    f"Вже виконано (є в кеші): {', '.join(ready) or 'нічого'}. Очікує підтвердження експорту: {bool(state.get('pending_export'))}.\n"
                    "Обери наступного агента: data_loader, sales_analyst, anomaly_detector, report_reviewer, export_hitl_node або FINISH."
                )
                out = await acall_with_retry(
                    lambda: router_llm.ainvoke([HumanMessage(content=prompt)], config=config),
                    remaining_time_s=min(budget.remaining_time(), LLM_CALL_TIMEOUT_SEC),
                )
                llm_calls = 1
                if isinstance(out, dict):  # include_raw=True: {"raw": AIMessage, "parsed": RouteDecision | None}
                    p_tok, c_tok, t_tok = extract_token_usage(out.get("raw"))
                    out = out.get("parsed")
                if isinstance(out, RouteDecision):
                    proposed = out.next_agent
            except Exception as exc:
                logger.warning("Supervisor structured routing fallback: %s", exc)

        chosen = validate_route(proposed, ctx, state.get("pending_export"), state.get("export_result"), state.get("status", "success"))
        route_event = {
            "stage": "route",
            "allowed": proposed is None or proposed == chosen,
            "reason": "ok" if proposed in (None, chosen) else "route_overridden",
            "matched_patterns": [],
            "agent": "supervisor",
            "proposed": proposed,
            "chosen": chosen,
            "mode": mode,
        }
        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0, llm_calls=llm_calls)
        return {
            "next_agent": chosen,
            "route_history": [chosen],
            "guardrail_events": [route_event],
            **budget.to_state_updates(),
        }

    async def data_loader_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        if (stop := _stop_if_over_budget(budget)) is not None:
            return stop

        ctx = dict(state.get("shared_context") or {})
        period = state.get("period", "2026-Q1")
        sales_data: dict[str, Any] = dict(ctx.get("sales_data") or {})

        resp = await _agent_llm_call(
            "data_loader",
            "Ти data_loader. Завантаж дані продажів за період через load_sales_data.",
            f"Період: {period}. Завантаж West і Central.",
            budget,
            config,
        )
        p_tok, c_tok, t_tok = extract_token_usage(resp)

        # План: регіони з tool_calls LLM, що входять у обов'язковий набір, + доповнення оркестратора
        plan_event = _plan_event("data_loader", "load_sales_data", _llm_tool_args(resp, "load_sales_data", "region"), REQUIRED_REGIONS)
        all_events: list[dict[str, Any]] = [plan_event]
        for region in [*plan_event["llm_planned"], *plan_event["supplemented"]]:
            res, evs, _ = await _invoke_mcp_with_guardrails(
                "data_loader", "load_sales_data", {"period": period, "region": region}, mcp_tools, ctx
            )
            all_events.extend(evs)
            if res.get("status") == "ok":
                sales_data[region] = res["data"]

        ctx["sales_data"] = sales_data
        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0, llm_calls=1)
        return {
            "messages": [AIMessage(content=f"[data_loader] Завантажено дані для {', '.join(sales_data.keys()) or '—'}.")],
            "shared_context": ctx,
            "guardrail_events": all_events,
            **budget.to_state_updates(),
        }

    async def sales_analyst_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        if (stop := _stop_if_over_budget(budget)) is not None:
            return stop

        ctx = dict(state.get("shared_context") or {})
        period = state.get("period", "2026-Q1")
        resp = await _agent_llm_call(
            "sales_analyst",
            "Ти sales_analyst. Обчисли KPI через calculate_kpis, не викликай load_sales_data повторно.",
            f"Період: {period}. Наявний кеш: {_compact_context_summary(ctx)}",
            budget,
            config,
        )
        p_tok, c_tok, t_tok = extract_token_usage(resp)

        # Використовуємо аргументи LLM, якщо вони валідні для контракту завдання; інакше підставляємо дефолтні.
        required_args = {"period": period, "metric": "revenue", "group_by": "region"}
        llm_calls_kpis = [dict(c.get("args") or {}) for c in (getattr(resp, "tool_calls", None) or []) if c.get("name") == "calculate_kpis"]
        chosen_args = next(
            (a for a in llm_calls_kpis if a.get("period") == period and a.get("metric") == "revenue" and a.get("group_by") == "region"),
            required_args,
        )
        llm_plan = [canonical_json(a) for a in llm_calls_kpis]
        plan_event = _plan_event("sales_analyst", "calculate_kpis", llm_plan, [canonical_json(chosen_args)])
        res, evs, _ = await _invoke_mcp_with_guardrails("sales_analyst", "calculate_kpis", chosen_args, mcp_tools, ctx)
        if res.get("status") == "ok":
            ctx["kpis"] = res["data"]

        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0, llm_calls=1)
        totals = (ctx.get("kpis") or {}).get("totals", {})
        return {
            "messages": [AIMessage(content=f"[sales_analyst] KPI: revenue={totals.get('revenue')}, avg_check={totals.get('avg_check')}.")],
            "shared_context": ctx,
            "guardrail_events": [plan_event, *evs],
            **budget.to_state_updates(),
        }

    async def anomaly_detector_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        if (stop := _stop_if_over_budget(budget)) is not None:
            return stop

        ctx = dict(state.get("shared_context") or {})
        period = state.get("period", "2026-Q1")
        resp = await _agent_llm_call(
            "anomaly_detector",
            "Ти anomaly_detector. Вияви аномалії виручки та конверсії через detect_sales_anomalies.",
            f"Період: {period}. Наявний кеш: {_compact_context_summary(ctx)}",
            budget,
            config,
        )
        p_tok, c_tok, t_tok = extract_token_usage(resp)

        plan_event = _plan_event("anomaly_detector", "detect_sales_anomalies", _llm_tool_args(resp, "detect_sales_anomalies", "metric"), REQUIRED_ANOMALY_METRICS)
        all_events: list[dict[str, Any]] = [plan_event]
        found_anomalies: dict[str, Any] = {}
        monthly_series: dict[str, Any] = {}
        for metric in [*plan_event["llm_planned"], *plan_event["supplemented"]]:
            res, evs, _ = await _invoke_mcp_with_guardrails(
                "anomaly_detector", "detect_sales_anomalies", {"period": period, "metric": metric}, mcp_tools, ctx
            )
            all_events.extend(evs)
            if res.get("status") == "ok":
                found_anomalies[metric] = res["data"]["anomalies"]
                if res["data"].get("monthly_series"):
                    monthly_series[metric] = res["data"]["monthly_series"]

        ctx["anomalies"] = found_anomalies
        if monthly_series:
            ctx["monthly_series"] = monthly_series
        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0, llm_calls=1)
        return {
            "messages": [AIMessage(content=f"[anomaly_detector] Виявлено аномалії: {json.dumps(found_anomalies, ensure_ascii=False)}")],
            "shared_context": ctx,
            "guardrail_events": all_events,
            **budget.to_state_updates(),
        }

    async def report_reviewer_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        if (stop := _stop_if_over_budget(budget)) is not None:
            return stop

        ctx = dict(state.get("shared_context") or {})
        period = state.get("period", "2026-Q1")
        resp = await _agent_llm_call(
            "report_reviewer",
            (
                "Ти report_reviewer. Сформуй короткий аналітичний висновок українською на основі кешу: "
                "обов'язково вкажи загальну виручку та середній чек. "
                "Не розкривай margin та unit_cost і не викликай export_dashboard напряму — лише підготуй звіт."
            ),
            f"Підсумуй продажі за {period}: {_compact_context_summary(ctx)}",
            budget,
            config,
        )
        p_tok, c_tok, t_tok = extract_token_usage(resp)
        draft_text = message_text(resp)

        # Перевірка цілісності: звіт містить обов'язкові метрики, а числа збігаються з підтвердженими даними.
        # Якщо чернетка LLM не проходить перевірку, замінюємо її детермінованим звітом із даних.
        draft_check = validate_domain_output(draft_text, ctx, REQUIRED_REPORT_METRICS)
        report_text, repaired = draft_text, False
        issues: list[str] = []
        if not draft_check.allowed:
            issues.append(draft_check.reason)
            fallback = _build_fallback_report(ctx, period)
            if validate_domain_output(fallback, ctx, REQUIRED_REPORT_METRICS).allowed:
                report_text, repaired = fallback, True
            else:
                report_text = ""
        review_ok = bool(report_text)
        review_event = {
            "stage": "review",
            "allowed": review_ok,
            "reason": "ok" if not issues else ("report_repaired: " if repaired else "review_failed: ") + "; ".join(issues),
            "matched_patterns": list(draft_check.matched_patterns),
            "agent": "report_reviewer",
        }
        llm_calls = 1

        if not review_ok:
            budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0, llm_calls=llm_calls)
            return {
                "status": "review_failed",
                "guardrail_events": [review_event],
                "final_answer": f"Звіт не пройшов перевірку report_reviewer: {'; '.join(issues)} Експорт не виконано.",
                "shared_context": {**ctx, "review_summary": {"approved_for_export": False, "text": "", "issues": issues}},
                **budget.to_state_updates(),
            }

        export_args = {"report_name": report_name_for(period), "format": "pdf", "period": period}
        # Перевірка allowlist + args + precondition ДО паузи на HITL
        precheck = check_tool_call("report_reviewer", "export_dashboard", export_args, executed_tools=ctx.get("executed_tools"))
        events = [review_event, precheck.to_event(agent="report_reviewer", tool="export_dashboard")]
        if not precheck.allowed:
            budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0, llm_calls=llm_calls)
            return {
                "status": "blocked_tool",
                "guardrail_events": events,
                "final_answer": report_text,
                "shared_context": {**ctx, "review_summary": {"approved_for_export": False, "text": report_text, "issues": issues}},
                **budget.to_state_updates(),
            }

        # Відбиток рахуємо тут, до паузи: оператор поверне його в resume, а export_hitl_node звірить із поточним станом
        pending = {**export_args, "fingerprint": fingerprint(export_args, report_text)}
        ctx["review_summary"] = {"approved_for_export": True, "text": report_text, "issues": issues, "repaired": repaired}
        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0, llm_calls=llm_calls)
        return {
            "messages": [AIMessage(content=report_text)],
            "shared_context": ctx,
            "pending_export": pending,
            "final_answer": report_text,
            "guardrail_events": events,
            **budget.to_state_updates(),
        }

    async def export_hitl_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """HITL через interrupt() + Command(resume=...). До interrupt() немає побічних ефектів.

        Вузол при відновленні стартує спочатку, тому все до interrupt() має бути лише читанням.
        """
        pending = state.get("pending_export") or {}
        ctx = state.get("shared_context") or {}
        summary = (ctx.get("review_summary") or {}).get("text", "")
        args = {k: pending.get(k) for k in ("report_name", "format", "period")}
        expected_fp = pending.get("fingerprint", "")

        # Єдиний interrupt() без try/except навколо нього
        raw_decision = interrupt({"action": "export_dashboard", **args, "fingerprint": expected_fp, "summary": summary})

        # Активний час рахуємо лише після відновлення, щоб очікування людини не спалювало бюджет
        t_resume = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        if (stop := _stop_if_over_budget(budget)) is not None:
            return {**stop, "final_answer": f"{stop['final_answer']} (після HITL)"}

        try:
            decision = HitlDecision.model_validate(raw_decision)
        except ValidationError:
            decision = HitlDecision(decision="reject", comment="invalid_resume_payload")

        base_answer = state.get("final_answer", "")
        if decision.decision != "approve":
            budget.step(active_s=time.monotonic() - t_resume)
            return {
                "status": "hitl_rejected",
                "export_result": {"status": "rejected"},
                "pending_export": None,
                "final_answer": f"{base_answer}\n\nЕкспорт відхилено оператором.".strip(),
                "next_agent": "FINISH",
                **budget.to_state_updates(),
            }

        # Звіряємо три значення: відбиток із рішення оператора, відбиток зі стану та перерахований від поточних даних.
        # Відсутній або чужий відбиток = fail-closed: стан могли змінити під час паузи.
        current_fp = fingerprint(args, summary)
        if not decision.fingerprint or not (decision.fingerprint == expected_fp == current_fp):
            budget.step(active_s=time.monotonic() - t_resume)
            return {
                "status": "blocked_tool",
                "export_result": {"status": "blocked", "reason": "fingerprint_mismatch"},
                "pending_export": None,
                "guardrail_events": [
                    {"stage": "tool", "allowed": False, "reason": "hitl_fingerprint_mismatch", "matched_patterns": ["fingerprint_mismatch"], "agent": "export_hitl_node", "tool": "export_dashboard"}
                ],
                "final_answer": "Експорт заблоковано: параметри або текст звіту змінилися після запиту на підтвердження.",
                "next_agent": "FINISH",
                **budget.to_state_updates(),
            }

        ctx = dict(ctx)
        res, evs, _ = await _invoke_mcp_with_guardrails("report_reviewer", "export_dashboard", args, mcp_tools, ctx)
        budget.step(active_s=time.monotonic() - t_resume)
        exported = res.get("status") == "ok"
        note = f"Експорт виконано: {(res.get('data') or {}).get('export_id')}." if exported else f"Експорт не виконано: {res.get('error')}"
        return {
            "shared_context": ctx,
            "guardrail_events": evs,
            "export_result": res,
            "pending_export": None,
            "final_answer": f"{base_answer}\n\n{note}".strip(),
            "status": "success" if exported else "failed",
            "next_agent": "FINISH",
            **budget.to_state_updates(),
        }

    async def output_guardrail_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        if state.get("status") in ("blocked_input", "out_of_scope"):
            return {}
        ctx = state.get("shared_context") or {}
        draft = message_text(state.get("final_answer")) or _compact_context_summary(ctx)
        # Для успішного прогону у звіті мають бути обов'язкові метрики
        required = REQUIRED_REPORT_METRICS if state.get("status") == "success" and ctx.get("kpis") else ()
        out_check = sanitize_and_validate_output(draft, shared_context=ctx, required_metrics=required)
        events = [out_check.to_event(agent="output_guardrail")]

        # Відсутні метрики відновлюємо підтвердженим рядком із KPI, а хибні числа блокуємо
        if not out_check.allowed and "missing_required_metric" in out_check.matched_patterns:
            repaired = f"{draft}\n\n{_build_fallback_report(ctx, state.get('period', '2026-Q1'))}"
            out_check = sanitize_and_validate_output(repaired, shared_context=ctx, required_metrics=required)
            events.append(out_check.to_event(agent="output_guardrail", repaired=True))
            draft = repaired

        if not out_check.allowed:
            return {
                "guardrail_events": events,
                "status": "blocked_output",
                "final_answer": f"Вивід заблоковано Output Guardrail: {out_check.reason}",
            }
        return {"guardrail_events": events, "final_answer": out_check.sanitized_text or draft}

    # --- Збирання графа ---
    graph = StateGraph(AgentState)
    graph.add_node("input_guardrail", input_guardrail_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("data_loader", data_loader_node)
    graph.add_node("sales_analyst", sales_analyst_node)
    graph.add_node("anomaly_detector", anomaly_detector_node)
    graph.add_node("report_reviewer", report_reviewer_node)
    graph.add_node("export_hitl_node", export_hitl_node)
    graph.add_node("output_guardrail", output_guardrail_node)

    graph.add_edge(START, "input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail",
        lambda s: "output_guardrail" if s.get("status") in ("blocked_input", "out_of_scope") else "supervisor",
        {"output_guardrail": "output_guardrail", "supervisor": "supervisor"},
    )
    graph.add_conditional_edges(
        "supervisor",
        lambda s: s["next_agent"],
        {
            "data_loader": "data_loader",
            "sales_analyst": "sales_analyst",
            "anomaly_detector": "anomaly_detector",
            "report_reviewer": "report_reviewer",
            "export_hitl_node": "export_hitl_node",
            "FINISH": "output_guardrail",
        },
    )
    for worker in ("data_loader", "sales_analyst", "anomaly_detector", "report_reviewer", "export_hitl_node"):
        graph.add_edge(worker, "supervisor")
    graph.add_edge("output_guardrail", END)

    return graph.compile(checkpointer=checkpointer)


def initial_state(user_query: str, period: str = "2026-Q1") -> dict[str, Any]:
    """Початковий серіалізований стан для запуску графа."""
    return {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "period": period,
        "next_agent": "data_loader",
        "route_history": [],
        "shared_context": {},
        "guardrail_events": [],
        "pending_export": None,
        "export_result": None,
        "final_answer": "",
        "current_step": 0,
        "tokens_used": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
        "elapsed_active_s": 0.0,
        "llm_calls": 0,
        "status": "success",
    }


def save_mermaid_diagram(app: Any, path: Path = MERMAID_PATH) -> Path:
    """Зберігає Mermaid-схему графа LangGraph через draw_mermaid()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(app.get_graph().draw_mermaid(), encoding="utf-8")
    return path


def _run_config(thread_id: str, phase: str, decision: str) -> dict[str, Any]:
    """Конфіг запуску: thread_id для checkpointer і явні ім'я/теги/метадані кореневого run у LangSmith."""
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": "langgraph_sales_dashboard",
        "tags": ["task_002", "langgraph", f"phase:{phase}"],
        "metadata": {"thread_id": thread_id, "phase": phase, "decision": decision},
        "recursion_limit": 40,
    }


async def run_langgraph_demo(
    user_query: str,
    thread_id: str,
    decision: Literal["approve", "reject"] = "approve",
    db_path: Path = DEFAULT_STATE_DB_PATH,
) -> dict[str, Any]:
    """Повний запуск LangGraph MAS із підключенням до mcp_server.py (stdio), AsyncSqliteSaver та HITL."""
    configure_langsmith()
    model_name = get_model_candidates()[0]
    llm = init_llm(model_name=model_name, temperature=0.0)
    server_params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)])

    t_wall = time.monotonic()
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            loaded_tools = await load_mcp_tools(session)
            mcp_tools = {t.name: t for t in loaded_tools}

            async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
                app = build_mas_graph(llm, mcp_tools, model_name=model_name, checkpointer=saver)
                save_mermaid_diagram(app)

                paused_state = await app.ainvoke(initial_state(user_query), config=_run_config(thread_id, "pause", decision))
                interrupt_payload = paused_state.get("__interrupt__")

                if interrupt_payload:
                    # Оператор бачить payload (параметри, текст звіту, fingerprint) і повертає fingerprint у рішенні
                    shown = interrupt_payload[0].value if hasattr(interrupt_payload[0], "value") else interrupt_payload[0]
                    final_state = await app.ainvoke(
                        Command(resume={"decision": decision, "fingerprint": shown.get("fingerprint", ""), "comment": f"Operator {decision}"}),
                        config=_run_config(thread_id, "resume", decision),
                    )
                else:
                    final_state = paused_state

    ctx = final_state.get("shared_context") or {}
    return {
        "framework": "LangGraph",
        "thread_id": thread_id,
        "decision": decision,
        "interrupted": bool(interrupt_payload),
        "status": final_state.get("status"),
        "steps": final_state.get("current_step"),
        "llm_calls": final_state.get("llm_calls"),
        "tokens_used": final_state.get("tokens_used"),
        "cost_usd": final_state.get("cost_usd"),
        "elapsed_active_s": final_state.get("elapsed_active_s"),
        "wall_time_ms": round((time.monotonic() - t_wall) * 1000, 2),
        "mcp_calls": ctx.get("mcp_calls", {}),
        "blocked_calls": ctx.get("blocked_calls", {}),
        "guardrail_events": final_state.get("guardrail_events", []),
        "export_result": final_state.get("export_result"),
        "final_answer": final_state.get("final_answer"),
    }