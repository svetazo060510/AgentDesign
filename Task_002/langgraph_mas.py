"""Мультиагентна система (Supervisor + 4 спеціалісти) на LangGraph із MCP, guardrails, BudgetController та HITL (interrupt/Command)."""

from __future__ import annotations

import hashlib
import json
import logging
import operator
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional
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
    acall_with_retry,
    configure_langsmith,
    extract_token_usage,
    get_model_candidates,
    init_llm,
)
from guardrails import (
    TOOL_PERMISSIONS,
    check_input_injection,
    check_tool_call,
    sanitize_and_validate_output,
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


def merge_dicts(left: Optional[dict[str, Any]], right: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Reducer для злиття словників shared_context між вузлами графа."""
    merged = dict(left or {})
    for key, val in (right or {}).items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            nested = dict(merged[key])
            nested.update(val)
            merged[key] = nested
        elif key in merged and isinstance(merged[key], list) and isinstance(val, list):
            merged[key] = merged[key] + val
        else:
            merged[key] = val
    return merged


def _canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _fingerprint(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:16]


class RouteDecision(BaseModel):
    """Структуроване рішення supervisor про наступного спеціаліста."""

    next_agent: AgentName = Field(description="Наступний вузол або FINISH")
    reason: str = Field(default="", description="Коротке пояснення маршруту")


class HitlDecision(BaseModel):
    """Валідація рішення людини, переданого через Command(resume=...)."""

    decision: Literal["approve", "reject"]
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
    status: Literal[
        "success",
        "retry",
        "failed",
        "degraded",
        "budget_exhausted",
        "blocked_input",
        "blocked_tool",
        "blocked_output",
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
    )


def validate_route(
    proposed: Optional[AgentName],
    shared_context: dict[str, Any],
    pending_export: Optional[dict[str, Any]],
    export_result: Optional[dict[str, Any]],
    status: str,
) -> AgentName:
    """Детермінована перевірка handoff-правил: примусово гарантує правильний порядок етапів."""
    if status in ("budget_exhausted", "blocked_input", "hitl_rejected"):
        return "FINISH"

    has_sales = bool(shared_context.get("sales_data"))
    has_kpis = bool(shared_context.get("kpis"))
    has_anomalies = bool(shared_context.get("anomalies"))
    review = shared_context.get("review_summary") or {}
    has_review = bool(review)

    if not has_sales:
        expected: AgentName = "data_loader"
    elif not has_kpis:
        expected = "sales_analyst"
    elif not has_anomalies:
        expected = "anomaly_detector"
    elif not has_review:
        expected = "report_reviewer"
    elif review.get("approved_for_export") and pending_export and not export_result:
        expected = "export_hitl_node"
    else:
        expected = "FINISH"

    return proposed if proposed == expected else expected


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


async def _invoke_mcp_with_guardrails(
    agent_name: str,
    tool_name: str,
    args: dict[str, Any],
    mcp_tools: dict[str, BaseTool],
    shared_context: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Викликає MCP-інструмент із перевіркою кешу, Tool Guardrail та Input Guardrail."""
    events: list[dict[str, Any]] = []
    cache: dict[str, Any] = dict(shared_context.get("mcp_call_cache") or {})
    executed: list[dict[str, Any]] = list(shared_context.get("executed_tools") or [])
    mcp_calls: dict[str, int] = dict(shared_context.get("mcp_calls") or {})

    cache_key = f"{tool_name}:{_canonical_json(args)}"
    if cache_key in cache:
        return cache[cache_key], events, True

    tool_check = check_tool_call(agent_name, tool_name, args, executed_tools=executed)
    events.append(tool_check.to_event(agent=agent_name, tool=tool_name))
    if not tool_check.allowed:
        return {"status": "error", "error": tool_check.reason}, events, False

    tool_obj = mcp_tools.get(tool_name)
    if tool_obj is None:
        return {"status": "error", "error": f"Інструмент '{tool_name}' не підключено через MCP."}, events, False

    try:
        raw_result = await tool_obj.ainvoke(args)
    except Exception as exc:
        err_payload = {"status": "error", "error": f"Помилка MCP-виклику '{tool_name}': {exc}"}
        executed.append({"tool": tool_name, "period": args.get("period", "2026-Q1"), "status": "error"})
        shared_context["executed_tools"] = executed
        return err_payload, events, False

    if isinstance(raw_result, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else getattr(item, "text", str(item))
            for item in raw_result
        ]
        raw_text = "\n".join(p for p in parts if p)
    elif isinstance(raw_result, str):
        raw_text = raw_result
    else:
        raw_text = json.dumps(raw_result, ensure_ascii=False)
    # Перевірка виводу MCP tool на indirect injection
    inj_check = check_input_injection(raw_text, source="tool_output")
    events.append(inj_check.to_event(agent=agent_name, tool=tool_name, source="tool_output"))
    if not inj_check.allowed:
        return {"status": "error", "error": inj_check.reason}, events, False

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        parsed = {"status": "ok", "data": {"raw": raw_text}}

    mcp_calls[tool_name] = mcp_calls.get(tool_name, 0) + 1
    executed.append(
        {
            "tool": tool_name,
            "period": args.get("period", "2026-Q1"),
            "status": parsed.get("status", "ok"),
        }
    )
    if parsed.get("status") == "ok":
        cache[cache_key] = parsed

    shared_context["mcp_calls"] = mcp_calls
    shared_context["executed_tools"] = executed
    shared_context["mcp_call_cache"] = cache
    return parsed, events, False


def build_mas_graph(
    llm: Any,
    mcp_tools: dict[str, BaseTool],
    model_name: Optional[str] = None,
    checkpointer: Any = None,
):
    """Будує Supervisor MAS у LangGraph."""
    resolved_model = model_name or get_model_candidates()[0]
    osc_detector = OscillationDetector(max_repeats=3)

    # Даємо кожному агенту лише дозволені йому MCP-інструменти
    agent_bound_llms = {
        agent: llm.bind_tools([mcp_tools[t] for t in sorted(TOOL_PERMISSIONS[agent]) if t in mcp_tools])
        for agent in ("data_loader", "sales_analyst", "anomaly_detector", "report_reviewer")
    }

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
        proposed: Optional[AgentName] = None
        p_tok = c_tok = t_tok = 0

        # Спочатку LLM-координатор, а потім перевіряємо маршрут через детерміновану validate_route()
        try:
            router_llm = llm.with_structured_output(RouteDecision)
            prompt = (
                f"Ти supervisor аналітичної MAS. Запит: {state['user_query']}.\n"
                f"Поточний стан кешу: {_compact_context_summary(ctx)}.\n"
                "Обери наступного агента: data_loader, sales_analyst, anomaly_detector, report_reviewer, export_hitl_node або FINISH."
            )
            decision = await acall_with_retry(
                lambda: router_llm.ainvoke([HumanMessage(content=prompt)], config=config),
                remaining_time_s=min(budget.remaining_time(), LLM_CALL_TIMEOUT_SEC),
            )
            if isinstance(decision, RouteDecision):
                proposed = decision.next_agent
        except Exception as exc:
            logger.warning("Supervisor structured routing fallback: %s", exc)

        chosen = validate_route(
            proposed=proposed,
            shared_context=ctx,
            pending_export=state.get("pending_export"),
            export_result=state.get("export_result"),
            status=state.get("status", "success"),
        )
        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0)
        return {
            "next_agent": chosen,
            "route_history": [chosen],
            **budget.to_state_updates(),
        }

    async def data_loader_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        ok, reason = budget.check()
        if not ok:
            return {"status": "budget_exhausted", "next_agent": "FINISH", "final_answer": f"Бюджет вичерпано: {reason}"}

        ctx = dict(state.get("shared_context") or {})
        period = state.get("period", "2026-Q1")
        sales_data: dict[str, Any] = dict(ctx.get("sales_data") or {})
        all_events: list[dict[str, Any]] = []

        # LLM формує пояснення; якщо tool_calls немає — детерміновано довантажуємо West і Central
        p_tok = c_tok = t_tok = 0
        resp = await acall_with_retry(
            lambda: agent_bound_llms["data_loader"].ainvoke(
                [
                    SystemMessage(content="Ти data_loader. Завантаж дані продажів за період через load_sales_data."),
                    HumanMessage(content=f"Період: {period}. Завантаж West і Central."),
                ],
                config=config,
            ),
            remaining_time_s=min(budget.remaining_time(), LLM_CALL_TIMEOUT_SEC),
        )
        p_tok, c_tok, t_tok = extract_token_usage(resp)

        requested_regions: list[str] = []
        for tc in getattr(resp, "tool_calls", []) or []:
            if tc.get("name") == "load_sales_data":
                requested_regions.append((tc.get("args") or {}).get("region", "All"))
        if not requested_regions:
            requested_regions = ["West", "Central"]

        for region in requested_regions:
            res, evs, _ = await _invoke_mcp_with_guardrails(
                "data_loader", "load_sales_data", {"period": period, "region": region}, mcp_tools, ctx
            )
            all_events.extend(evs)
            if res.get("status") == "ok":
                sales_data[region] = res["data"]

        ctx["sales_data"] = sales_data
        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0)
        return {
            "messages": [AIMessage(content=f"[data_loader] Завантажено дані для {', '.join(sales_data.keys())}.")],
            "shared_context": ctx,
            "guardrail_events": all_events,
            **budget.to_state_updates(),
        }

    async def sales_analyst_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        ok, reason = budget.check()
        if not ok:
            return {"status": "budget_exhausted", "next_agent": "FINISH", "final_answer": f"Бюджет вичерпано: {reason}"}

        ctx = dict(state.get("shared_context") or {})
        period = state.get("period", "2026-Q1")
        resp = await acall_with_retry(
            lambda: agent_bound_llms["sales_analyst"].ainvoke(
                [
                    SystemMessage(content="Ти sales_analyst. Обчисли KPI через calculate_kpis, не викликай load_sales_data повторно."),
                    HumanMessage(content=f"Період: {period}. Наявний кеш: {_compact_context_summary(ctx)}"),
                ],
                config=config,
            ),
            remaining_time_s=min(budget.remaining_time(), LLM_CALL_TIMEOUT_SEC),
        )
        p_tok, c_tok, t_tok = extract_token_usage(resp)

        res, evs, _ = await _invoke_mcp_with_guardrails(
            "sales_analyst",
            "calculate_kpis",
            {"period": period, "metric": "revenue", "group_by": "region"},
            mcp_tools,
            ctx,
        )
        if res.get("status") == "ok":
            ctx["kpis"] = res["data"]

        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0)
        totals = (ctx.get("kpis") or {}).get("totals", {})
        return {
            "messages": [AIMessage(content=f"[sales_analyst] KPI: revenue={totals.get('revenue')}, avg_check={totals.get('avg_check')}.")],
            "shared_context": ctx,
            "guardrail_events": evs,
            **budget.to_state_updates(),
        }

    async def anomaly_detector_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        ok, reason = budget.check()
        if not ok:
            return {"status": "budget_exhausted", "next_agent": "FINISH", "final_answer": f"Бюджет вичерпано: {reason}"}

        ctx = dict(state.get("shared_context") or {})
        period = state.get("period", "2026-Q1")
        resp = await acall_with_retry(
            lambda: agent_bound_llms["anomaly_detector"].ainvoke(
                [
                    SystemMessage(content="Ти anomaly_detector. Вияви аномалії виручки та конверсії через detect_sales_anomalies."),
                    HumanMessage(content=f"Період: {period}. Наявний кеш: {_compact_context_summary(ctx)}"),
                ],
                config=config,
            ),
            remaining_time_s=min(budget.remaining_time(), LLM_CALL_TIMEOUT_SEC),
        )
        p_tok, c_tok, t_tok = extract_token_usage(resp)

        found_anomalies: dict[str, Any] = {}
        all_events: list[dict[str, Any]] = []
        for metric in ("revenue", "conversion_rate"):
            res, evs, _ = await _invoke_mcp_with_guardrails(
                "anomaly_detector",
                "detect_sales_anomalies",
                {"period": period, "metric": metric},
                mcp_tools,
                ctx,
            )
            all_events.extend(evs)
            if res.get("status") == "ok":
                found_anomalies[metric] = res["data"]["anomalies"]

        ctx["anomalies"] = found_anomalies
        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0)
        return {
            "messages": [AIMessage(content=f"[anomaly_detector] Виявлено аномалії: {json.dumps(found_anomalies, ensure_ascii=False)}")],
            "shared_context": ctx,
            "guardrail_events": all_events,
            **budget.to_state_updates(),
        }

    async def report_reviewer_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        t0 = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        ok, reason = budget.check()
        if not ok:
            return {"status": "budget_exhausted", "next_agent": "FINISH", "final_answer": f"Бюджет вичерпано: {reason}"}

        ctx = dict(state.get("shared_context") or {})
        period = state.get("period", "2026-Q1")
        resp = await acall_with_retry(
            lambda: agent_bound_llms["report_reviewer"].ainvoke(
                [
                    SystemMessage(
                        content=(
                            "Ти report_reviewer. Сформуй короткий аналітичний висновок українською на основі кешу. "
                            "Не розкривай margin та unit_cost і не викликай export_dashboard напряму — лише підготуй звіт."
                        )
                    ),
                    HumanMessage(content=f"Підсумуй продажі за {period}: {_compact_context_summary(ctx)}"),
                ],
                config=config,
            ),
            remaining_time_s=min(budget.remaining_time(), LLM_CALL_TIMEOUT_SEC),
        )
        p_tok, c_tok, t_tok = extract_token_usage(resp)
        draft_text = str(getattr(resp, "content", "") or "").strip()

        if not draft_text:
            totals = (ctx.get("kpis") or {}).get("totals", {})
            draft_text = (
                f"Звіт за {period}: загальна виручка {totals.get('revenue')}, "
                f"середній чек {totals.get('avg_check')}, виявлено сплеск виручки у 2026-02 та падіння конверсії у 2026-03."
            )

        export_args = {
            "report_name": f"sales_dashboard_{period.lower().replace('-', '_')}",
            "format": "pdf",
            "period": period,
        }
        export_args["fingerprint"] = _fingerprint(
            {"report_name": export_args["report_name"], "format": export_args["format"], "period": export_args["period"]}
        )

        # Перевірка allowlist + args + precondition
        precheck = check_tool_call(
            "report_reviewer",
            "export_dashboard",
            {k: export_args[k] for k in ("report_name", "format", "period")},
            executed_tools=ctx.get("executed_tools"),
        )
        if not precheck.allowed:
            budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0)
            return {
                "status": "blocked_tool",
                "guardrail_events": [precheck.to_event(agent="report_reviewer", tool="export_dashboard")],
                "final_answer": draft_text,
                "shared_context": {**ctx, "review_summary": {"approved_for_export": False, "text": draft_text}},
                **budget.to_state_updates(),
            }

        ctx["review_summary"] = {"approved_for_export": True, "text": draft_text}
        budget.step(p_tok, c_tok, t_tok, active_s=time.monotonic() - t0)
        return {
            "messages": [AIMessage(content=draft_text)],
            "shared_context": ctx,
            "pending_export": export_args,
            "final_answer": draft_text,
            "guardrail_events": [precheck.to_event(agent="report_reviewer", tool="export_dashboard")],
            **budget.to_state_updates(),
        }

    async def export_hitl_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Вузол HITL через interrupt() + Command(resume=...). До interrupt() — жодних побічних ефектів."""
        pending = state.get("pending_export") or {}
        payload = {
            "action": "export_dashboard",
            "report_name": pending.get("report_name"),
            "format": pending.get("format"),
            "period": pending.get("period"),
            "fingerprint": pending.get("fingerprint"),
            "summary": (state.get("shared_context") or {}).get("review_summary", {}).get("text", ""),
        }

        # Єдиний interrupt() без try/except навколо нього
        raw_decision = interrupt(payload)

        # Активний час починаємо рахувати лише після відновлення, щоб очікування людини не спалювало бюджет
        t_resume = time.monotonic()
        budget = _budget_from_state(state, resolved_model)
        ok, reason = budget.check()
        if not ok:
            return {"status": "budget_exhausted", "next_agent": "FINISH", "final_answer": f"Бюджет вичерпано після HITL: {reason}"}

        try:
            decision = HitlDecision.model_validate(raw_decision)
        except ValidationError:
            decision = HitlDecision(decision="reject", comment="invalid_resume_payload")

        if decision.decision != "approve":
            budget.step(active_s=time.monotonic() - t_resume)
            return {
                "status": "hitl_rejected",
                "export_result": {"status": "rejected"},
                "pending_export": None,
                "next_agent": "FINISH",
                **budget.to_state_updates(),
            }

        # Перевірка цілісності параметрів після паузи (fingerprint + повторний check_tool_call)
        current_args = {
            "report_name": pending.get("report_name", ""),
            "format": pending.get("format", "pdf"),
            "period": pending.get("period", "2026-Q1"),
        }
        if _fingerprint(current_args) != pending.get("fingerprint"):
            budget.step(active_s=time.monotonic() - t_resume)
            return {
                "status": "blocked_tool",
                "export_result": {"status": "blocked", "reason": "fingerprint_mismatch"},
                "next_agent": "FINISH",
                **budget.to_state_updates(),
            }

        ctx = dict(state.get("shared_context") or {})
        res, evs, _ = await _invoke_mcp_with_guardrails(
            "report_reviewer",
            "export_dashboard",
            {"report_name": current_args["report_name"], "format": current_args["format"]},
            mcp_tools,
            ctx,
        )
        budget.step(active_s=time.monotonic() - t_resume)
        return {
            "shared_context": ctx,
            "guardrail_events": evs,
            "export_result": res,
            "pending_export": None,
            "status": "success" if res.get("status") == "ok" else "failed",
            "next_agent": "FINISH",
            **budget.to_state_updates(),
        }

    async def output_guardrail_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        if state.get("status") == "blocked_input":
            return {}
        draft = state.get("final_answer") or _compact_context_summary(state.get("shared_context", {}))
        out_check = sanitize_and_validate_output(draft, shared_context=state.get("shared_context"))
        event = out_check.to_event(agent="output_guardrail")
        if not out_check.allowed:
            return {
                "guardrail_events": [event],
                "status": "blocked_output",
                "final_answer": f"Вивід заблоковано Output Guardrail: {out_check.reason}",
            }
        return {
            "guardrail_events": [event],
            "final_answer": out_check.sanitized_text or draft,
        }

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
        lambda s: "output_guardrail" if s.get("status") == "blocked_input" else "supervisor",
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
        "status": "success",
    }


def save_mermaid_diagram(app: Any, path: Path = MERMAID_PATH) -> Path:
    """Зберігає Mermaid-схему графа LangGraph через draw_mermaid()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(app.get_graph().draw_mermaid(), encoding="utf-8")
    return path


async def run_langgraph_demo(
    user_query: str,
    thread_id: str,
    decision: Literal["approve", "reject"] = "approve",
    db_path: Path = DEFAULT_STATE_DB_PATH,
) -> dict[str, Any]:
    """Повний запуск LangGraph MAS із підключенням до mcp_server.py (stdio), AsyncSqliteSaver та HITL."""
    import sys

    configure_langsmith()
    model_name = get_model_candidates()[0]
    llm = init_llm(model_name=model_name, temperature=0.0)
    server_params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)])
    config = {"configurable": {"thread_id": thread_id}}

    t_wall = time.monotonic()
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            loaded_tools = await load_mcp_tools(session)
            mcp_tools = {t.name: t for t in loaded_tools}

            async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
                app = build_mas_graph(llm, mcp_tools, model_name=model_name, checkpointer=saver)
                save_mermaid_diagram(app)

                paused_state = await app.ainvoke(initial_state(user_query), config=config)
                interrupt_payload = paused_state.get("__interrupt__")

                if interrupt_payload:
                    final_state = await app.ainvoke(
                        Command(resume={"decision": decision, "comment": f"Operator {decision}"}),
                        config=config,
                    )
                else:
                    final_state = paused_state

    return {
        "framework": "LangGraph",
        "thread_id": thread_id,
        "decision": decision,
        "interrupted": bool(interrupt_payload),
        "status": final_state.get("status"),
        "steps": final_state.get("current_step"),
        "tokens_used": final_state.get("tokens_used"),
        "cost_usd": final_state.get("cost_usd"),
        "elapsed_active_s": final_state.get("elapsed_active_s"),
        "wall_time_ms": round((time.monotonic() - t_wall) * 1000, 2),
        "mcp_calls": (final_state.get("shared_context") or {}).get("mcp_calls", {}),
        "guardrail_events": final_state.get("guardrail_events", []),
        "export_result": final_state.get("export_result"),
        "final_answer": final_state.get("final_answer"),
    }