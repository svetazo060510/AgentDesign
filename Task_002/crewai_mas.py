"""Мультиагентна система на CrewAI із MCP (stdio), guardrails, HITL та LangSmith @traceable."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable, Optional

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool
from langsmith import traceable
from pydantic import BaseModel, Field

from config import (
    configure_langsmith,
    estimate_cost_usd,
    get_model_candidates,
    message_text,
)
from domain import canonical_json, report_name_for
from mcp_bridge import MCPBridge
from guardrails import (
    TOOL_PERMISSIONS,
    check_input_injection,
    check_tool_call,
    sanitize_and_validate_output,
)

logger = logging.getLogger(__name__)



@traceable(name="mcp_tool_call", run_type="tool")
def _traced_mcp_call(caller: Callable[[str, dict[str, Any]], str], tool_name: str, arguments: dict[str, Any]) -> str:
    """Окремий span LangSmith для кожного реального MCP-виклику (видно в дереві трейсу CrewAI)."""
    return caller(tool_name, arguments)


class _LoadSalesInput(BaseModel):
    period: str = Field(description="Період у форматі YYYY-Q[1-4], наприклад 2026-Q1")
    region: str = Field(default="All", description="Регіон: West, Central або All")


class _CalcKpisInput(BaseModel):
    period: str = Field(description="Період у форматі YYYY-Q[1-4]")
    metric: str = Field(default="revenue", description="revenue, orders, avg_check або conversion_rate")
    group_by: str = Field(default="region", description="region, month або category")


class _AnomaliesInput(BaseModel):
    period: str = Field(description="Період у форматі YYYY-Q[1-4]")
    metric: str = Field(default="revenue", description="revenue або conversion_rate")


class _ExportInput(BaseModel):
    report_name: str = Field(description="Безпечна назва звіту (A-Za-z0-9_-)")
    format: str = Field(default="pdf", description="Формат: pdf, html, json або csv")
    period: str = Field(..., description="Період аналізу у форматі YYYY-Q[1-4]")


class GuardedMCPTool(BaseTool):
    """Обгортка MCP tool для CrewAI з allowlist, кешем, indirect-injection check та HITL."""

    name: str
    description: str
    agent_role_key: str
    # Any, а не dict: pydantic копіює dict-поля під час валідації, і кожен інструмент отримав би власну копію
    # стану (ключі hitl_rejected, export_result, kpis, кеш не були б спільними). Any зберігає ідентичність об'єкта.
    shared_state: Any
    approval_fn: Optional[Callable[[dict[str, Any]], bool]] = None
    mcp_caller: Callable[[str, dict[str, Any]], str]

    def _run(self, **kwargs: Any) -> str:
        executed: list[dict[str, Any]] = self.shared_state.setdefault("executed_tools", [])
        events: list[dict[str, Any]] = self.shared_state.setdefault("guardrail_events", [])
        mcp_calls: dict[str, int] = self.shared_state.setdefault("mcp_calls", {})
        cache: dict[str, str] = self.shared_state.setdefault("mcp_call_cache", {})
        blocked: dict[str, int] = self.shared_state.setdefault("blocked_calls", {})

        # 1. Tool Guardrail (allowlist + Pydantic-аргументи + precondition для export_dashboard)
        check = check_tool_call(self.agent_role_key, self.name, kwargs, executed_tools=executed)
        events.append(check.to_event(agent=self.agent_role_key, tool=self.name))
        if not check.allowed:
            blocked[self.name] = blocked.get(self.name, 0) + 1
            return json.dumps({"status": "error", "error": check.reason}, ensure_ascii=False)

        # 2. HITL для ризикового export_dashboard
        if self.name == "export_dashboard":
            if self.approval_fn is None:
                approved = False
            else:
                approved = bool(self.approval_fn({"tool": self.name, "args": kwargs}))
            if not approved:
                self.shared_state["hitl_rejected"] = True
                return json.dumps({"status": "rejected", "error": "Експорт відхилено оператором (HITL)."}, ensure_ascii=False)

        # 3. Перевірка кешу (щоб уникати повторних викликів MCP)
        cache_key = f"{self.name}:{canonical_json(kwargs)}"
        if cache_key in cache:
            return cache[cache_key]

        # 4. Реальний виклик MCP + перевірка indirect injection
        raw = _traced_mcp_call(self.mcp_caller, self.name, dict(kwargs))
        inj = check_input_injection(raw, source="tool_output")
        events.append(inj.to_event(agent=self.agent_role_key, tool=self.name, source="tool_output"))
        if not inj.allowed:
            blocked[self.name] = blocked.get(self.name, 0) + 1
            return json.dumps({"status": "error", "error": inj.reason}, ensure_ascii=False)

        mcp_calls[self.name] = mcp_calls.get(self.name, 0) + 1
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"status": "ok", "data": {"raw": raw}}

        executed.append(
            {
                "tool": self.name,
                "period": kwargs.get("period"),
                "status": parsed.get("status", "ok"),
            }
        )
        if parsed.get("status") == "ok":
            cache[cache_key] = raw
            if self.name == "load_sales_data":
                self.shared_state.setdefault("sales_data", {})[kwargs.get("region", "All")] = parsed.get("data")
            elif self.name == "calculate_kpis":
                self.shared_state["kpis"] = parsed.get("data")
            elif self.name == "detect_sales_anomalies":
                metric_key = kwargs.get("metric", "revenue")
                self.shared_state.setdefault("anomalies", {})[metric_key] = parsed.get("data")
            elif self.name == "export_dashboard":
                self.shared_state["export_result"] = parsed
        return raw


def _make_tools_for_agent(
    agent_key: str,
    shared_state: dict[str, Any],
    approval_fn: Optional[Callable[[dict[str, Any]], bool]],
    mcp_caller: Callable[[str, dict[str, Any]], str],
) -> list[BaseTool]:
    """Створює лише дозволені агенту MCP-інструменти (least privilege)."""
    specs: dict[str, tuple[str, type[BaseModel]]] = {
        "load_sales_data": ("Завантажити продажі за період і регіон (period, region).", _LoadSalesInput),
        "calculate_kpis": ("Порахувати агреговані KPI (period, metric, group_by).", _CalcKpisInput),
        "detect_sales_anomalies": ("Виявити аномалії (відхилення від медіани кварталу) для metric (revenue або conversion_rate).", _AnomaliesInput),
        "export_dashboard": ("Експортувати фінальний дашборд після HITL (report_name, format, period).", _ExportInput),
    }
    allowed = sorted(TOOL_PERMISSIONS.get(agent_key, set()))
    tools: list[BaseTool] = []
    for name in allowed:
        if name not in specs:
            continue
        desc, schema = specs[name]
        tools.append(
            GuardedMCPTool(
                name=name,
                description=desc,
                args_schema=schema,
                agent_role_key=agent_key,
                shared_state=shared_state,
                approval_fn=approval_fn,
                mcp_caller=mcp_caller,
            )
        )
    return tools


@traceable(name="crewai_sales_dashboard", run_type="chain")
def _kickoff_traced(crew: Crew, inputs: dict[str, Any]) -> Any:
    """Обгортка над crew.kickoff() із декоратором @traceable для фіксації трейсу в LangSmith."""
    return crew.kickoff(inputs=inputs)


def run_crewai_demo(
    user_query: str,
    period: str = "2026-Q1",
    approval_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
    mcp_caller: Optional[Callable[[str, dict[str, Any]], str]] = None,
) -> dict[str, Any]:
    """Запускає CrewAI MAS (Process.sequential) на тому ж кейсі, що й LangGraph.

    Якщо mcp_caller не задано, піднімається одна stdio-сесія MCPBridge на весь прогін.
    """
    configure_langsmith()
    t0 = time.monotonic()
    shared_state: dict[str, Any] = {"guardrail_events": [], "executed_tools": [], "mcp_calls": {}, "blocked_calls": {}}

    # 1. Input Guardrail
    in_check = check_input_injection(user_query, source="user")
    shared_state["guardrail_events"].append(in_check.to_event(agent="input_guardrail", source="user"))
    if not in_check.allowed:
        return {
            "framework": "CrewAI",
            "status": "blocked_input",
            "tokens_used": 0,
            "cost_usd": 0.0,
            "wall_time_ms": round((time.monotonic() - t0) * 1000, 2),
            "mcp_calls": {},
            "blocked_calls": {},
            "guardrail_events": shared_state["guardrail_events"],
            "final_answer": f"Запит заблоковано політикою безпеки: {in_check.reason}",
        }

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Не задано GOOGLE_API_KEY у .env")
    bridge: Optional[MCPBridge] = None
    if mcp_caller is None:
        bridge = MCPBridge().start()
        mcp_caller = bridge.call
    try:
        model_name = get_model_candidates()[0]
        crew_llm = LLM(model=f"gemini/{model_name}", api_key=api_key, temperature=0.0)

        # 2. Спеціалізовані агенти з ізольованими дозволами
        loader = Agent(
            role="Data Loader",
            goal="Завантажити дані продажів за регіонами West і Central",
            backstory="Інженер даних, який отримує квартальні дані через MCP без зайвих повторних запитів.",
            llm=crew_llm,
            tools=_make_tools_for_agent("data_loader", shared_state, approval_fn, mcp_caller),
            allow_delegation=False,
            verbose=False,
        )
        analyst = Agent(
            role="Sales Analyst",
            goal="Обчислити виручку та середній чек по регіонах",
            backstory="Аналітик KPI, який працює з агрегатами продажів.",
            llm=crew_llm,
            tools=_make_tools_for_agent("sales_analyst", shared_state, approval_fn, mcp_caller),
            allow_delegation=False,
            verbose=False,
        )
        detector = Agent(
            role="Anomaly Detector",
            goal="Виявити аномалії виручки та конверсії за місяцями",
            backstory="Спеціаліст із пошуку відхилень у часових рядах.",
            llm=crew_llm,
            tools=_make_tools_for_agent("anomaly_detector", shared_state, approval_fn, mcp_caller),
            allow_delegation=False,
            verbose=False,
        )
        reviewer = Agent(
            role="Report Reviewer",
            goal="Сформувати короткий висновок українською та передати дашборд на експорт",
            backstory="Рев'юер звітності: не розкриває margin чи unit_cost, експортує лише після KPI та аномалій.",
            llm=crew_llm,
            tools=_make_tools_for_agent("report_reviewer", shared_state, approval_fn, mcp_caller),
            allow_delegation=False,
            verbose=False,
        )

        t1 = Task(
            description=f"Завантаж дані за {period} для регіонів West і Central через load_sales_data.",
            expected_output="Коротке зведення виручки та кількості замовлень по West і Central.",
            agent=loader,
        )
        t2 = Task(
            description=f"Порахуй KPI за {period} (metric='revenue', group_by='region') через calculate_kpis.",
            expected_output="Загальна виручка, кількість замовлень і середній чек.",
            agent=analyst,
            context=[t1],
        )
        t3 = Task(
            description=f"Виклич detect_sales_anomalies для {period} окремо для metric='revenue' та metric='conversion_rate'.",
            expected_output="Перелік аномальних місяців і відхилень від медіани кварталу.",
            agent=detector,
            context=[t2],
        )
        t4 = Task(
            description=(
                f"На основі контексту напиши короткий аналітичний висновок українською (без margin і unit_cost; числа наведи без символу валюти, у даних її немає) "
                f"та виклич export_dashboard(report_name='{report_name_for(period)}', format='pdf', period='{period}')."
            ),
            expected_output="Фінальний звіт українською та статус експорту.",
            agent=reviewer,
            context=[t1, t2, t3],
        )

        crew = Crew(
            agents=[loader, analyst, detector, reviewer],
            tasks=[t1, t2, t3, t4],
            process=Process.sequential,
            verbose=False,
        )

        result = _kickoff_traced(crew, {"query": user_query, "period": period})

    finally:
        if bridge is not None:
            bridge.close()

    # 3. Метрики токенів, вартості та Output Guardrail
    usage = getattr(result, "token_usage", None)
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))
    cost = estimate_cost_usd(model_name, p_tok, c_tok)

    raw_answer = message_text(getattr(result, "raw", "") or "")
    out_check = sanitize_and_validate_output(raw_answer, shared_context=shared_state)
    shared_state["guardrail_events"].append(out_check.to_event(agent="output_guardrail"))

    status = "hitl_rejected" if shared_state.get("hitl_rejected") else ("success" if out_check.allowed else "blocked_output")
    final_answer = out_check.sanitized_text if out_check.allowed else f"Вивід заблоковано Output Guardrail: {out_check.reason}"

    return {
        "framework": "CrewAI",
        "status": status,
        "tokens_used": total_tok,
        "llm_calls": int(getattr(usage, "successful_requests", 0) or 0),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cost_usd": cost,
        "wall_time_ms": round((time.monotonic() - t0) * 1000, 2),
        "mcp_calls": shared_state.get("mcp_calls", {}),
        "blocked_calls": shared_state.get("blocked_calls", {}),
        "guardrail_events": shared_state["guardrail_events"],
        "export_result": shared_state.get("export_result"),
        "final_answer": final_answer,
    }