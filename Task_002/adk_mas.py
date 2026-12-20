"""MAS на Google ADK: SequentialAgent, McpToolset, Runner і callbacks."""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models import LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset, StdioConnectionParams
from google.genai import types
from mcp import StdioServerParameters

from config import estimate_cost_usd, get_model_candidates
from domain import report_name_for
from guardrails import (
    TOOL_PERMISSIONS,
    check_input_injection,
    check_tool_call,
    redact_sensitive_output,
    sanitize_and_validate_output,
    validate_domain_output,
)

logger = logging.getLogger(__name__)
MCP_SERVER_PATH = Path(__file__).resolve().parent / "mcp_server.py"


def _parse_tool_payload(tool_response: Any) -> dict[str, Any]:
    """Приводить відповідь MCP-інструмента в ADK до {status, data|error}.

    ADK може віддати dict у форматі MCP ({"content": [{"text": "<json>"}], "structuredContent": {...}}),
    рядок JSON або вже розібраний dict із ключем status.
    """
    if isinstance(tool_response, dict) and "status" in tool_response:
        return tool_response
    candidates: list[str] = []
    if isinstance(tool_response, str):
        candidates.append(tool_response)
    elif isinstance(tool_response, dict):
        structured = tool_response.get("structuredContent")
        if isinstance(structured, dict) and isinstance(structured.get("result"), str):
            candidates.append(structured["result"])
        for item in tool_response.get("content") or []:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                candidates.append(item["text"])
    for text in candidates:
        try:
            parsed = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict) and "status" in parsed:
            return parsed
    return {"status": "ok", "data": {}} if not (isinstance(tool_response, dict) and tool_response.get("isError")) else {"status": "error", "error": "MCP isError"}


def build_adk_pipeline(
    model_name: Optional[str] = None,
    approval_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
    use_mcp: bool = True,
    period: str = "2026-Q1",
) -> tuple[SequentialAgent, dict[str, Any]]:
    """Збирає SequentialAgent із 4 LlmAgent-спеціалістів та спільним state-трекінгом."""
    chosen_model = model_name or get_model_candidates()[0]
    metrics: dict[str, Any] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tokens_used": 0,
        "llm_calls": 0,
        "mcp_calls": {},
        "blocked_calls": {},
        "toolsets": [],
        "executed_tools": [],
        "guardrail_events": [],
        "blocked_input": False,
        "hitl_rejected": False,
    }

    def before_model_cb(callback_context: Any, llm_request: LlmRequest) -> Optional[LlmResponse]:
        """Input Guardrail перед зверненням до моделі."""
        texts: list[str] = []
        for content in getattr(llm_request, "contents", []) or []:
            for part in getattr(content, "parts", []) or []:
                if getattr(part, "text", None):
                    texts.append(part.text)
        last_text = texts[-1] if texts else ""
        check = check_input_injection(last_text, source="user")
        metrics["guardrail_events"].append(check.to_event(agent=callback_context.agent_name, stage_hook="before_model"))
        if not check.allowed:
            metrics["blocked_input"] = True
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=f"Запит заблоковано політикою безпеки: {check.reason}")],
                )
            )
        return None

    def before_tool_cb(tool: Any, args: dict[str, Any], tool_context: Any) -> Optional[dict[str, Any]]:
        """Tool Guardrail: allowlist per agent, Pydantic-аргументи, precondition та HITL."""
        agent_name = getattr(tool_context, "agent_name", "unknown")
        tool_name = getattr(tool, "name", str(tool))
        check = check_tool_call(agent_name, tool_name, args or {}, executed_tools=metrics["executed_tools"])
        metrics["guardrail_events"].append(check.to_event(agent=agent_name, tool=tool_name, stage_hook="before_tool"))
        if not check.allowed:
            metrics["blocked_calls"][tool_name] = metrics["blocked_calls"].get(tool_name, 0) + 1
            return {"status": "error", "error": check.reason, "blocked_by": "tool_guardrail"}

        if tool_name == "export_dashboard":
            approved = bool(approval_fn({"tool": tool_name, "args": args})) if approval_fn else False
            if not approved:
                metrics["hitl_rejected"] = True
                metrics["blocked_calls"][tool_name] = metrics["blocked_calls"].get(tool_name, 0) + 1
                return {"status": "rejected", "error": "Експорт відхилено оператором (HITL).", "blocked_by": "hitl"}
        return None

    def after_tool_cb(tool: Any, args: dict[str, Any], tool_context: Any, tool_response: Any) -> Optional[dict[str, Any]]:
        """Indirect-injection перевірка відповіді MCP та статистика реальних викликів."""
        agent_name = getattr(tool_context, "agent_name", "unknown")
        tool_name = getattr(tool, "name", str(tool))
        # Відповіді, які згенерували самі guardrails у before_tool, не є викликами MCP: не рахуємо їх
        if isinstance(tool_response, dict) and tool_response.get("blocked_by"):
            return None

        raw = json.dumps(tool_response, ensure_ascii=False) if not isinstance(tool_response, str) else tool_response
        inj = check_input_injection(raw, source="tool_output")
        metrics["guardrail_events"].append(inj.to_event(agent=agent_name, tool=tool_name, source="tool_output"))
        if not inj.allowed:
            metrics["blocked_calls"][tool_name] = metrics["blocked_calls"].get(tool_name, 0) + 1
            return {"status": "error", "error": inj.reason, "blocked_by": "indirect_injection"}

        parsed = _parse_tool_payload(tool_response)
        metrics["mcp_calls"][tool_name] = metrics["mcp_calls"].get(tool_name, 0) + 1
        metrics["executed_tools"].append(
            {"tool": tool_name, "agent": agent_name, "period": (args or {}).get("period"), "status": parsed.get("status", "ok")}
        )
        if parsed.get("status") == "ok":
            if tool_name == "load_sales_data":
                metrics.setdefault("sales_data", {})[(args or {}).get("region", "All")] = parsed.get("data")
            elif tool_name == "calculate_kpis":
                metrics["kpis"] = parsed.get("data")
            elif tool_name == "detect_sales_anomalies":
                metrics.setdefault("anomalies", {})[(args or {}).get("metric", "revenue")] = parsed.get("data")
        return None

    def after_model_cb(callback_context: Any, llm_response: LlmResponse) -> Optional[LlmResponse]:
        """Рахує токени й запускає Output Guardrail."""
        metrics["llm_calls"] += 1
        usage = getattr(llm_response, "usage_metadata", None)
        if usage is not None:
            p = int(getattr(usage, "prompt_token_count", 0) or 0)
            c = int(getattr(usage, "candidates_token_count", 0) or 0)
            t = int(getattr(usage, "total_token_count", 0) or (p + c))
            metrics["prompt_tokens"] += p
            metrics["completion_tokens"] += c
            metrics["tokens_used"] += t

        # Редагуємо текст відповіді моделі
        content = getattr(llm_response, "content", None)
        if content and getattr(content, "parts", None):
            new_parts = []
            changed = False
            for part in content.parts:
                txt = getattr(part, "text", None)
                if txt:
                    dom = validate_domain_output(txt)
                    if not dom.allowed:
                        new_parts.append(types.Part.from_text(text=f"Вивід заблоковано Output Guardrail: {dom.reason}"))
                        changed = True
                        continue
                    redacted, found = redact_sensitive_output(txt)
                    if found:
                        metrics["guardrail_events"].append(
                            {
                                "stage": "output",
                                "allowed": True,
                                "reason": f"відредаговано: {found}",
                                "matched_patterns": found,
                                "agent": callback_context.agent_name,
                            }
                        )
                        new_parts.append(types.Part.from_text(text=redacted))
                        changed = True
                        continue
                new_parts.append(part)
            if changed:
                return LlmResponse(content=types.Content(role="model", parts=new_parts))
        return None

    expected_tools = {
        "data_loader": "load_sales_data",
        "sales_analyst": "calculate_kpis",
        "anomaly_detector": "detect_sales_anomalies",
        "report_reviewer": "export_dashboard",
    }

    def after_agent_cb(callback_context: Any) -> Optional[types.Content]:
        """Фіксує подію, якщо агент завершив крок без виклику свого очікуваного інструмента."""
        agent_name = getattr(callback_context, "agent_name", "unknown")
        expected = expected_tools.get(agent_name)
        if not expected or metrics.get("blocked_input") or (agent_name == "report_reviewer" and metrics.get("hitl_rejected")):
            return None
        called_by_agent = any(
            rec.get("tool") == expected and rec.get("agent") == agent_name and rec.get("status") == "ok"
            for rec in metrics["executed_tools"]
        )
        if not called_by_agent:
            metrics["guardrail_events"].append(
                {
                    "stage": "agent",
                    "stage_hook": "after_agent",
                    "allowed": False,
                    "agent": agent_name,
                    "tool": expected,
                    "matched_patterns": ["missing_expected_tool"],
                    "reason": f"Агент '{agent_name}' не викликав очікуваний інструмент '{expected}'.",
                }
            )
        return None

    def _mcp_toolset(agent_key: str) -> list[Any]:
        if not use_mcp:
            return []
        toolset = McpToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)]),
                timeout=30.0,
            ),
            tool_filter=sorted(TOOL_PERMISSIONS[agent_key]),
        )
        metrics["toolsets"].append(toolset)  # закриваємо після прогону, щоб не лишати процеси MCP
        return [toolset]

    loader = LlmAgent(
        name="data_loader",
        model=chosen_model,
        instruction=f"Завантаж квартальні продажі за {period} для West і Central через load_sales_data.",
        tools=_mcp_toolset("data_loader"),
        output_key="sales_summary",
        before_model_callback=before_model_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        after_agent_callback=after_agent_cb,
    )
    analyst = LlmAgent(
        name="sales_analyst",
        model=chosen_model,
        instruction=(
            f"Дані вже завантажено: {{sales_summary}}. Не рахуй KPI вручну — обов'язково виклич інструмент "
            f"calculate_kpis(period='{period}', metric='revenue', group_by='region') і сформуй підсумок лише за його результатом."
        ),
        tools=_mcp_toolset("sales_analyst"),
        output_key="kpis_summary",
        before_model_callback=before_model_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        after_agent_callback=after_agent_cb,
    )
    detector = LlmAgent(
        name="anomaly_detector",
        model=chosen_model,
        instruction=f"Виклич detect_sales_anomalies(period='{period}', metric='revenue') та detect_sales_anomalies(period='{period}', metric='conversion_rate').",
        tools=_mcp_toolset("anomaly_detector"),
        output_key="anomalies_summary",
        before_model_callback=before_model_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        after_agent_callback=after_agent_cb,
    )
    reviewer = LlmAgent(
        name="report_reviewer",
        model=chosen_model,
        instruction=(
            "На основі {kpis_summary} і {anomalies_summary} сформуй короткий висновок українською "
            "(без margin і unit_cost; вкажи загальну виручку та середній чек; числа наведи без символу валюти, у даних її немає) та виклич "
            f"export_dashboard(report_name='{report_name_for(period)}', format='pdf', period='{period}')."
        ),
        tools=_mcp_toolset("report_reviewer"),
        before_model_callback=before_model_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        after_agent_callback=after_agent_cb,
    )

    pipeline = SequentialAgent(
        name="sales_dashboard_pipeline",
        sub_agents=[loader, analyst, detector, reviewer],
    )
    return pipeline, metrics


async def run_adk_demo(
    user_query: str,
    approval_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
    period: str = "2026-Q1",
) -> dict[str, Any]:
    """Запускає Google ADK SequentialAgent через Runner та InMemorySessionService."""
    model_name = get_model_candidates()[0]
    t0 = time.monotonic()

    in_check = check_input_injection(user_query, source="user")
    if not in_check.allowed:
        return {
            "framework": "Google ADK",
            "status": "blocked_input",
            "tokens_used": 0,
            "cost_usd": 0.0,
            "wall_time_ms": round((time.monotonic() - t0) * 1000, 2),
            "mcp_calls": {},
            "blocked_calls": {},
            "guardrail_events": [in_check.to_event(agent="input_guardrail", source="user")],
            "final_answer": f"Запит заблоковано політикою безпеки: {in_check.reason}",
        }

    pipeline, metrics = build_adk_pipeline(model_name=model_name, approval_fn=approval_fn, use_mcp=True, period=period)
    session_service = InMemorySessionService()
    session_id = f"adk-{uuid.uuid4()}"
    await session_service.create_session(app_name="sales_dashboard", user_id="analyst", session_id=session_id)
    runner = Runner(agent=pipeline, app_name="sales_dashboard", session_service=session_service)

    final_text = ""
    msg = types.Content(role="user", parts=[types.Part.from_text(text=user_query)])
    try:
        async for event in runner.run_async(user_id="analyst", session_id=session_id, new_message=msg):
            if getattr(event, "is_final_response", lambda: False)():
                content = getattr(event, "content", None)
                if content and getattr(content, "parts", None):
                    final_text = "".join(getattr(p, "text", "") or "" for p in content.parts).strip()
    finally:
        for toolset in metrics["toolsets"]:
            try:
                await toolset.close()
            except Exception as exc:  # закриття не повинно маскувати результат прогону
                logger.debug("Не вдалося закрити McpToolset: %s", exc)

    # Фінальний Output Guardrail з підтвердженими даними: звірка чисел звіту та редакція чутливих даних
    out_check = sanitize_and_validate_output(
        final_text,
        shared_context={
            "kpis": metrics.get("kpis"),
            "sales_data": metrics.get("sales_data"),
            "anomalies": metrics.get("anomalies"),
        },
    )
    metrics["guardrail_events"].append(out_check.to_event(agent="output_guardrail"))
    final_text = out_check.sanitized_text if out_check.allowed else f"Вивід заблоковано Output Guardrail: {out_check.reason}"

    cost = estimate_cost_usd(model_name, metrics["prompt_tokens"], metrics["completion_tokens"])
    if metrics["blocked_input"]:
        status = "blocked_input"
    elif metrics["hitl_rejected"]:
        status = "hitl_rejected"
    else:
        status = "success" if out_check.allowed else "blocked_output"

    return {
        "framework": "Google ADK",
        "status": status,
        "llm_calls": metrics["llm_calls"],
        "tokens_used": metrics["tokens_used"],
        "prompt_tokens": metrics["prompt_tokens"],
        "completion_tokens": metrics["completion_tokens"],
        "cost_usd": cost,
        "wall_time_ms": round((time.monotonic() - t0) * 1000, 2),
        "mcp_calls": metrics["mcp_calls"],
        "blocked_calls": metrics["blocked_calls"],
        "guardrail_events": metrics["guardrail_events"],
        "final_answer": final_text,
    }