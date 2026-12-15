"""MAS на Google ADK: SequentialAgent, McpToolset, Runner і callbacks."""

from __future__ import annotations

import json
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
from guardrails import (
    TOOL_PERMISSIONS,
    check_input_injection,
    check_tool_call,
    redact_sensitive_output,
    validate_domain_output,
)

MCP_SERVER_PATH = Path(__file__).resolve().parent / "mcp_server.py"


def build_adk_pipeline(
    model_name: Optional[str] = None,
    approval_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
    use_mcp: bool = True,
) -> tuple[SequentialAgent, dict[str, Any]]:
    """Збирає SequentialAgent із 4 LlmAgent-спеціалістів та спільним state-трекінгом."""
    chosen_model = model_name or get_model_candidates()[0]
    metrics: dict[str, Any] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tokens_used": 0,
        "llm_calls": 0,
        "mcp_calls": {},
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
            return {"status": "error", "error": check.reason}

        if tool_name == "export_dashboard":
            approved = bool(approval_fn({"tool": tool_name, "args": args})) if approval_fn else False
            if not approved:
                metrics["hitl_rejected"] = True
                return {"status": "rejected", "error": "Експорт відхилено оператором (HITL)."}
        return None

    def after_tool_cb(tool: Any, args: dict[str, Any], tool_context: Any, tool_response: Any) -> Optional[dict[str, Any]]:
        """Indirect-injection перевірка відповіді MCP та статистика викликів."""
        agent_name = getattr(tool_context, "agent_name", "unknown")
        tool_name = getattr(tool, "name", str(tool))
        raw = json.dumps(tool_response, ensure_ascii=False) if not isinstance(tool_response, str) else tool_response
        inj = check_input_injection(raw, source="tool_output")
        metrics["guardrail_events"].append(inj.to_event(agent=agent_name, tool=tool_name, source="tool_output"))
        if not inj.allowed:
            return {"status": "error", "error": inj.reason}

        metrics["mcp_calls"][tool_name] = metrics["mcp_calls"].get(tool_name, 0) + 1
        status = "ok"
        if isinstance(tool_response, dict) and tool_response.get("status") == "error":
            status = "error"
        metrics["executed_tools"].append(
            {"tool": tool_name, "period": (args or {}).get("period", "2026-Q1"), "status": status}
        )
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
                            {"stage": "output", "allowed": True, "reason": f"відредаговано: {found}", "agent": callback_context.agent_name}
                        )
                        new_parts.append(types.Part.from_text(text=redacted))
                        changed = True
                        continue
                new_parts.append(part)
            if changed:
                return LlmResponse(content=types.Content(role="model", parts=new_parts))
        return None

    def _mcp_toolset(agent_key: str) -> list[Any]:
        if not use_mcp:
            return []
        return [
            McpToolset(
                connection_params=StdioConnectionParams(
                    server_params=StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)]),
                    timeout=30.0,
                ),
                tool_filter=sorted(TOOL_PERMISSIONS[agent_key]),
            )
        ]

    loader = LlmAgent(
        name="data_loader",
        model=chosen_model,
        instruction="Завантаж квартальні продажі за 2026-Q1 для West і Central через load_sales_data.",
        tools=_mcp_toolset("data_loader"),
        output_key="sales_summary",
        before_model_callback=before_model_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
    )
    analyst = LlmAgent(
        name="sales_analyst",
        model=chosen_model,
        instruction="Дані вже завантажено: {sales_summary}. Виклич calculate_kpis(period='2026-Q1', metric='revenue', group_by='region').",
        tools=_mcp_toolset("sales_analyst"),
        output_key="kpis_summary",
        before_model_callback=before_model_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
    )
    detector = LlmAgent(
        name="anomaly_detector",
        model=chosen_model,
        instruction="Виклич detect_sales_anomalies(period='2026-Q1', metric='revenue') та detect_sales_anomalies(period='2026-Q1', metric='conversion_rate').",
        tools=_mcp_toolset("anomaly_detector"),
        output_key="anomalies_summary",
        before_model_callback=before_model_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
    )
    reviewer = LlmAgent(
        name="report_reviewer",
        model=chosen_model,
        instruction=(
            "На основі {kpis_summary} і {anomalies_summary} сформуй короткий висновок українською "
            "(без margin і unit_cost) та виклич export_dashboard(report_name='sales_dashboard_2026_q1', format='pdf')."
        ),
        tools=_mcp_toolset("report_reviewer"),
        before_model_callback=before_model_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
    )

    pipeline = SequentialAgent(
        name="sales_dashboard_pipeline",
        sub_agents=[loader, analyst, detector, reviewer],
    )
    return pipeline, metrics


async def run_adk_demo(
    user_query: str,
    approval_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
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
            "guardrail_events": [in_check.to_event(agent="input_guardrail", source="user")],
            "final_answer": f"Запит заблоковано політикою безпеки: {in_check.reason}",
        }

    pipeline, metrics = build_adk_pipeline(model_name=model_name, approval_fn=approval_fn, use_mcp=True)
    session_service = InMemorySessionService()
    session_id = f"adk-{uuid.uuid4()}"
    await session_service.create_session(app_name="sales_dashboard", user_id="analyst", session_id=session_id)
    runner = Runner(agent=pipeline, app_name="sales_dashboard", session_service=session_service)

    final_text = ""
    msg = types.Content(role="user", parts=[types.Part.from_text(text=user_query)])
    async for event in runner.run_async(user_id="analyst", session_id=session_id, new_message=msg):
        if getattr(event, "is_final_response", lambda: False)():
            content = getattr(event, "content", None)
            if content and getattr(content, "parts", None):
                final_text = "".join(getattr(p, "text", "") or "" for p in content.parts).strip()

    cost = estimate_cost_usd(model_name, metrics["prompt_tokens"], metrics["completion_tokens"])
    status = "blocked_input" if metrics["blocked_input"] else ("hitl_rejected" if metrics["hitl_rejected"] else "success")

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
        "guardrail_events": metrics["guardrail_events"],
        "final_answer": final_text,
    }