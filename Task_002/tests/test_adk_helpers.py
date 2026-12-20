"""Офлайн-тести ADK-обгортки: розбір відповідей MCP, callbacks guardrails і підстановка періоду (без LLM)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("google.adk")

from adk_mas import _parse_tool_payload, build_adk_pipeline  # noqa: E402


def _cb(agent, name):
    cb = getattr(agent, name)
    return cb[0] if isinstance(cb, list) else cb


def test_parse_tool_payload_handles_mcp_content_structured_and_plain_formats():
    ok = '{"status": "ok", "data": {"totals": {"revenue": 555000.0}}}'
    assert _parse_tool_payload({"content": [{"type": "text", "text": ok}]})["data"]["totals"]["revenue"] == 555000.0
    assert _parse_tool_payload({"structuredContent": {"result": ok}})["status"] == "ok"
    assert _parse_tool_payload(ok)["status"] == "ok"
    assert _parse_tool_payload({"status": "error", "error": "x"})["status"] == "error"
    assert _parse_tool_payload({"isError": True, "content": []})["status"] == "error"


def test_pipeline_uses_requested_period_and_keeps_state_placeholders():
    pipeline, _ = build_adk_pipeline(model_name="gemini-2.5-flash", use_mcp=False, period="2026-Q2")
    loader, analyst, detector, reviewer = pipeline.sub_agents
    assert "2026-Q2" in loader.instruction and "2026-Q2" in detector.instruction
    assert "{sales_summary}" in analyst.instruction and "period='2026-Q2'" in analyst.instruction
    assert "sales_dashboard_2026_q2" in reviewer.instruction and "{kpis_summary}" in reviewer.instruction


def test_blocked_calls_are_counted_separately_from_real_mcp_calls():
    pipeline, metrics = build_adk_pipeline(model_name="gemini-2.5-flash", use_mcp=False)
    reviewer = pipeline.sub_agents[3]
    export = SimpleNamespace(name="export_dashboard")
    ctx = SimpleNamespace(agent_name="report_reviewer")
    args = {"report_name": "sales_dashboard_2026_q1", "format": "pdf", "period": "2026-Q1"}

    blocked = _cb(reviewer, "before_tool_callback")(export, args, ctx)
    assert blocked["blocked_by"] == "tool_guardrail" and metrics["blocked_calls"] == {"export_dashboard": 1}
    # Відповідь, згенерована guardrail, не вважається викликом MCP
    assert _cb(reviewer, "after_tool_callback")(export, args, ctx, blocked) is None
    assert metrics["mcp_calls"] == {} and metrics["executed_tools"] == []

    kpis = SimpleNamespace(name="calculate_kpis")
    real = {"content": [{"type": "text", "text": '{"status": "ok", "data": {"totals": {"revenue": 555000.0}}}'}]}
    assert _cb(reviewer, "after_tool_callback")(kpis, {"period": "2026-Q1"}, ctx, real) is None
    assert metrics["mcp_calls"] == {"calculate_kpis": 1} and metrics["kpis"]["totals"]["revenue"] == 555000.0


def test_after_agent_callback_logs_missing_expected_tool():
    pipeline, metrics = build_adk_pipeline(model_name="gemini-2.5-flash", use_mcp=False)
    analyst = pipeline.sub_agents[1]
    ctx = SimpleNamespace(agent_name="sales_analyst")

    assert _cb(analyst, "after_agent_callback")(ctx) is None
    assert any(
        ev.get("agent") == "sales_analyst" and "missing_expected_tool" in (ev.get("matched_patterns") or [])
        for ev in metrics["guardrail_events"]
    )

    metrics["guardrail_events"].clear()
    kpis = SimpleNamespace(name="calculate_kpis")
    real = {"content": [{"type": "text", "text": '{"status": "ok", "data": {"totals": {"revenue": 555000.0}}}'}]}
    _cb(analyst, "after_tool_callback")(kpis, {"period": "2026-Q1"}, ctx, real)
    assert _cb(analyst, "after_agent_callback")(ctx) is None
    assert not any("missing_expected_tool" in (ev.get("matched_patterns") or []) for ev in metrics["guardrail_events"])