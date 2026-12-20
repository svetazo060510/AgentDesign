"""Тести GuardedMCPTool для CrewAI: allowlist, кеш, лічильники, HITL і спільна MCP-сесія (без LLM)."""

import json

import pytest

pytest.importorskip("crewai")

from crewai_mas import _make_tools_for_agent  # noqa: E402
from mcp_bridge import MCPBridge  # noqa: E402


def _tool(tools, name):
    return next(t for t in tools if t.name == name)


def test_guarded_tools_cache_count_and_block_through_real_mcp():
    state: dict = {}
    with MCPBridge() as bridge:
        loader = _make_tools_for_agent("data_loader", state, None, bridge.call)
        assert [t.name for t in loader] == ["load_sales_data"]  # least privilege
        load = _tool(loader, "load_sales_data")
        first = json.loads(load._run(period="2026-Q1", region="West"))
        again = json.loads(load._run(period="2026-Q1", region="West"))
        assert first == again and state["mcp_calls"] == {"load_sales_data": 1}  # другий виклик із кешу
        assert "West" in state["sales_data"]

        reviewer = _make_tools_for_agent("report_reviewer", state, lambda _: True, bridge.call)
        export = _tool(reviewer, "export_dashboard")
        blocked = json.loads(export._run(report_name="sales_dashboard_2026_q1", format="pdf", period="2026-Q1"))
        assert blocked["status"] == "error" and state["blocked_calls"]["export_dashboard"] == 1  # немає KPI/аномалій
        assert "export_dashboard" not in state["mcp_calls"]


def test_export_requires_preconditions_and_approval_then_passes_period_to_server():
    state: dict = {}
    with MCPBridge() as bridge:
        analyst = _tool(_make_tools_for_agent("sales_analyst", state, None, bridge.call), "calculate_kpis")
        detector = _tool(_make_tools_for_agent("anomaly_detector", state, None, bridge.call), "detect_sales_anomalies")
        analyst._run(period="2026-Q1", metric="revenue", group_by="region")
        detector._run(period="2026-Q1", metric="revenue")

        rejected = _tool(_make_tools_for_agent("report_reviewer", state, lambda _: False, bridge.call), "export_dashboard")
        assert json.loads(rejected._run(report_name="sales_dashboard_2026_q1", format="pdf", period="2026-Q1"))["status"] == "rejected"
        assert state["hitl_rejected"] is True and "export_dashboard" not in state["mcp_calls"]

        approved = _tool(_make_tools_for_agent("report_reviewer", state, lambda _: True, bridge.call), "export_dashboard")
        result = json.loads(approved._run(report_name="sales_dashboard_2026_q1", format="pdf", period="2026-Q1"))
        assert result["status"] == "ok" and result["data"]["period"] == "2026-Q1"
