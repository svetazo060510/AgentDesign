"""Офлайн-тести кастомного FastMCP-сервера та датасету."""

import asyncio
import json
import sys
from pathlib import Path

import mcp_server as srv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_load_sales_data_valid_and_missing():
    west = json.loads(srv.load_sales_data("2026-Q1", "West"))
    assert west["status"] == "ok"
    assert west["data"]["summary"]["revenue"] == 245000.0
    assert west["data"]["summary"]["orders"] == 980
    assert west["data"]["summary"]["avg_check"] == 250.0

    missing = json.loads(srv.load_sales_data("2027-Q4", "West"))
    assert missing["status"] == "error"


def test_dataset_invariants_sum_and_ratios():
    for region, expected_rev, expected_ord in (("West", 245000.0, 980), ("Central", 310000.0, 1105)):
        res = json.loads(srv.load_sales_data("2026-Q1", region))["data"]
        rows = res["monthly_records"]
        summary = res["summary"]

        assert sum(r["revenue"] for r in rows) == expected_rev == summary["revenue"]
        assert sum(r["orders"] for r in rows) == expected_ord == summary["orders"]
        assert summary["avg_check"] == round(summary["revenue"] / summary["orders"], 2)
        assert summary["conversion_rate"] == round(summary["orders"] / summary["visits"], 4)


def test_calculate_kpis_group_by_region_month_category():
    by_region = json.loads(srv.calculate_kpis("2026-Q1", "revenue", "region"))
    assert by_region["status"] == "ok"
    assert by_region["data"]["totals"]["revenue"] == 555000.0
    assert by_region["data"]["metric_by_group"] == {"Central": 310000.0, "West": 245000.0}

    by_category = json.loads(srv.calculate_kpis("2026-Q1", "revenue", "category"))
    assert by_category["status"] == "ok"
    assert set(by_category["data"]["breakdown"].keys()) == {"Accessories", "Electronics", "Home"}


def test_detect_sales_anomalies_computed_from_series():
    rev_res = json.loads(srv.detect_sales_anomalies("2026-Q1", "revenue"))
    assert rev_res["status"] == "ok"
    assert [a["month"] for a in rev_res["data"]["anomalies"]] == ["2026-02"]
    assert rev_res["data"]["anomalies"][0]["direction"] == "spike"

    conv_res = json.loads(srv.detect_sales_anomalies("2026-Q1", "conversion_rate"))
    assert conv_res["status"] == "ok"
    assert [a["month"] for a in conv_res["data"]["anomalies"]] == ["2026-03"]
    assert conv_res["data"]["anomalies"][0]["direction"] == "drop"


def test_export_dashboard_valid_and_rejected():
    ok = json.loads(srv.export_dashboard("sales_q1_2026", "pdf"))
    assert ok["status"] == "ok"
    assert ok["data"]["status"] == "exported"

    bad = json.loads(srv.export_dashboard("../secret", "pdf"))
    assert bad["status"] == "error"


def test_sensitive_fields_are_not_returned_to_clients():
    payload = json.loads(srv.load_sales_data("2026-Q1", "All"))
    text = json.dumps(payload)
    assert "margin" not in text and "unit_cost" not in text
    assert payload["data"]["monthly_records"][0].keys() >= {"month", "region", "revenue", "orders", "visits"}


def test_anomalies_use_median_deviation_and_expose_method():
    rev = json.loads(srv.detect_sales_anomalies("2026-Q1", "revenue"))["data"]
    conv = json.loads(srv.detect_sales_anomalies("2026-Q1", "conversion_rate"))["data"]
    assert rev["method"] == "median_deviation" and rev["threshold_pct"] == 50.0
    assert [a["month"] for a in rev["anomalies"]] == ["2026-02"] and rev["anomalies"][0]["direction"] == "spike"
    assert [a["month"] for a in conv["anomalies"]] == ["2026-03"] and conv["anomalies"][0]["direction"] == "drop"
    assert json.loads(srv.detect_sales_anomalies("2026-Q1", "avg_check"))["data"]["anomalies"] == []


def test_export_dashboard_validates_period():
    assert json.loads(srv.export_dashboard("sales_dashboard_2026_q1", "pdf", "2026-Q1"))["data"]["period"] == "2026-Q1"
    assert json.loads(srv.export_dashboard("sales_dashboard_2026_q1", "pdf", "bad"))["status"] == "error"
    assert json.loads(srv.export_dashboard("sales_dashboard_2030_q1", "pdf", "2030-Q1"))["status"] == "error"


def test_mcp_server_works_over_stdio_with_enum_schemas():
    """Інтеграційний тест: реальний stdio-сервер, схеми з enum і валідний виклик через ClientSession."""
    
    async def scenario():
        params = StdioServerParameters(command=sys.executable, args=[str(Path(srv.__file__))])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = {t.name: t for t in (await session.list_tools()).tools}
                result = await session.call_tool("calculate_kpis", {"period": "2026-Q1", "metric": "revenue", "group_by": "region"})
                return tools, json.loads(result.content[0].text)

    tools, payload = asyncio.run(asyncio.wait_for(scenario(), timeout=60))
    assert set(tools) == {"load_sales_data", "calculate_kpis", "detect_sales_anomalies", "export_dashboard"}
    region_schema = json.dumps(tools["load_sales_data"].inputSchema)
    assert "West" in region_schema and "Central" in region_schema
    assert payload["status"] == "ok" and payload["data"]["totals"]["revenue"] == 555000.0