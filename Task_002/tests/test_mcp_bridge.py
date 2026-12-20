"""Тест синхронного MCP-мосту: одна stdio-сесія обслуговує кілька викликів із різних потоків."""

import json
from concurrent.futures import ThreadPoolExecutor

from mcp_bridge import MCPBridge


def test_bridge_reuses_single_session_for_many_calls_from_threads():
    with MCPBridge() as bridge:
        first = json.loads(bridge.call("calculate_kpis", {"period": "2026-Q1", "metric": "revenue", "group_by": "region"}))
        assert first["status"] == "ok" and first["data"]["totals"]["revenue"] == 555000.0

        def call(region: str) -> dict:
            return json.loads(bridge.call("load_sales_data", {"period": "2026-Q1", "region": region}))

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(call, ["West", "Central", "West", "Central"]))
        assert all(r["status"] == "ok" for r in results)


def test_bridge_returns_server_side_validation_errors_as_json():
    with MCPBridge() as bridge:
        payload = json.loads(bridge.call("export_dashboard", {"report_name": "../etc/passwd", "format": "pdf", "period": "2026-Q1"}))
        assert payload["status"] == "error"
