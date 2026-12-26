"""Автотести MCP-сервера (перевірка по реальному stdio-транспорту, офлайн)."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from collections.abc import AsyncGenerator
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import mcp_server
import tools_legacy as tl

SERVER_SCRIPT = Path(__file__).resolve().parent.parent / "mcp_server.py"


@asynccontextmanager
async def _mcp_session(db_path: Path) -> AsyncGenerator[ClientSession, None]:
    """Піднімає mcp_server.py як ізольований stdio-підпроцес із власною тимчасовою БД."""
    env = dict(os.environ)
    env["APPLICATIONS_DB_PATH"] = str(db_path)
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env=env,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


def _parse_tool_result(result: Any) -> dict[str, Any]:
    """Дістає JSON-об'єкт із відповіді MCP call_tool."""
    assert not result.isError, f"MCP повернув помилку протоколу: {result}"
    assert result.content, "Порожній content у відповіді MCP-інструмента"
    text = getattr(result.content[0], "text", "")
    return json.loads(text)


async def test_mcp_discovery_tools_resources_prompts(tmp_path: Path) -> None:
    """Перевіряє повний контракт discovery: 5 tools, 2 resources, 1 prompt."""
    async with _mcp_session(tmp_path / "apps.db") as session:
        tools = {t.name for t in (await session.list_tools()).tools}
        resources = {str(r.uri) for r in (await session.list_resources()).resources}
        prompts = {p.name for p in (await session.list_prompts()).prompts}

    assert tools == {
        "search_universities",
        "get_admission_requirements",
        "check_eligibility",
        "estimate_total_cost",
        "submit_application",
    }
    assert resources == {
        "mcp://admissions/catalog",
        "mcp://admissions/scholarships",
    }
    assert prompts == {"admission_consultation_reply"}


async def test_mcp_read_resources_and_get_prompt(tmp_path: Path) -> None:
    """Перевіряє читання обох MCP-ресурсів і рендеринг MCP-промпту по stdio."""
    async with _mcp_session(tmp_path / "apps.db") as session:
        catalog_res = await session.read_resource("mcp://admissions/catalog")
        catalog_data = json.loads(catalog_res.contents[0].text)
        assert catalog_data["count"] == len(tl.UNIVERSITIES_DB)
        assert any(u["id"] == "tum" for u in catalog_data["universities"])

        scholarships_res = await session.read_resource("mcp://admissions/scholarships")
        scholarships_data = json.loads(scholarships_res.contents[0].text)
        assert scholarships_data["count"] == len(tl.UNIVERSITIES_DB)
        assert any(
            "DAAD" in item["scholarships"]
            for item in scholarships_data["scholarships_by_university"]
        )

        prompt_res = await session.get_prompt(
            "admission_consultation_reply",
            arguments={"applicant_goal": "Магістратура з AI", "target_country": "Germany"},
        )
        assert prompt_res.messages
        prompt_text = prompt_res.messages[0].content.text
        assert "Магістратура з AI" in prompt_text
        assert "Germany" in prompt_text
        assert "HITL" in prompt_text


async def test_mcp_tools_legacy_happy_paths(tmp_path: Path) -> None:
    """Перевіряє 4 доменні інструменти через реальний stdio MCP call_tool."""
    async with _mcp_session(tmp_path / "apps.db") as session:
        # 1. search_universities (українська назва країни + аліас напряму)
        search_payload = _parse_tool_result(
            await session.call_tool(
                "search_universities",
                {"country": "Німеччина", "field": "AI", "max_tuition_eur": 5000},
            )
        )
        assert search_payload["status"] == "ok"
        assert search_payload["data"]["count"] == 1
        assert search_payload["data"]["universities"][0]["id"] == "tum"

        # 2. get_admission_requirements (пошук за аліасом)
        req_payload = _parse_tool_result(
            await session.call_tool("get_admission_requirements", {"university": "КПІ"})
        )
        assert req_payload["status"] == "ok"
        assert req_payload["data"]["id"] == "kpi"
        assert req_payload["data"]["required_docs"]

        # 3. check_eligibility (академічно підходить, але дефіцит бюджету -> підказка стипендій)
        elig_payload = _parse_tool_result(
            await session.call_tool(
                "check_eligibility",
                {
                    "university": "tum",
                    "gpa": 3.6,
                    "ielts": 7.0,
                    "annual_budget_eur": 10000,
                },
            )
        )
        assert elig_payload["status"] == "ok"
        assert elig_payload["data"]["eligible"] is False
        assert elig_payload["data"]["verdict"] == "academically_eligible_budget_gap"
        assert elig_payload["hint"] and "DAAD" in elig_payload["hint"]

        # 4. estimate_total_cost (зі знижкою на навчання та конвертацією у USD)
        cost_payload = _parse_tool_result(
            await session.call_tool(
                "estimate_total_cost",
                {
                    "university": "utartu",
                    "years": 2,
                    "scholarship_tuition_pct": 50,
                    "currency": "USD",
                },
            )
        )
        assert cost_payload["status"] == "ok"
        assert cost_payload["data"]["currency"] == "USD"
        assert cost_payload["data"]["fx_is_estimate"] is True
        # (6000*0.5 + 7800) * 2 + 100 = 21700 EUR
        assert cost_payload["data"]["breakdown_eur"]["total_net_eur"] == 21700.0


async def test_mcp_submit_application_idempotency_and_sqlite(tmp_path: Path) -> None:
    """Перевіряє ідемпотентний запис у applications.db, маскування email і відсутність дублікатів."""
    db_path = tmp_path / "applications_test.db"
    args = {
        "university": "tum",
        "program": "MSc Artificial Intelligence",
        "applicant_name": "Olena Koval",
        "applicant_email": "olena.koval@example.com",
        "gpa": 3.8,
        "ielts": 7.5,
        "idempotency_key": "thread-42:call-7",
    }

    async with _mcp_session(db_path) as session:
        first = _parse_tool_result(await session.call_tool("submit_application", args))
        second = _parse_tool_result(await session.call_tool("submit_application", args))

    assert first["status"] == "ok"
    assert first["data"]["idempotent_replay"] is False
    assert first["data"]["applicant_email_masked"] == "o***l@example.com"
    assert "olena.koval@example.com" not in json.dumps(first, ensure_ascii=False)

    assert second["status"] == "ok"
    assert second["data"]["idempotent_replay"] is True
    assert second["data"]["application_id"] == first["data"]["application_id"]

    # Перевіряємо фізичний стан SQLite: має бути рівно 1 запис
    conn = sqlite3.connect(str(db_path))
    try:
        count = conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
    finally:
        conn.close()
    assert count == 1


async def test_mcp_error_contracts_over_stdio(tmp_path: Path) -> None:
    """Перевіряє уніфікований error-контракт при невалідних аргументах по stdio."""
    async with _mcp_session(tmp_path / "apps.db") as session:
        unknown_uni = _parse_tool_result(
            await session.call_tool("get_admission_requirements", {"university": "hogwarts"})
        )
        assert unknown_uni["status"] == "error"
        assert unknown_uni["hint"]

        bad_gpa = _parse_tool_result(
            await session.call_tool(
                "check_eligibility",
                {"university": "tum", "gpa": 5.5, "ielts": 7.0},
            )
        )
        assert bad_gpa["status"] == "error"

        bad_email = _parse_tool_result(
            await session.call_tool(
                "submit_application",
                {
                    "university": "tum",
                    "program": "CS",
                    "applicant_name": "Ivan",
                    "applicant_email": "not-an-email",
                },
            )
        )
        assert bad_email["status"] == "error"


def test_finite_and_bool_guards_unit(tmp_path: Path) -> None:
    """Пряма перевірка захисту від NaN, Inf та bool у доменній логіці й submit_application_record."""
    assert tl.check_eligibility("tum", gpa=float("nan"), ielts=7.0)["status"] == "error"
    assert tl.check_eligibility("tum", gpa=float("inf"), ielts=7.0)["status"] == "error"
    assert tl.check_eligibility("tum", gpa=True, ielts=7.0)["status"] == "error"  # type: ignore[arg-type]
    assert (
        tl.estimate_total_cost("tum", years=2, scholarship_eur_per_year=float("-inf"))["status"]
        == "error"
    )
    assert (
        mcp_server.submit_application_record(
            university="tum",
            program="MSc CS",
            applicant_name="Olena",
            applicant_email="olena@example.com",
            gpa=float("nan"),
            db_path=tmp_path / "unit_apps.db",
        )["status"]
        == "error"
    )

async def test_mcp_unknown_university_returns_error_contract(tmp_path: Path) -> None:
    """Невідомий університет: status=error із підказкою, а не виняток протоколу."""
    async with _mcp_session(tmp_path / "apps.db") as session:
        payload = _parse_tool_result(
            await session.call_tool("get_admission_requirements", {"university": "Hogwarts"})
        )
    assert payload["status"] == "error" and payload["error"]


async def test_mcp_check_eligibility_rejects_low_ielts(tmp_path: Path) -> None:
    """Недостатній IELTS: tool повертає відмову з поясненням, а не eligible=True."""
    async with _mcp_session(tmp_path / "apps.db") as session:
        payload = _parse_tool_result(
            await session.call_tool(
                "check_eligibility", {"university": "tum", "gpa": 3.9, "ielts": 4.0}
            )
        )
    assert payload["status"] == "ok" and payload["data"]["eligible"] is False


async def test_mcp_estimate_total_cost_supports_usd_and_scales_with_years(tmp_path: Path) -> None:
    """Вартість у USD і лінійне зростання від кількості років навчання."""
    async with _mcp_session(tmp_path / "apps.db") as session:
        two = _parse_tool_result(
            await session.call_tool("estimate_total_cost", {"university": "tum", "years": 2, "currency": "USD"})
        )
        four = _parse_tool_result(
            await session.call_tool("estimate_total_cost", {"university": "tum", "years": 4, "currency": "USD"})
        )
    assert two["status"] == four["status"] == "ok"
    assert two["data"]["currency"] == "USD"
    assert four["data"]["total_net_converted"] > two["data"]["total_net_converted"]
