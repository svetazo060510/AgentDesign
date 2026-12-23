"""Офлайн юніт-тести для допоміжних функцій і бенчмарку в evals.py."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any

import pytest

import evals
import mas_crewai as mc


def test_extract_fingerprint_handles_valid_and_invalid_payloads() -> None:
    assert evals._extract_fingerprint({"fingerprint": "  abc123  "}) == "abc123"
    assert evals._extract_fingerprint({"fingerprint": "   "}) is None
    assert evals._extract_fingerprint({"fingerprint": 12345}) is None
    assert evals._extract_fingerprint(None) is None
    assert evals._extract_fingerprint("not-a-mapping") is None


def test_sum_budgets_aggregates_multiple_reports_and_empty_list() -> None:
    empty = evals._sum_budgets([])
    assert empty["tokens_used"] == 0
    assert empty["llm_calls"] == 0
    assert empty["cost_usd"] == 0.0

    reports = [
        {
            "budget": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "llm_calls": 1,
                "cost_usd": 0.0012,
                "elapsed_active_s": 1.25,
            }
        },
        {
            "budget": {
                "prompt_tokens": 200,
                "completion_tokens": 25,
                "llm_calls": 2,
                "cost_usd": 0.0023,
                "elapsed_active_s": 0.75,
            }
        },
    ]
    total = evals._sum_budgets(reports)
    assert total["prompt_tokens"] == 300
    assert total["completion_tokens"] == 75
    assert total["tokens_used"] == 375
    assert total["llm_calls"] == 3
    assert total["cost_usd"] == pytest.approx(0.0035, abs=1e-6)
    assert total["elapsed_active_s"] == pytest.approx(2.0, abs=1e-4)


def test_count_db_rows_handles_missing_and_populated_sqlite(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.db"
    assert evals._count_db_rows(missing) == 0

    db_path = tmp_path / "apps.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE applications (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO applications VALUES (1), (2)")
    assert evals._count_db_rows(db_path) == 2


def test_run_crewai_benchmark_case_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_crewai(query: str, *, session_id: str) -> dict[str, Any]:
        return {
            "status": "completed",
            "run_id": "bench-run-1",
            "final_answer": "TUM (Technical University of Munich) підходить для MSc AI.",
            "budget": {"tokens_used": 420, "cost_usd": 0.0015, "elapsed_active_s": 2.1},
        }

    monkeypatch.setattr(mc, "run_crewai_query", _fake_crewai)

    res = evals.run_crewai_benchmark_case()
    assert res["framework"] == "crewai"
    assert res["case_id"] == "advisor_germany_ai"
    assert res["passed"] is True
    assert res["run_id"] == "bench-run-1"

