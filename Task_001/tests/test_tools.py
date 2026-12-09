"""Функціональні тести 5 доменних інструментів, FALLBACKS, audit_log та Agentic RAG."""

import json
import sqlite3
from pathlib import Path

import pytest

from data import GROUND_TRUTH
from knowledge import execute_search_knowledge
from safety import MAX_DELETE_ROWS
from tools import (
    execute_delete_records,
    execute_describe_stats,
    execute_detect_anomalies,
    execute_linear_forecast,
    execute_run_query,
    preview_delete_count,
    run_tool_with_fallback,
)


def test_run_query_monthly_mom_matches_ground_truth(tmp_db: Path) -> None:
    raw = execute_run_query(tmp_db, "sales_2025", aggregation="group_by_month_mom")
    res = json.loads(raw)
    assert res["status"] == "ok"
    data = res["data"]

    assert len(data["rows"]) == 12
    assert data["top_mom_month"] == GROUND_TRUTH["top_mom_month"]
    assert data["top_mom_pct"] == GROUND_TRUTH["top_mom_pct"]

    total = sum(data["values"])
    assert total == GROUND_TRUTH["total_revenue_2025"]


def test_run_query_scalar_sum_and_error_hint(tmp_db: Path) -> None:
    ok_res = json.loads(
        execute_run_query(
            tmp_db,
            "sales_2025",
            columns=["revenue"],
            where_clause="month = '2025-07'",
            aggregation="sum",
        )
    )
    assert ok_res["status"] == "ok"
    assert ok_res["data"]["value"] == 24_000.0

    err_res = json.loads(execute_run_query(tmp_db, "sales_2025", columns=["unknown_col"]))
    assert err_res["status"] == "error"
    assert "hint" in err_res


def test_describe_stats_and_anomalies_both_methods(tmp_db: Path) -> None:
    vals = list(GROUND_TRUTH["monthly_revenue"].values())
    months = list(GROUND_TRUTH["monthly_revenue"].keys())

    stats_res = json.loads(execute_describe_stats(json.dumps(vals)))
    assert stats_res["status"] == "ok"
    assert stats_res["data"]["count"] == 12
    assert stats_res["data"]["sum"] == GROUND_TRUTH["total_revenue_2025"]

    z_res = json.loads(execute_detect_anomalies(vals, method="zscore"))
    assert z_res["status"] == "ok"
    z_months = [months[i] for i in z_res["data"]["anomaly_indices"]]
    assert z_months == GROUND_TRUTH["anomalies_zscore"] == ["2025-07", "2025-11"]

    iqr_res = json.loads(execute_detect_anomalies(vals, method="iqr"))
    assert iqr_res["status"] == "ok"
    iqr_months = [months[i] for i in iqr_res["data"]["anomaly_indices"]]
    assert iqr_months == GROUND_TRUTH["anomalies_iqr"] == ["2025-07", "2025-11"]


def test_linear_forecast_matches_ground_truth() -> None:
    vals = list(GROUND_TRUTH["monthly_revenue"].values())
    res = json.loads(execute_linear_forecast(vals, periods_ahead=3))
    assert res["status"] == "ok"
    assert res["data"]["forecast"] == GROUND_TRUTH["forecast_q1_2026"]


def test_fallbacks_zscore_to_iqr_and_linear_to_moving_average() -> None:
    # 1. Сталий ряд -> zscore дає помилку (std=0) -> автоматичний fallback на iqr
    raw_anom, used_fb_1 = run_tool_with_fallback(
        execute_detect_anomalies,
        "detect_anomalies",
        {"values": [100.0, 100.0, 100.0, 100.0], "method": "zscore"},
    )
    res_anom = json.loads(raw_anom)
    assert used_fb_1 is True
    assert res_anom["status"] == "ok"
    assert res_anom["data"]["fallback_from"] == "zscore"
    assert res_anom["data"]["fallback_to"] == "iqr"

    # 2. Вироджений ряд -> linear_ols дає помилку -> автоматичний fallback на moving_average
    raw_fc, used_fb_2 = run_tool_with_fallback(
        execute_linear_forecast,
        "linear_forecast",
        {"values": [50.0, 50.0, 50.0, 50.0], "periods_ahead": 3},
    )
    res_fc = json.loads(raw_fc)
    assert used_fb_2 is True
    assert res_fc["status"] == "ok"
    assert res_fc["data"]["fallback_to"] == "moving_average"
    assert res_fc["data"]["forecast"] == [50.0, 50.0, 50.0]


def test_delete_records_preview_idempotency_audit_and_row_limit(tmp_db: Path) -> None:
    # Прев'ю має бачити рівно 3 тестові рядки у staging
    assert preview_delete_count(tmp_db, "sales_import_staging", "category = 'TEST_IMPORT'") == 3

    # Перевищення ліміту MAX_DELETE_ROWS (у sales_2025 96 рядків з revenue > 0) -> блокується
    over_limit = json.loads(
        execute_delete_records(
            tmp_db,
            "sales_2025",
            "revenue > 0",
            idempotency_key="t-limit:1",
        )
    )
    assert over_limit["status"] == "error"
    assert str(MAX_DELETE_ROWS) in over_limit["error"]

    # Перше виконання видаляє 3 рядки і пише запис в audit_log
    first = json.loads(
        execute_delete_records(
            tmp_db,
            "sales_import_staging",
            "category = 'TEST_IMPORT'",
            idempotency_key="thread-A:1",
        )
    )
    assert first["status"] == "ok"
    assert first["data"]["rows_deleted"] == 3
    assert first["data"]["already_executed"] is False

    # Повторний виклик із тим самим idempotency_key не дублює дію
    second = json.loads(
        execute_delete_records(
            tmp_db,
            "sales_import_staging",
            "category = 'TEST_IMPORT'",
            idempotency_key="thread-A:1",
        )
    )
    assert second["status"] == "ok"
    assert second["data"]["already_executed"] is True
    assert second["data"]["rows_deleted"] == 3

    # Перевіряємо фізичний стан таблиць: staging=0, sales_2025=96, audit_log=1
    conn = sqlite3.connect(str(tmp_db))
    try:
        assert conn.execute("SELECT COUNT(*) FROM sales_import_staging").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM sales_2025").fetchone()[0] == 96
        assert conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == 1
    finally:
        conn.close()


def test_rag_search_offline_with_fake_embeddings(
    tmp_chroma_dir: Path,
    fake_embeddings: object,
) -> None:
    hit = json.loads(
        execute_search_knowledge(
            "Чим відрізняється Z-score від IQR?",
            top_k=2,
            persist_dir=tmp_chroma_dir,
            embedding_fn=fake_embeddings,
        )
    )
    assert hit["status"] == "ok"
    assert hit["data"]["found"] >= 1
    found_ids = {m["id"] for m in hit["data"]["matches"]}
    assert found_ids & {"doc_03_zscore_method", "doc_04_iqr_method"}

    miss = json.loads(
        execute_search_knowledge(
            "рецепт борщу з пампушками",
            top_k=2,
            persist_dir=tmp_chroma_dir,
            embedding_fn=fake_embeddings,
        )
    )
    assert miss["status"] == "ok"
    assert miss["data"]["found"] == 0


@pytest.mark.live
def test_rag_search_live_multilingual_model(tmp_chroma_dir: Path) -> None:
    """Опційний live-тест із реальною моделлю ембеддингів (пропускається за замовчуванням)."""
    res = json.loads(
        execute_search_knowledge(
            "Як очистити дані від викидів перед прогнозуванням?",
            top_k=2,
            persist_dir=tmp_chroma_dir,
        )
    )
    assert res["status"] == "ok"
    assert res["data"]["found"] >= 1

def test_linear_forecast_ignore_indices_keeps_time_axis() -> None:
    vals = list(GROUND_TRUTH["monthly_revenue"].values())
    idx = GROUND_TRUTH["anomaly_indices"]
    assert idx == [6, 10]

    res = json.loads(execute_linear_forecast(vals, periods_ahead=3, ignore_indices=idx))
    assert res["status"] == "ok"
    assert res["data"]["points_used"] == 10
    assert res["data"]["ignored_indices"] == idx
    assert res["data"]["forecast"] == GROUND_TRUTH["forecast_q1_2026_cleaned"]

    # Просте видалення місяців зсуває вісь часу -> інший (хибний) нахил і прогноз
    naive_vals = [v for i, v in enumerate(vals) if i not in idx]
    naive = json.loads(execute_linear_forecast(naive_vals, periods_ahead=3))
    assert naive["data"]["forecast"] != res["data"]["forecast"]
    assert naive["data"]["slope"] > res["data"]["slope"]

    # Очищений прогноз нижчий за сирий: листопадовий сплеск більше не завищує тренд
    assert res["data"]["forecast"][0] < GROUND_TRUTH["forecast_q1_2026"][0]


def test_linear_fallback_not_used_for_invalid_input() -> None:
    # NaN — це помилка вводу, а не вироджений ряд: fallback не маскує її «успішним» результатом
    raw, used_fb = run_tool_with_fallback(
        execute_linear_forecast,
        "linear_forecast",
        {"values": [1.0, float("nan"), 3.0, 4.0], "periods_ahead": 3},
    )
    assert used_fb is False
    assert json.loads(raw)["status"] == "error"
