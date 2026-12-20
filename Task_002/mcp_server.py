"""Кастомний FastMCP-сервер (stdio) для аналізу квартальних продажів"""

from __future__ import annotations

import json
import logging
import statistics
import sys
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from domain import (  # noqa: F401  (реекспорт для зворотної сумісності імпортів)
    SAFE_REPORT_NAME_RE,
    VALID_EXPORT_FORMATS,
    VALID_GROUP_BY,
    VALID_METRICS,
    VALID_PERIOD_RE,
    VALID_REGIONS,
)

logger = logging.getLogger("mcp_server")

mcp = FastMCP("data_analysis")

# --- Параметри виявлення аномалій ---
# Метод: відхилення місячного значення від медіани кварталу (стійка до викидів оцінка).
ANOMALY_DEVIATION_THRESHOLD_PCT = 50.0
ANOMALY_MIN_POINTS = 3

# --- Помісячні дані продажів за 2026-Q1 ---
# West (2026-Q1):    revenue = 245000, orders = 980,  avg_check = 250.00
# Central (2026-Q1): revenue = 310000, orders = 1105, avg_check = 280.54
# Містять visits (для conversion_rate) та чутливі бізнес-поля margin і unit_cost (назовні не віддаються).
SALES_RECORDS: list[dict[str, Any]] = [
    {
        "period": "2026-Q1",
        "month": "2026-01",
        "region": "West",
        "category": "Electronics",
        "revenue": 65000.0,
        "orders": 260,
        "visits": 5200,
        "margin": 0.24,
        "unit_cost": 190.0,
    },
    {
        "period": "2026-Q1",
        "month": "2026-02",
        "region": "West",
        "category": "Electronics",
        "revenue": 125000.0,
        "orders": 500,
        "visits": 10000,
        "margin": 0.27,
        "unit_cost": 182.5,
    },
    {
        "period": "2026-Q1",
        "month": "2026-03",
        "region": "West",
        "category": "Home",
        "revenue": 55000.0,
        "orders": 220,
        "visits": 11000,
        "margin": 0.21,
        "unit_cost": 197.5,
    },
    {
        "period": "2026-Q1",
        "month": "2026-01",
        "region": "Central",
        "category": "Electronics",
        "revenue": 85000.0,
        "orders": 305,
        "visits": 6100,
        "margin": 0.25,
        "unit_cost": 209.0,
    },
    {
        "period": "2026-Q1",
        "month": "2026-02",
        "region": "Central",
        "category": "Accessories",
        "revenue": 155000.0,
        "orders": 550,
        "visits": 11000,
        "margin": 0.31,
        "unit_cost": 194.4,
    },
    {
        "period": "2026-Q1",
        "month": "2026-03",
        "region": "Central",
        "category": "Home",
        "revenue": 70000.0,
        "orders": 250,
        "visits": 12500,
        "margin": 0.22,
        "unit_cost": 218.4,
    },
]


# Поля, які повертаються клієнтам. margin і unit_cost лишаються лише всередині сервера (data minimization):
# дані, яких агент не бачив, він не може розкрити у відповіді.
PUBLIC_RECORD_FIELDS: tuple[str, ...] = ("period", "month", "region", "category", "revenue", "orders", "visits")


def _public_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in PUBLIC_RECORD_FIELDS}


def _ok(data: dict[str, Any]) -> str:
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _err(error: str, hint: str = "") -> str:
    payload: dict[str, Any] = {"status": "error", "error": error}
    if hint:
        payload["hint"] = hint
    return json.dumps(payload, ensure_ascii=False)


def _filter_records(period: str, region: str = "All") -> list[dict[str, Any]]:
    rows = [r for r in SALES_RECORDS if r["period"] == period]
    if region != "All":
        rows = [r for r in rows if r["region"] == region]
    return rows


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    revenue = round(sum(float(r["revenue"]) for r in rows), 2)
    orders = int(sum(int(r["orders"]) for r in rows))
    visits = int(sum(int(r["visits"]) for r in rows))
    avg_check = round(revenue / orders, 2) if orders > 0 else 0.0
    conversion_rate = round(orders / visits, 4) if visits > 0 else 0.0
    return {
        "revenue": revenue,
        "orders": orders,
        "visits": visits,
        "avg_check": avg_check,
        "conversion_rate": conversion_rate,
    }


@mcp.tool()
def load_sales_data(period: str, region: Literal["West", "Central", "All"] = "All") -> str:
    """Завантаження квартальних та помісячних даних продажів за регіоном.

    Args:
        period: Період у форматі YYYY-Q[1-4] (наприклад, 2026-Q1).
        region: Регіон (West, Central або All).

    Returns:
        JSON-рядок формату {"status": "ok"|"error", ...}.
    """
    if not VALID_PERIOD_RE.match(period or ""):
        return _err(f"Некоректний період: {period!r}", "Очікується формат YYYY-Q1..YYYY-Q4.")
    if region not in VALID_REGIONS:
        return _err(f"Невідомий регіон: {region!r}", f"Дозволено: {sorted(VALID_REGIONS)}")

    rows = _filter_records(period, region)
    if not rows:
        return _err(f"Немає даних продажів для {period} і регіону {region}.")

    summary = _aggregate_rows(rows)
    logger.info("load_sales_data: period=%s region=%s rows=%d", period, region, len(rows))
    return _ok(
        {
            "period": period,
            "region": region,
            "summary": summary,
            "monthly_records": [_public_row(r) for r in rows],
        }
    )


@mcp.tool()
def calculate_kpis(
    period: str,
    metric: Literal["revenue", "orders", "avg_check", "conversion_rate"] = "revenue",
    group_by: Literal["region", "month", "category"] = "region",
) -> str:
    """Розрахунок агрегованих KPI (виручка, замовлення, середній чек, конверсія) з групуванням.

    Args:
        period: Період у форматі YYYY-Q[1-4].
        metric: Цільова метрика (revenue, orders, avg_check, conversion_rate).
        group_by: Поле групування (region, month, category).

    Returns:
        JSON-рядок із підсумками та розбивкою по групах.
    """
    if not VALID_PERIOD_RE.match(period or ""):
        return _err(f"Некоректний період: {period!r}", "Очікується формат YYYY-Q1..YYYY-Q4.")
    if metric not in VALID_METRICS:
        return _err(f"Невідома метрика: {metric!r}", f"Дозволено: {sorted(VALID_METRICS)}")
    if group_by not in VALID_GROUP_BY:
        return _err(f"Некоректне групування: {group_by!r}", f"Дозволено: {sorted(VALID_GROUP_BY)}")

    rows = _filter_records(period, "All")
    if not rows:
        return _err(f"Немає даних для розрахунку KPI за період {period}.")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[group_by]), []).append(row)

    breakdown = {
        key: _aggregate_rows(group_rows)
        for key, group_rows in sorted(grouped.items())
    }
    totals = _aggregate_rows(rows)

    logger.info("calculate_kpis: period=%s metric=%s group_by=%s", period, metric, group_by)
    return _ok(
        {
            "period": period,
            "metric": metric,
            "group_by": group_by,
            "totals": totals,
            "breakdown": breakdown,
            "metric_by_group": {k: v[metric] for k, v in breakdown.items()},
        }
    )


@mcp.tool()
def detect_sales_anomalies(
    period: str,
    metric: Literal["revenue", "orders", "avg_check", "conversion_rate"] = "revenue",
) -> str:
    """Виявлення аномалій: відхилення місячного значення метрики від медіани кварталу.

    Args:
        period: Період у форматі YYYY-Q[1-4].
        metric: Метрика для перевірки (revenue, orders, avg_check, conversion_rate).

    Returns:
        JSON-рядок зі списком аномалій (відхилення від медіани у %, зміна MoM, напрям)
        та помісячною серією. Для менш ніж 3 місяців аномалії не шукаються.
    """
    if not VALID_PERIOD_RE.match(period or ""):
        return _err(f"Некоректний період: {period!r}", "Очікується формат YYYY-Q1..YYYY-Q4.")
    if metric not in VALID_METRICS:
        return _err(f"Невідома метрика: {metric!r}", f"Дозволено: {sorted(VALID_METRICS)}")

    rows = _filter_records(period, "All")
    if not rows:
        return _err(f"Немає даних для пошуку аномалій за період {period}.")

    by_month: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_month.setdefault(str(row["month"]), []).append(row)

    months = sorted(by_month.keys())
    series = [(m, _aggregate_rows(by_month[m])[metric]) for m in months]
    anomalies: list[dict[str, Any]] = []
    median = statistics.median(v for _, v in series) if series else 0.0
    note = ""

    if len(series) < ANOMALY_MIN_POINTS:
        note = f"Недостатньо даних: потрібно щонайменше {ANOMALY_MIN_POINTS} місяці."
    elif median == 0:
        note = "Медіана дорівнює нулю: відносні відхилення не визначені."
    else:
        for idx, (month, value) in enumerate(series):
            deviation_pct = round((value - median) / median * 100.0, 2)
            if abs(deviation_pct) < ANOMALY_DEVIATION_THRESHOLD_PCT:
                continue
            direction = "spike" if deviation_pct > 0 else "drop"
            prev_month, prev_val = series[idx - 1] if idx > 0 else (None, None)
            mom_pct = round((value - prev_val) / prev_val * 100.0, 2) if prev_val else None
            anomalies.append(
                {
                    "month": month,
                    "metric": metric,
                    "value": value,
                    "median": median,
                    "deviation_pct": deviation_pct,
                    "previous_month": prev_month,
                    "mom_pct": mom_pct,
                    "direction": direction,
                    "issue": f"Unexpected {direction} in {metric} ({deviation_pct:+.2f}% vs quarter median)",
                }
            )

    logger.info("detect_sales_anomalies: period=%s metric=%s found=%d", period, metric, len(anomalies))
    payload: dict[str, Any] = {
        "period": period,
        "metric": metric,
        "method": "median_deviation",
        "threshold_pct": ANOMALY_DEVIATION_THRESHOLD_PCT,
        "median": median,
        "monthly_series": [{"month": m, "value": v} for m, v in series],
        "anomalies": anomalies,
    }
    if note:
        payload["note"] = note
    return _ok(payload)


@mcp.tool()
def export_dashboard(
    report_name: str,
    format: Literal["pdf", "html", "json", "csv"] = "pdf",
    period: str = "2026-Q1",
) -> str:
    """Експорт або публікація фінального дашборду (ризикова дія — лише після HITL).

    Це навчальна імітація: файл не створюється, повертається ідентифікатор експорту.

    Args:
        report_name: Безпечна назва звіту (3..64 символи: латиниця, цифри, _ або -).
        format: Формат експорту (pdf, html, json, csv).
        period: Період, за який сформовано дашборд (YYYY-Q[1-4]).

    Returns:
        JSON-рядок зі статусом експорту.
    """
    if not SAFE_REPORT_NAME_RE.match(report_name or ""):
        return _err(
            f"Небезпечна або некоректна назва звіту: {report_name!r}",
            "Дозволено лише A-Z, a-z, 0-9, '_' та '-' (3..64 символи).",
        )
    if format not in VALID_EXPORT_FORMATS:
        return _err(f"Непідтримуваний формат: {format!r}", f"Дозволено: {sorted(VALID_EXPORT_FORMATS)}")
    if not VALID_PERIOD_RE.match(period or ""):
        return _err(f"Некоректний період: {period!r}", "Очікується формат YYYY-Q1..YYYY-Q4.")
    if not _filter_records(period, "All"):
        return _err(f"Немає даних для експорту за період {period}.")

    export_id = f"EXP-{report_name}-{format.upper()}"
    logger.info("export_dashboard: export_id=%s period=%s", export_id, period)
    return _ok(
        {
            "export_id": export_id,
            "report_name": report_name,
            "format": format,
            "period": period,
            "status": "exported",
        }
    )


def main() -> None:
    """Запуск сервера по stdio. Логи лише в stderr, щоб не зламати JSON-RPC у stdout."""
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
