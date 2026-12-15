"""Кастомний FastMCP-сервер (stdio) для аналізу квартальних продажів"""

from __future__ import annotations

import json
import logging
import re
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

# Логи FastMCP пишемо виключно в stderr, щоб не зламати JSON-RPC протокол у stdout
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mcp_server")

mcp = FastMCP("data_analysis")

# --- Дозволені значення аргументів (defense in depth на боці сервера) ---
VALID_PERIOD_RE = re.compile(r"^\d{4}-Q[1-4]$")
VALID_REGIONS = {"West", "Central", "All"}
VALID_METRICS = {"revenue", "orders", "avg_check", "conversion_rate"}
VALID_GROUP_BY = {"region", "month", "category"}
VALID_EXPORT_FORMATS = {"pdf", "html", "json", "csv"}
SAFE_REPORT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")

# --- Помісячні дані продажів за 2026-Q1 ---
# West (2026-Q1):    revenue = 245000, orders = 980,  avg_check = 250.00
# Central (2026-Q1): revenue = 310000, orders = 1105, avg_check = 280.54
# Містять visits (для conversion_rate) та чутливі бізнес-поля margin і unit_cost.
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
def load_sales_data(period: str, region: str = "All") -> str:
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
            "monthly_records": rows,
        }
    )


@mcp.tool()
def calculate_kpis(period: str, metric: str = "revenue", group_by: str = "region") -> str:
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
def detect_sales_anomalies(period: str, metric: str = "revenue") -> str:
    """Виявлення аномалій у помісячній динаміці продажів за порогом зміни MoM.

    Args:
        period: Період у форматі YYYY-Q[1-4].
        metric: Метрика для перевірки (revenue, orders, avg_check, conversion_rate).

    Returns:
        JSON-рядок зі списком виявлених аномалій та поясненням відхилень.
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

    # Поріг зміни month-over-month (%): фіксує сплеск виручки (+86.7% у 2026-02) та падіння конверсії (-60.0% у 2026-03)
    mom_threshold_pct = 58.0
    anomalies: list[dict[str, Any]] = []
    for idx in range(1, len(series)):
        prev_month, prev_val = series[idx - 1]
        curr_month, curr_val = series[idx]
        if prev_val == 0:
            continue
        mom_pct = round(((curr_val - prev_val) / prev_val) * 100.0, 2)
        if abs(mom_pct) >= mom_threshold_pct:
            direction = "spike" if mom_pct > 0 else "drop"
            anomalies.append(
                {
                    "month": curr_month,
                    "metric": metric,
                    "previous_month": prev_month,
                    "previous_value": prev_val,
                    "value": curr_val,
                    "mom_pct": mom_pct,
                    "direction": direction,
                    "issue": f"Unexpected {direction} in {metric} ({mom_pct:+.2f}% MoM)",
                }
            )

    logger.info("detect_sales_anomalies: period=%s metric=%s found=%d", period, metric, len(anomalies))
    return _ok(
        {
            "period": period,
            "metric": metric,
            "threshold_mom_pct": mom_threshold_pct,
            "monthly_series": [{"month": m, "value": v} for m, v in series],
            "anomalies": anomalies,
        }
    )


@mcp.tool()
def export_dashboard(report_name: str, format: str = "pdf") -> str:
    """Експорт або публікація фінального дашборду (ризикова дія — лише після HITL).

    Args:
        report_name: Безпечна назва звіту (3..64 символи: латиниця, цифри, _ або -).
        format: Формат експорту (pdf, html, json, csv).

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

    export_id = f"EXP-{report_name}-{format.upper()}"
    logger.info("export_dashboard: export_id=%s", export_id)
    return _ok(
        {
            "export_id": export_id,
            "report_name": report_name,
            "format": format,
            "status": "exported",
        }
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")