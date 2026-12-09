"""П'ять доменних інструментів Data Analyst із JSON-контрактом, SQL-захистом та FALLBACKS."""

import json
import logging
import math
import sqlite3
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from data import DEFAULT_DB_PATH, TABLE_SCHEMAS
from safety import MAX_DELETE_ROWS, Deadline
from schemas import (
    DeleteRecordsInput,
    DescribeStatsInput,
    DetectAnomaliesInput,
    LinearForecastInput,
    RunQueryInput,
    parse_where_clause,
)

logger = logging.getLogger(__name__)


def _ok(data: dict[str, Any]) -> str:
    """Формує стандартну успішну JSON-відповідь інструмента."""
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _err(error: str, hint: Optional[str] = None) -> str:
    """Формує стандартну JSON-відповідь про помилку без трейсбеку."""
    payload: dict[str, Any] = {"status": "error", "error": error}
    if hint:
        payload["hint"] = hint
    return json.dumps(payload, ensure_ascii=False)


def _format_validation_error(exc: ValidationError) -> str:
    """Стисло перетворює Pydantic ValidationError на зрозумілий текст."""
    messages = [err.get("msg", str(err)) for err in exc.errors()]
    return "; ".join(messages)


def _connect_readonly(db_path: Path | str, deadline: Optional[Deadline] = None) -> sqlite3.Connection:
    """Відкриває SQLite у режимі лише для читання (mode=ro) з підтримкою переривання за Deadline."""
    resolved = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    if deadline is not None:
        conn.set_progress_handler(deadline.sqlite_progress_handler(), 1000)
    return conn


def preview_delete_count(db_path: Path | str, table: str, where_clause: str) -> int:
    """Read-only підрахунок рядків, які зачепить delete_records (для HITL-прев'ю людині)."""
    validated = DeleteRecordsInput(table=table, where_clause=where_clause)
    sql_where, params = parse_where_clause(validated.where_clause, TABLE_SCHEMAS[validated.table])
    conn = _connect_readonly(db_path)
    try:
        row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM {validated.table} WHERE {sql_where}",
            params,
        ).fetchone()
        return int(row["cnt"]) if row else 0
    finally:
        conn.close()


def execute_run_query(
    db_path: Path | str,
    table: str,
    columns: Optional[list[str]] = None,
    where_clause: Optional[str] = None,
    aggregation: Optional[str] = None,
    deadline: Optional[Deadline] = None,
) -> str:
    """Виконує безпечний read-only запит до SQLite з підтримкою агрегацій і MoM."""
    try:
        inp = RunQueryInput(
            table=table,
            columns=columns or ["*"],
            where_clause=where_clause,
            aggregation=aggregation,
        )
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint="Перевір назву таблиці ('sales_2025'), колонки та синтаксис where_clause.",
        )

    sql_where = ""
    params: list[Any] = []
    if inp.where_clause and inp.where_clause.strip():
        sql_where, params = parse_where_clause(inp.where_clause, TABLE_SCHEMAS[inp.table])
        sql_where = f" WHERE {sql_where}"

    try:
        conn = _connect_readonly(db_path, deadline=deadline)
    except sqlite3.Error as exc:
        return _err(f"Не вдалося відкрити БД для читання: {exc}")

    try:
        cur = conn.cursor()

        # Спеціальна агрегація по місяцях (також із розрахунком MoM %)
        if inp.aggregation in ("group_by_month", "group_by_month_mom"):
            has_orders = "orders" in TABLE_SCHEMAS[inp.table]
            select_extra = ", SUM(orders) AS orders" if has_orders else ""
            sql = (
                f"SELECT month, ROUND(SUM(revenue), 2) AS revenue{select_extra} "
                f"FROM {inp.table}{sql_where} GROUP BY month ORDER BY month"
            )
            raw_rows = [dict(r) for r in cur.execute(sql, params).fetchall()]
            months = [r["month"] for r in raw_rows]
            values = [float(r["revenue"]) for r in raw_rows]

            if inp.aggregation == "group_by_month_mom":
                best_month: Optional[str] = None
                best_pct: Optional[float] = None
                for idx, row in enumerate(raw_rows):
                    if idx == 0 or values[idx - 1] == 0:
                        row["mom_pct"] = None
                    else:
                        pct = round((values[idx] - values[idx - 1]) / values[idx - 1] * 100.0, 2)
                        row["mom_pct"] = pct
                        if best_pct is None or pct > best_pct:
                            best_pct = pct
                            best_month = row["month"]
                return _ok(
                    {
                        "table": inp.table,
                        "aggregation": inp.aggregation,
                        "rows": raw_rows,
                        "months": months,
                        "values": values,
                        "top_mom_month": best_month,
                        "top_mom_pct": best_pct,
                    }
                )

            return _ok(
                {
                    "table": inp.table,
                    "aggregation": inp.aggregation,
                    "rows": raw_rows,
                    "months": months,
                    "values": values,
                }
            )

        # Скалярні агрегації: sum, avg, count, min, max
        if inp.aggregation in ("sum", "avg", "count", "min", "max"):
            if inp.aggregation == "count":
                expr = "COUNT(*)"
                col_label = "count"
            else:
                target_col = "revenue" if inp.columns == ["*"] else inp.columns[0]
                expr = f"ROUND({inp.aggregation.upper()}({target_col}), 2)"
                col_label = f"{inp.aggregation}_{target_col}"
            sql = f"SELECT {expr} AS result FROM {inp.table}{sql_where}"
            row = cur.execute(sql, params).fetchone()
            return _ok(
                {
                    "table": inp.table,
                    "aggregation": inp.aggregation,
                    "metric": col_label,
                    "value": row["result"] if row else None,
                }
            )

        # Звичайна вибірка рядків (обмежена 200 рядками для компактності)
        col_sql = "*" if inp.columns == ["*"] else ", ".join(inp.columns)
        sql = f"SELECT {col_sql} FROM {inp.table}{sql_where} LIMIT 200"
        rows = [dict(r) for r in cur.execute(sql, params).fetchall()]
        return _ok({"table": inp.table, "row_count": len(rows), "rows": rows})

    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            return _err("SQL-запит перервано через перевищення дедлайну часу.")
        return _err(f"Помилка SQL-запиту: {exc}", hint="Перевір умову where_clause та колонки.")
    finally:
        conn.close()


def execute_describe_stats(data_json: str) -> str:
    """Обчислює описову статистику для JSON-масиву чисел."""
    try:
        inp = DescribeStatsInput(data_json=data_json)
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint="Передай коректний JSON-масив чисел, наприклад '[106000, 109000, 112000]'.",
        )

    vals = [float(x) for x in json.loads(inp.data_json)]
    if len(vals) >= 2:
        q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    else:
        q1 = q3 = vals[0]

    return _ok(
        {
            "count": len(vals),
            "sum": round(sum(vals), 2),
            "mean": round(statistics.mean(vals), 2),
            "median": round(statistics.median(vals), 2),
            "std": round(statistics.pstdev(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
        }
    )


def execute_detect_anomalies(values: list[float], method: str = "zscore") -> str:
    """Виявляє аномалії методом Z-score (|z| > 2.0) або IQR (1.5 * IQR)."""
    try:
        inp = DetectAnomaliesInput(values=values, method=method)  # type: ignore[arg-type]
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint="Передай щонайменше 4 числа та method='zscore' або 'iqr'.",
        )

    vals = [float(v) for v in inp.values]

    if inp.method == "zscore":
        mean_v = statistics.mean(vals)
        std_v = statistics.pstdev(vals)
        if std_v == 0.0:
            return _err(
                "Стандартне відхилення дорівнює 0 — метод zscore неможливо застосувати.",
                hint="Спробуй метод 'iqr' або перевір, чи не всі значення однакові.",
            )
        threshold = 2.0
        found = []
        for idx, v in enumerate(vals):
            z = (v - mean_v) / std_v
            if abs(z) > threshold:
                found.append({"index": idx, "value": v, "zscore": round(z, 2)})
        return _ok(
            {
                "method": "zscore",
                "mean": round(mean_v, 2),
                "std": round(std_v, 2),
                "threshold": threshold,
                "anomalies": found,
                "anomaly_indices": [a["index"] for a in found],
                "anomaly_values": [a["value"] for a in found],
            }
        )

    # Метод IQR (1.5 * IQR)
    q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    found = [
        {"index": idx, "value": v}
        for idx, v in enumerate(vals)
        if v < lower or v > upper
    ]
    return _ok(
        {
            "method": "iqr",
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "anomalies": found,
            "anomaly_indices": [a["index"] for a in found],
            "anomaly_values": [a["value"] for a in found],
        }
    )


def execute_linear_forecast(
    values: list[float],
    periods_ahead: int = 3,
    ignore_indices: Optional[list[int]] = None,
) -> str:
    """
    Будує лінійний прогноз методом найменших квадратів (OLS) на 1..12 періодів.
    Точки з ignore_indices (аномалії) виключаються з підгонки, але вісь часу зберігається:
    прогноз продовжується з періоду len(values) + 1.
    """
    try:
        inp = LinearForecastInput(
            values=values, periods_ahead=periods_ahead, ignore_indices=ignore_indices
        )
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint="Передай щонайменше 3 числа, periods_ahead від 1 до 12 та коректні ignore_indices.",
        )

    n = len(inp.values)
    skip = set(inp.ignore_indices or [])
    # Реальні номери періодів (1..n) збережених точок — вісь часу не стискається
    pts = [(i + 1, float(v)) for i, v in enumerate(inp.values) if i not in skip]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    if max(ys) == min(ys):
        return _err(
            "Вироджений ряд (усі значення однакові) — лінійна регресія не виявляє тренду.",
            hint="Використай ковзне середнє (moving average).",
        )

    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
    intercept = y_mean - slope * x_mean

    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    forecast = [round(intercept + slope * (n + k), 2) for k in range(1, inp.periods_ahead + 1)]
    return _ok(
        {
            "method": "linear_ols",
            "slope": round(slope, 2),
            "intercept": round(intercept, 2),
            "r_squared": round(r_squared, 4),
            "periods_ahead": inp.periods_ahead,
            "points_used": len(pts),
            "ignored_indices": sorted(skip),
            "forecast": forecast,
        }
    )


def execute_delete_records(
    db_path: Path | str,
    table: str,
    where_clause: str,
    idempotency_key: Optional[str] = None,
) -> str:
    """
    Виконує ризикове видалення рядків в одній транзакції з записом в audit_log.
    Повторно валідує аргументи безпосередньо перед виконанням (захист після update_state).
    """
    try:
        inp = DeleteRecordsInput(table=table, where_clause=where_clause)
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint="Вкажи валідну таблицю та непорожній where_clause.",
        )

    sql_where, params = parse_where_clause(inp.where_clause, TABLE_SCHEMAS[inp.table])
    key = idempotency_key or f"manual:{inp.table}:{sql_where}:{params}"

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        # Перевірка ідемпотентності: чи не виконувалася вже ця дія
        existing = cur.execute(
            "SELECT rows_deleted, ts FROM audit_log WHERE idempotency_key = ?",
            (key,),
        ).fetchone()
        if existing is not None:
            return _ok(
                {
                    "table": inp.table,
                    "where_clause": inp.where_clause,
                    "rows_deleted": int(existing["rows_deleted"]),
                    "idempotency_key": key,
                    "already_executed": True,
                }
            )

        # Перевірка ліміту MAX_DELETE_ROWS
        cnt_row = cur.execute(
            f"SELECT COUNT(*) AS cnt FROM {inp.table} WHERE {sql_where}",
            params,
        ).fetchone()
        target_count = int(cnt_row["cnt"]) if cnt_row else 0
        if target_count > MAX_DELETE_ROWS:
            return _err(
                f"Запит зачіпає {target_count} рядків, що перевищує ліміт MAX_DELETE_ROWS={MAX_DELETE_ROWS}.",
                hint="Уточни умову where_clause, щоб обмежити кількість рядків.",
            )

        # Одна атомарна транзакція: DELETE + запис у audit_log
        with conn:
            cur.execute(f"DELETE FROM {inp.table} WHERE {sql_where}", params)
            cur.execute(
                """
                INSERT INTO audit_log (idempotency_key, tool, where_clause, rows_deleted, ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    key,
                    "delete_records",
                    inp.where_clause,
                    target_count,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

        return _ok(
            {
                "table": inp.table,
                "where_clause": inp.where_clause,
                "rows_deleted": target_count,
                "idempotency_key": key,
                "already_executed": False,
            }
        )
    except sqlite3.Error as exc:
        return _err(f"Помилка видалення в БД: {exc}")
    finally:
        conn.close()


# --- FALLBACKS ---

def _fallback_detect_anomalies(args: dict[str, Any]) -> Optional[str]:
    """Автоматичний fallback: якщо zscore не спрацював (наприклад std==0), пробуємо iqr."""
    if args.get("method", "zscore") != "zscore":
        return None
    raw = execute_detect_anomalies(values=args.get("values", []), method="iqr")
    parsed = json.loads(raw)
    if parsed.get("status") == "ok":
        parsed["data"]["fallback_from"] = "zscore"
        parsed["data"]["fallback_to"] = "iqr"
        return json.dumps(parsed, ensure_ascii=False)
    return None


def _fallback_linear_forecast(args: dict[str, Any]) -> Optional[str]:
    """Автоматичний fallback: при виродженому ряді рахуємо ковзне середнє."""
    vals = args.get("values", [])
    periods = int(args.get("periods_ahead", 3))
    if not isinstance(vals, list) or len(vals) < 3 or not (1 <= periods <= 12):
        return None
    try:
        numeric = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    # Fallback лише для коректних вхідних даних: NaN/Infinity та хибні індекси — це помилка вводу, а не вироджений ряд
    skip = set(args.get("ignore_indices") or [])
    if not all(math.isfinite(v) for v in numeric) or any(not (0 <= i < len(numeric)) for i in skip):
        return None
    kept = [v for i, v in enumerate(numeric) if i not in skip]
    if len(kept) < 3:
        return None
    window = kept[-3:]
    avg = round(sum(window) / len(window), 2)
    return _ok(
        {
            "method": "moving_average",
            "fallback_from": "linear_ols",
            "fallback_to": "moving_average",
            "periods_ahead": periods,
            "forecast": [avg] * periods,
        }
    )


FALLBACKS: dict[str, Callable[[dict[str, Any]], Optional[str]]] = {
    "detect_anomalies": _fallback_detect_anomalies,
    "linear_forecast": _fallback_linear_forecast,
}


def run_tool_with_fallback(
    tool_fn: Callable[..., str],
    tool_name: str,
    args: dict[str, Any],
) -> tuple[str, bool]:
    """
    Викликає інструмент і, якщо він повернув status='error', пробує детермінований fallback.
    Повертає (json_рядок_результату, чи_спрацював_fallback).
    """
    raw = tool_fn(**args)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw, False

    if parsed.get("status") == "error" and tool_name in FALLBACKS:
        fb_result = FALLBACKS[tool_name](args)
        if fb_result is not None:
            logger.info("Спрацював автоматичний fallback для інструмента %s", tool_name)
            return fb_result, True

    return raw, False


def create_domain_tools(
    db_path: Path | str = DEFAULT_DB_PATH,
    deadline: Optional[Deadline] = None,
    include_risky: bool = False,
) -> list[StructuredTool]:
    """Створює список LangChain StructuredTool із прив'язаним db_path та опційним deadline."""
    tools: list[StructuredTool] = [
        StructuredTool.from_function(
            func=lambda table, columns=None, where_clause=None, aggregation=None: execute_run_query(
                db_path=db_path,
                table=table,
                columns=columns,
                where_clause=where_clause,
                aggregation=aggregation,
                deadline=deadline,
            ),
            name="run_query",
            description=(
                "Виконує безпечний read-only запит до таблиць БД ('sales_2025', 'sales_import_staging'). "
                "Для щомісячної виручки та місяця з найбільшим зростанням використовуй aggregation='group_by_month_mom'."
            ),
            args_schema=RunQueryInput,
        ),
        StructuredTool.from_function(
            func=execute_describe_stats,
            name="describe_stats",
            description=(
                "Обчислює описову статистику (count, sum, mean, median, std, min, max, Q1, Q3) для JSON-масиву чисел. "
                "std — стандартне відхилення генеральної сукупності (population, ділення на n)."
            ),
            args_schema=DescribeStatsInput,
        ),
        StructuredTool.from_function(
            func=execute_detect_anomalies,
            name="detect_anomalies",
            description="Шукає аномалії (викиди) у списку чисел методом 'zscore' (|z|>2.0) або 'iqr' (1.5*IQR).",
            args_schema=DetectAnomaliesInput,
        ),
        StructuredTool.from_function(
            func=execute_linear_forecast,
            name="linear_forecast",
            description=(
                "Будує лінійний прогноз (OLS) на 1..12 періодів уперед і повертає slope, intercept, R² та прогноз. "
                "Для прогнозу без аномалій передай ПОВНИЙ ряд values і індекси аномалій у ignore_indices "
                "(не видаляй місяці з values — це зсуває вісь часу)."
            ),
            args_schema=LinearForecastInput,
        ),
    ]

    if include_risky:
        tools.append(
            StructuredTool.from_function(
                func=lambda table, where_clause: execute_delete_records(
                    db_path=db_path,
                    table=table,
                    where_clause=where_clause,
                ),
                name="delete_records",
                description=(
                    "РИЗИКОВИЙ ІНСТРУМЕНТ (потребує підтвердження людини HITL): "
                    "видаляє рядки з таблиці за обов'язковою умовою where_clause."
                ),
                args_schema=DeleteRecordsInput,
            )
        )

    return tools