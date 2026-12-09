"""Генерація детермінованої SQLite-бази analytics_data.db та еталонних значень GROUND_TRUTH."""

import logging
import sqlite3
import statistics
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("analytics_data.db")

# Схеми дозволених таблиць і колонок (перевикористовуються у schemas.py та tools.py)
TABLE_SCHEMAS: dict[str, tuple[str, ...]] = {
    "sales_2025": ("id", "month", "region", "category", "orders", "revenue"),
    "sales_import_staging": ("id", "month", "category", "revenue"),
}

MONTHS_2025: tuple[str, ...] = tuple(f"2025-{m:02d}" for m in range(1, 13))

# Щомісячна виручка (грн): плавне зростання + провал у липні + сплеск у листопаді
MONTHLY_REVENUE_TARGETS: dict[str, int] = {
    "2025-01": 106_000,
    "2025-02": 109_000,
    "2025-03": 112_000,
    "2025-04": 115_000,
    "2025-05": 118_000,
    "2025-06": 121_000,
    "2025-07": 24_000,   # Аномальний провал (збій постачань)
    "2025-08": 124_000,  # Ріст після провалу -> найбільший приріст
    "2025-09": 127_000,
    "2025-10": 130_000,
    "2025-11": 224_000,  # Аномальний сплеск (Black Friday)
    "2025-12": 134_000,
}

# Частки категорій (сума = 1.00) та регіонів (сума = 1.00) -> 4 * 2 = 8 рядків на місяць (96 за рік)
CATEGORY_WEIGHTS: dict[str, float] = {
    "Electronics": 0.40,
    "Home": 0.25,
    "Sports": 0.20,
    "Books": 0.15,
}
REGION_WEIGHTS: dict[str, float] = {
    "Kyiv": 0.60,
    "Lviv": 0.40,
}
# Середній чек по категорії (грн) для детермінованого розрахунку кількості замовлень
AVG_CHECK_BY_CATEGORY: dict[str, int] = {
    "Electronics": 1000,
    "Home": 500,
    "Sports": 400,
    "Books": 200,
}

# Тестові рядки для безпечної демонстрації HITL approve (окрема таблиця, не забруднює sales_2025)
STAGING_SEED_ROWS: tuple[tuple[str, str, float], ...] = (
    ("2025-12", "TEST_IMPORT", 999.0),
    ("2025-12", "TEST_IMPORT", 1500.0),
    ("2025-12", "TEST_IMPORT", 2500.0),
)


def _generate_sales_rows() -> list[tuple[str, str, str, int, float]]:
    """Формує рівно 96 детермінованих рядків для таблиці sales_2025."""
    rows: list[tuple[str, str, str, int, float]] = []
    for month in MONTHS_2025:
        month_total = MONTHLY_REVENUE_TARGETS[month]
        for region, r_weight in REGION_WEIGHTS.items():
            for category, c_weight in CATEGORY_WEIGHTS.items():
                revenue = round(month_total * r_weight * c_weight, 2)
                avg_check = AVG_CHECK_BY_CATEGORY[category]
                orders = max(1, int(round(revenue / avg_check)))
                rows.append((month, region, category, orders, revenue))
    return rows


def init_sales_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Створює таблиці sales_2025, sales_import_staging та audit_log і наповнює їх, якщо порожні."""
    path = Path(db_path)
    conn = sqlite3.connect(str(path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sales_2025 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                month TEXT NOT NULL,
                region TEXT NOT NULL,
                category TEXT NOT NULL,
                orders INTEGER NOT NULL,
                revenue REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sales_import_staging (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                month TEXT NOT NULL,
                category TEXT NOT NULL,
                revenue REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                idempotency_key TEXT UNIQUE NOT NULL,
                tool TEXT NOT NULL,
                where_clause TEXT NOT NULL,
                rows_deleted INTEGER NOT NULL,
                ts TEXT NOT NULL
            )
            """
        )

        # Заповнюємо лише якщо таблиці ще порожні (ідемпотентність)
        if cur.execute("SELECT COUNT(*) FROM sales_2025").fetchone()[0] == 0:
            cur.executemany(
                "INSERT INTO sales_2025 (month, region, category, orders, revenue) VALUES (?, ?, ?, ?, ?)",
                _generate_sales_rows(),
            )
        if cur.execute("SELECT COUNT(*) FROM sales_import_staging").fetchone()[0] == 0:
            cur.executemany(
                "INSERT INTO sales_import_staging (month, category, revenue) VALUES (?, ?, ?)",
                STAGING_SEED_ROWS,
            )
        conn.commit()
    finally:
        conn.close()

    logger.info("Ініціалізовано БД аналітики: %s", path)
    return path


def reset_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Повністю скидає таблиці до еталонного стану перед кожною демонстрацією."""
    path = Path(db_path)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("DROP TABLE IF EXISTS sales_2025")
        conn.execute("DROP TABLE IF EXISTS sales_import_staging")
        conn.execute("DROP TABLE IF EXISTS audit_log")
        conn.commit()
    finally:
        conn.close()
    return init_sales_db(path)


def _ols_forecast(
    values: list[float],
    periods_ahead: int = 3,
    ignore_indices: tuple[int, ...] | list[int] = (),
) -> list[float]:
    """
    OLS-прогноз для еталона. Точки з ignore_indices (0-based) виключаються з підгонки,
    але вісь часу зберігається: прогноз продовжується з періоду n + 1 повного ряду.
    (Просте видалення аномальних місяців зсунуло б вісь часу й викривило нахил.)
    """
    n = len(values)
    skip = set(ignore_indices)
    pts = [(i + 1, float(v)) for i, v in enumerate(values) if i not in skip]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
    intercept = y_mean - slope * x_mean
    return [round(intercept + slope * (n + k), 2) for k in range(1, periods_ahead + 1)]


def compute_ground_truth() -> dict[str, Any]:
    """Обчислює еталонні метрики для автоматичної оцінки відповідей (0–4) та тестів."""
    months = list(MONTHS_2025)
    vals = [float(MONTHLY_REVENUE_TARGETS[m]) for m in months]

    # MoM приріст (%)
    mom_changes: dict[str, float] = {}
    for i in range(1, len(vals)):
        pct = round((vals[i] - vals[i - 1]) / vals[i - 1] * 100.0, 2)
        mom_changes[months[i]] = pct
    top_mom_month = max(mom_changes, key=lambda m: mom_changes[m])

    # Аномалії Z-score (|z| > 2.0, population std)
    mean_v = statistics.mean(vals)
    std_v = statistics.pstdev(vals)
    anomalies_zscore = [m for m, v in zip(months, vals) if abs((v - mean_v) / std_v) > 2.0]

    # Аномалії IQR (1.5 * IQR)
    q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    anomalies_iqr = [m for m, v in zip(months, vals) if v < lo or v > hi]

    # Прогноз на Q1 2026: повний ряд і ряд без аномалій (з ЗБЕРЕЖЕННЯМ осі часу)
    anomaly_idx = [i for i, m in enumerate(months) if m in anomalies_iqr]

    return {
        "monthly_revenue": {m: float(MONTHLY_REVENUE_TARGETS[m]) for m in months},
        "total_revenue_2025": float(sum(vals)),
        "top_mom_month": top_mom_month,
        "top_mom_pct": mom_changes[top_mom_month],
        "anomalies_zscore": anomalies_zscore,
        "anomalies_iqr": anomalies_iqr,
        "forecast_q1_2026": _ols_forecast(vals, periods_ahead=3),
        "anomaly_indices": anomaly_idx,
        "forecast_q1_2026_cleaned": _ols_forecast(vals, periods_ahead=3, ignore_indices=anomaly_idx),
    }


GROUND_TRUTH: dict[str, Any] = compute_ground_truth()