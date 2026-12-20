"""Спільні доменні константи й утиліти Task_002 (без залежностей від MCP, LLM чи фреймворків).

Модуль винесено окремо, щоб guardrails.py і оркестратори не імпортували mcp_server.py:
імпорт сервера створює FastMCP-об'єкт і зачіпає налаштування логування.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

# --- Дозволені значення аргументів (єдине джерело правди для сервера і guardrails) ---
DEFAULT_PERIOD = "2026-Q1"
VALID_PERIOD_RE = re.compile(r"^\d{4}-Q[1-4]$")
VALID_REGIONS = {"West", "Central", "All"}
VALID_METRICS = {"revenue", "orders", "avg_check", "conversion_rate"}
VALID_GROUP_BY = {"region", "month", "category"}
VALID_EXPORT_FORMATS = {"pdf", "html", "json", "csv"}
SAFE_REPORT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")

# --- Чутливі бізнес-поля: не повертаються інструментами й маскуються у виводі ---
SENSITIVE_BUSINESS_FIELDS: tuple[str, ...] = ("margin", "unit_cost")

# --- Метрики, які обов'язково мають бути у фінальному звіті демо-завдання ---
REQUIRED_REPORT_METRICS: tuple[str, ...] = ("revenue", "avg_check")


def canonical_json(data: Any) -> str:
    """Канонічне JSON-представлення (стабільний порядок ключів) для кешу та відбитків."""
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(payload: dict[str, Any], text: str = "") -> str:
    """Повний SHA-256 відбиток параметрів дії та тексту, який бачить оператор (HITL).

    Рахується ДО паузи, повертається оператором у resume і звіряється після неї.
    """
    body = canonical_json(payload) + "\n" + (text or "")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def report_name_for(period: str) -> str:
    """Безпечна назва звіту для періоду (наприклад, 2026-Q1 -> sales_dashboard_2026_q1)."""
    return f"sales_dashboard_{period.lower().replace('-', '_')}"