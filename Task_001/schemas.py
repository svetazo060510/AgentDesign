"""Pydantic v2 схеми аргументів інструментів і безпечний парсер SQL-умов where_clause."""

import json
import math
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from data import TABLE_SCHEMAS

# Заборонені SQL-конструкції (коментарі та роздільник команд)
_FORBIDDEN_SQL_TOKENS: tuple[str, ...] = (";", "--", "/*", "*/")

# Регулярні вирази для розбору атомарної умови: "col OP val" та "col IN (value 1, value 2)"
_IN_CLAUSE_RE = re.compile(
    r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+IN\s*\((.+)\)\s*$",
    flags=re.IGNORECASE,
)
_COMP_CLAUSE_RE = re.compile(
    r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(=|!=|<=|>=|<|>)\s*(.+?)\s*$"
)
_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _ensure_finite(values: list[float], label: str) -> None:
    """Відхиляє NaN/Infinity: вони тихо ламають статистику, хоча проходять перевірку типу float."""
    for item in values:
        if not math.isfinite(item):
            raise ValueError(f"{label} містить нескінченне або нечислове значення: {item!r}.")


def _parse_literal(raw: str) -> str | int | float:
    """Парсить одне значення: рядок у лапках ('...' або \"...\") або число."""
    token = raw.strip()
    if not token:
        raise ValueError("Порожнє значення у where_clause.")

    if token[0] in ("'", '"'):
        quote = token[0]
        if len(token) < 2 or token[-1] != quote:
            raise ValueError(f"Незакриті лапки у значенні: {token}")
        inner = token[1:-1]
        if "'" in inner or '"' in inner:
            raise ValueError(f"Лапки всередині рядкового значення заборонені: {token}")
        return inner

    if _NUMBER_RE.match(token):
        return float(token) if "." in token else int(token)

    raise ValueError(
        f"Некоректне значення '{token}'. Рядки мають бути в лапках ('...'), числа — без лапок."
    )


def parse_where_clause(
    where_clause: str,
    allowed_columns: tuple[str, ...],
) -> tuple[str, list[Any]]:
    """
    Перетворює текстову умову у параметризований SQL ('col = ? AND ...') та список значень.
    Дозволені оператори: =, !=, <, <=, >, >=, IN; зв'язка лише AND (регістр не важливий).
    """
    text = where_clause.strip()
    if not text:
        raise ValueError("Умова where_clause не може бути порожньою.")

    for bad in _FORBIDDEN_SQL_TOKENS:
        if bad in text:
            raise ValueError(f"Заборонений SQL-символ '{bad}' у where_clause.")

    # Розбиваємо лише по AND (OR свідомо не підтримується для захисту від ін'єкцій)
    parts = re.split(r"\s+\bAND\b\s+", text, flags=re.IGNORECASE)
    sql_parts: list[str] = []
    params: list[Any] = []

    for part in parts:
        atom = part.strip()
        if not atom:
            raise ValueError("Порожній фрагмент умови після AND.")

        in_match = _IN_CLAUSE_RE.match(atom)
        if in_match:
            col, raw_items = in_match.group(1), in_match.group(2)
            if col not in allowed_columns:
                raise ValueError(
                    f"Невідома колонка '{col}'. Дозволені: {', '.join(allowed_columns)}."
                )
            items = [item.strip() for item in raw_items.split(",")]
            if not items or any(not it for it in items):
                raise ValueError("Порожній список значень в операторі IN.")
            parsed_items = [_parse_literal(it) for it in items]
            placeholders = ", ".join("?" for _ in parsed_items)
            sql_parts.append(f"{col} IN ({placeholders})")
            params.extend(parsed_items)
            continue

        comp_match = _COMP_CLAUSE_RE.match(atom)
        if comp_match:
            col, op, raw_val = comp_match.group(1), comp_match.group(2), comp_match.group(3)
            if col not in allowed_columns:
                raise ValueError(
                    f"Невідома колонка '{col}'. Дозволені: {', '.join(allowed_columns)}."
                )
            parsed_val = _parse_literal(raw_val)
            sql_parts.append(f"{col} {op} ?")
            params.append(parsed_val)
            continue

        raise ValueError(
            f"Непідтримуваний фрагмент умови: '{atom}'. Використовуй формат: колонка = 'значення' AND ..."
        )

    return " AND ".join(sql_parts), params


class RunQueryInput(BaseModel):
    """Схема аргументів для read-only запиту run_query."""

    table: str = Field(
        description="Назва таблиці (наприклад, 'sales_2025' або 'sales_import_staging')."
    )
    columns: list[str] = Field(
        default_factory=lambda: ["*"],
        description="Список колонок для вибірки або ['*'] для всіх колонок.",
    )
    where_clause: Optional[str] = Field(
        default=None,
        description="Необов'язкова умова фільтрації (лише AND, наприклад: \"month = '2025-07'\").",
    )
    aggregation: Optional[
        Literal["sum", "avg", "count", "min", "max", "group_by_month", "group_by_month_mom"]
    ] = Field(
        default=None,
        description=(
            "Агрегація: sum, avg, count, min, max, group_by_month або "
            "group_by_month_mom (щомісячна виручка + MoM % + масив values)."
        ),
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, v: str) -> str:
        name = v.strip()
        if name not in TABLE_SCHEMAS:
            raise ValueError(
                f"Невідома таблиця '{name}'. Дозволені: {', '.join(TABLE_SCHEMAS)}."
            )
        return name

    @model_validator(mode="after")
    def validate_columns_and_where(self) -> "RunQueryInput":
        allowed = TABLE_SCHEMAS[self.table]
        if not self.columns:
            raise ValueError("Список columns не може бути порожнім.")
        if self.columns != ["*"]:
            for col in self.columns:
                if col not in allowed:
                    raise ValueError(
                        f"Невідома колонка '{col}' для таблиці '{self.table}'. "
                        f"Дозволені: {', '.join(allowed)}."
                    )
        if self.where_clause is not None and self.where_clause.strip():
            parse_where_clause(self.where_clause, allowed)
        return self


class DescribeStatsInput(BaseModel):
    """Схема аргументів для описової статистики describe_stats."""

    data_json: str = Field(
        description="JSON-рядок із непорожнім масивом чисел, наприклад '[106000, 109000, 112000]'."
    )

    @field_validator("data_json")
    @classmethod
    def validate_data_json(cls, v: str) -> str:
        try:
            parsed = json.loads(v)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Некоректний JSON у data_json: {exc.msg}") from exc
        if not isinstance(parsed, list) or len(parsed) == 0:
            raise ValueError("data_json має бути непорожнім JSON-масивом чисел.")
        for item in parsed:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"Усі елементи data_json мають бути числами, отримано: {item!r}")
        _ensure_finite([float(x) for x in parsed], "data_json")
        return v


class DetectAnomaliesInput(BaseModel):
    """Схема аргументів для пошуку аномалій detect_anomalies."""

    values: list[float] = Field(
        description="Список числових значень (мінімум 4 точки) для перевірки на викиди."
    )
    method: Literal["zscore", "iqr"] = Field(
        default="zscore",
        description="Метод детекції аномалій: 'zscore' (|z| > 2.0) або 'iqr' (1.5 * IQR).",
    )

    @field_validator("values")
    @classmethod
    def validate_values(cls, v: list[float]) -> list[float]:
        if len(v) < 4:
            raise ValueError("Для пошуку аномалій потрібно щонайменше 4 числові значення.")
        _ensure_finite(v, "values")
        return v


class LinearForecastInput(BaseModel):
    """Схема аргументів для лінійного прогнозу linear_forecast."""

    values: list[float] = Field(
        description="Часовий ряд числових значень (мінімум 3 точки)."
    )
    periods_ahead: int = Field(
        default=3,
        ge=1,
        le=12,
        description="Кількість періодів для прогнозу вперед (від 1 до 12).",
    )
    ignore_indices: Optional[list[int]] = Field(
        default=None,
        description=(
            "Необов'язково: 0-based індекси точок-аномалій (з detect_anomalies), які треба виключити "
            "з підгонки. Передавай ПОВНИЙ ряд values та ці індекси — не видаляй точки з values, "
            "інакше зсунеться вісь часу й прогноз буде хибним."
        ),
    )

    @field_validator("values")
    @classmethod
    def validate_values(cls, v: list[float]) -> list[float]:
        if len(v) < 3:
            raise ValueError("Для лінійного прогнозу потрібно щонайменше 3 точки.")
        _ensure_finite(v, "values")
        return v

    @model_validator(mode="after")
    def validate_ignore_indices(self) -> "LinearForecastInput":
        if self.ignore_indices:
            unique = sorted(set(self.ignore_indices))
            if unique[0] < 0 or unique[-1] >= len(self.values):
                raise ValueError(
                    f"ignore_indices має бути в межах 0..{len(self.values) - 1}, отримано {unique}."
                )
            if len(self.values) - len(unique) < 3:
                raise ValueError("Після виключення аномалій має лишитися щонайменше 3 точки.")
            self.ignore_indices = unique
        return self


class DeleteRecordsInput(BaseModel):
    """Схема аргументів для ризикового HITL-інструмента delete_records."""

    table: str = Field(
        description="Назва таблиці для видалення записів ('sales_import_staging' або 'sales_2025')."
    )
    where_clause: str = Field(
        min_length=1,
        description="Обов'язкова умова WHERE (наприклад, \"category = 'TEST_IMPORT'\"). Порожній фільтр заборонено.",
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, v: str) -> str:
        name = v.strip()
        if name not in TABLE_SCHEMAS:
            raise ValueError(
                f"Невідома таблиця '{name}'. Дозволені: {', '.join(TABLE_SCHEMAS)}."
            )
        return name

    @model_validator(mode="after")
    def validate_where(self) -> "DeleteRecordsInput":
        allowed = TABLE_SCHEMAS[self.table]
        parse_where_clause(self.where_clause, allowed)
        return self


class SearchKnowledgeInput(BaseModel):
    """Схема аргументів для Agentic RAG-інструмента search_analytics_kb."""

    query: str = Field(
        min_length=2,
        description="Пошуковий запит українською або англійською до бази знань аналітика.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Скільки найбільш релевантних документів повернути (від 1 до 5).",
    )