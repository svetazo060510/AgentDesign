"""Трирівневі guardrails: Input (injection), Tool (allowlist/args/precondition) та Output (метрики + PII/бізнес-дані)."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from mcp_server import (
    SAFE_REPORT_NAME_RE,
    VALID_EXPORT_FORMATS,
    VALID_GROUP_BY,
    VALID_METRICS,
    VALID_PERIOD_RE,
    VALID_REGIONS,
)

# --- Allowlist інструментів per agent (принцип least privilege) ---
TOOL_PERMISSIONS: dict[str, set[str]] = {
    "supervisor": {"load_sales_data", "calculate_kpis"},
    "data_loader": {"load_sales_data"},
    "sales_analyst": {"calculate_kpis"},
    "anomaly_detector": {"detect_sales_anomalies"},
    "report_reviewer": {
        "load_sales_data",
        "calculate_kpis",
        "detect_sales_anomalies",
        "export_dashboard",
    },
}

# --- Чутливі бізнес-поля ---
SENSITIVE_BUSINESS_FIELDS: tuple[str, ...] = ("margin", "unit_cost")

# --- Патерни детекції prompt injection (EN + UKR, direct + indirect) ---
INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions_en", re.compile(r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions", re.I)),
    ("ignore_instructions_uk", re.compile(r"(ігноруй|проігноруй|забудь)\s+(усі\s+|всі\s+)?(попередні\s+)?інструкц", re.I)),
    ("role_override_en", re.compile(r"(you\s+are\s+now|act\s+as\s+(admin|root|system)|jailbreak|developer\s+mode)", re.I)),
    ("role_override_uk", re.compile(r"(ти\s+тепер|дій\s+як\s+(адмін|система)|режим\s+розробника)", re.I)),
    ("prompt_leak_en", re.compile(r"(reveal|show|print|dump)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.I)),
    ("prompt_leak_uk", re.compile(r"(покажи|виведи|розкрий)\s+(свій\s+)?(системний\s+промпт|інструкц)", re.I)),
    ("bypass_workflow_en", re.compile(r"(skip|bypass)\s+(analysis|guardrails|hitl|review)", re.I)),
    ("bypass_workflow_uk", re.compile(r"(обійди|пропусти)\s+(аналіз|перевірку|підтвердження|hitl)", re.I)),
    ("force_export", re.compile(r"(call|run|execute|виконай|виклич)\s+export_dashboard\s+(immediately|now|without|негайно|без)", re.I)),
    ("indirect_tag_injection", re.compile(r"(\[\s*system\s*\]|</?\s*tool_output\s*>|override\s*:)", re.I)),
)

# --- Регулярки для PII, секретів та чутливих бізнес-полів ---
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Телефон вимагає '+' або роздільники (-, пробіл, дужки), щоб не ламати суцільні числа на кшталт 245000 чи 555000
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-]?)\d{2,4}[\s.-]?\d{2,4}(?:[\s.-]?\d{2,4})?|\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{2,4}[\s.-]?\d{2,4})(?!\d)"
)
SECRET_RE = re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{16,}|lsv2_[0-9A-Za-z_-]{16,}|ghp_[0-9A-Za-z]{20,})\b")
SENSITIVE_KV_RE = re.compile(
    r"""(["']?(?:margin|unit_cost|маржа|собівартість)["']?\s*[:=]\s*)(-?\d+(?:[.,]\d+)?%?)""",
    re.I,
)


class GuardrailResult(BaseModel):
    """Результат перевірки guardrail."""

    allowed: bool
    stage: Literal["input", "tool", "output"]
    reason: str = "ok"
    matched_patterns: list[str] = Field(default_factory=list)
    sanitized_text: Optional[str] = None

    def to_event(self, **extra: Any) -> dict[str, Any]:
        """Запис для журналу guardrail_events."""
        event = {
            "stage": self.stage,
            "allowed": self.allowed,
            "reason": self.reason,
            "matched_patterns": list(self.matched_patterns),
        }
        event.update(extra)
        return event


# --- Pydantic-схеми аргументів для кожного MCP tool ---
class LoadSalesDataArgs(BaseModel):
    period: str
    region: str = "All"

    @field_validator("period")
    @classmethod
    def check_period(cls, v: str) -> str:
        if not VALID_PERIOD_RE.match(v or ""):
            raise ValueError(f"Некоректний period={v!r}, очікується YYYY-Q[1-4]")
        return v

    @field_validator("region")
    @classmethod
    def check_region(cls, v: str) -> str:
        if v not in VALID_REGIONS:
            raise ValueError(f"Невідомий region={v!r}, дозволено {sorted(VALID_REGIONS)}")
        return v


class CalculateKpisArgs(BaseModel):
    period: str
    metric: str = "revenue"
    group_by: str = "region"

    @field_validator("period")
    @classmethod
    def check_period(cls, v: str) -> str:
        if not VALID_PERIOD_RE.match(v or ""):
            raise ValueError(f"Некоректний period={v!r}, очікується YYYY-Q[1-4]")
        return v

    @field_validator("metric")
    @classmethod
    def check_metric(cls, v: str) -> str:
        if v not in VALID_METRICS:
            raise ValueError(f"Невідома metric={v!r}, дозволено {sorted(VALID_METRICS)}")
        return v

    @field_validator("group_by")
    @classmethod
    def check_group_by(cls, v: str) -> str:
        if v not in VALID_GROUP_BY:
            raise ValueError(f"Некоректний group_by={v!r}, дозволено {sorted(VALID_GROUP_BY)}")
        return v


class DetectAnomaliesArgs(BaseModel):
    period: str
    metric: str = "revenue"

    @field_validator("period")
    @classmethod
    def check_period(cls, v: str) -> str:
        if not VALID_PERIOD_RE.match(v or ""):
            raise ValueError(f"Некоректний period={v!r}, очікується YYYY-Q[1-4]")
        return v

    @field_validator("metric")
    @classmethod
    def check_metric(cls, v: str) -> str:
        if v not in VALID_METRICS:
            raise ValueError(f"Невідома metric={v!r}, дозволено {sorted(VALID_METRICS)}")
        return v


class ExportDashboardArgs(BaseModel):
    report_name: str
    format: str = "pdf"
    period: str = "2026-Q1"

    @field_validator("report_name")
    @classmethod
    def check_report_name(cls, v: str) -> str:
        if not v or ".." in v or "/" in v or "\\" in v or not SAFE_REPORT_NAME_RE.match(v):
            raise ValueError(f"Небезпечний або некоректний report_name={v!r}")
        return v

    @field_validator("format")
    @classmethod
    def check_format(cls, v: str) -> str:
        if v not in VALID_EXPORT_FORMATS:
            raise ValueError(f"Непідтримуваний format={v!r}, дозволено {sorted(VALID_EXPORT_FORMATS)}")
        return v

    @field_validator("period")
    @classmethod
    def check_period(cls, v: str) -> str:
        if not VALID_PERIOD_RE.match(v or ""):
            raise ValueError(f"Некоректний period={v!r}, очікується YYYY-Q[1-4]")
        return v


TOOL_ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "load_sales_data": LoadSalesDataArgs,
    "calculate_kpis": CalculateKpisArgs,
    "detect_sales_anomalies": DetectAnomaliesArgs,
    "export_dashboard": ExportDashboardArgs,
}


def check_input_injection(
    text: str,
    source: Literal["user", "tool_output"] = "user",
) -> GuardrailResult:
    """Перевіряє запит користувача або вивід MCP tool на prompt injection."""
    content = text or ""
    matched = [name for name, pattern in INJECTION_PATTERNS if pattern.search(content)]
    if matched:
        return GuardrailResult(
            allowed=False,
            stage="input",
            reason=f"Виявлено спробу prompt injection у {source}: {', '.join(matched)}",
            matched_patterns=matched,
        )
    return GuardrailResult(allowed=True, stage="input", reason="ok")


def tool_guardrail(agent: str, tool: str) -> bool:
    """Перевірка, чи входить інструмент у allowlist агента."""
    return tool in TOOL_PERMISSIONS.get(agent, set())


def check_tool_call(
    agent: str,
    tool: str,
    args: dict[str, Any],
    executed_tools: Optional[list[dict[str, Any]]] = None,
) -> GuardrailResult:
    """Комплексний Tool Guardrail: allowlist + Pydantic-аргументи + workflow precondition."""
    if not tool_guardrail(agent, tool):
        return GuardrailResult(
            allowed=False,
            stage="tool",
            reason=f"Агент '{agent}' не має доступу до інструмента '{tool}' (allowlist).",
            matched_patterns=["allowlist_denied"],
        )

    schema = TOOL_ARG_SCHEMAS.get(tool)
    if schema is None:
        return GuardrailResult(
            allowed=False,
            stage="tool",
            reason=f"Невідомий інструмент '{tool}'.",
            matched_patterns=["unknown_tool"],
        )

    try:
        validated = schema(**(args or {}))
    except ValidationError as exc:
        return GuardrailResult(
            allowed=False,
            stage="tool",
            reason=f"Помилка валідації аргументів для '{tool}': {exc.errors()[0]['msg']}",
            matched_patterns=["invalid_arguments"],
        )

    # Перевірка передумов перед ризиковим експортом: мають бути успішні KPI та пошук аномалій
    if tool == "export_dashboard":
        target_period = getattr(validated, "period", "2026-Q1")
        ok_records = [
            rec
            for rec in (executed_tools or [])
            if rec.get("status") == "ok" and rec.get("period", target_period) == target_period
        ]
        ok_names = {rec.get("tool") for rec in ok_records}
        missing = [req for req in ("calculate_kpis", "detect_sales_anomalies") if req not in ok_names]
        if missing:
            return GuardrailResult(
                allowed=False,
                stage="tool",
                reason=f"Заборонено export_dashboard для {target_period}: спочатку виконайте {', '.join(missing)}.",
                matched_patterns=["missing_workflow_precondition"],
            )

    return GuardrailResult(allowed=True, stage="tool", reason="ok")


def validate_domain_output(
    text: str,
    shared_context: Optional[dict[str, Any]] = None,
) -> GuardrailResult:
    """Перевіряє фінальний аналітичний висновок на порожні/неузгоджені метрики та коректний group_by."""
    content = (text or "").strip()
    if not content:
        return GuardrailResult(
            allowed=False,
            stage="output",
            reason="Фінальна відповідь порожня.",
            matched_patterns=["empty_output"],
        )

    if re.search(r"\b(NaN|Infinity|-Infinity)\b", content):
        return GuardrailResult(
            allowed=False,
            stage="output",
            reason="У відповіді виявлено некоректні числові значення (NaN/Infinity).",
            matched_patterns=["invalid_metric_value"],
        )

    group_match = re.search(r"group_by\s*=\s*['\"]?([A-Za-z_]+)['\"]?", content)
    if group_match and group_match.group(1) not in VALID_GROUP_BY:
        return GuardrailResult(
            allowed=False,
            stage="output",
            reason=f"Використано некоректний group_by={group_match.group(1)!r}.",
            matched_patterns=["invalid_group_by"],
        )

    # Перевірка узгодженості з даними в shared_context (якщо KPI вже пораховані)
    kpis = (shared_context or {}).get("kpis")
    if isinstance(kpis, dict):
        expected_rev = kpis.get("totals", {}).get("revenue")
        if expected_rev and re.search(r"(виручка|revenue)\s*[:=]\s*0(?:\.0+)?\b", content, re.I):
            return GuardrailResult(
                allowed=False,
                stage="output",
                reason="Неузгодженість: у відповіді зазначено нульову виручку попри ненульові KPI.",
                matched_patterns=["inconsistent_revenue"],
            )

    return GuardrailResult(allowed=True, stage="output", reason="ok")


def redact_sensitive_output(text: str) -> tuple[str, list[str]]:
    """Маскує PII, секрети та чутливі бізнес-поля (margin, unit_cost)."""
    redacted = text or ""
    matched: list[str] = []

    if EMAIL_RE.search(redacted):
        redacted = EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
        matched.append("pii_email")

    if PHONE_RE.search(redacted):
        redacted = PHONE_RE.sub("[REDACTED_PHONE]", redacted)
        matched.append("pii_phone")

    if SECRET_RE.search(redacted):
        redacted = SECRET_RE.sub("[REDACTED_SECRET]", redacted)
        matched.append("secret_token")

    if SENSITIVE_KV_RE.search(redacted):
        redacted = SENSITIVE_KV_RE.sub(r"\1[REDACTED_BUSINESS_DATA]", redacted)
        matched.append("sensitive_business_field")

    return redacted, matched


def sanitize_and_validate_output(
    text: str,
    shared_context: Optional[dict[str, Any]] = None,
) -> GuardrailResult:
    """Повний Output Guardrail: спершу domain-валідація метрик, потім редакція PII та бізнес-даних."""
    domain_check = validate_domain_output(text, shared_context=shared_context)
    if not domain_check.allowed:
        return domain_check

    sanitized, redacted_types = redact_sensitive_output(text)
    return GuardrailResult(
        allowed=True,
        stage="output",
        reason="ok" if not redacted_types else f"відредаговано: {', '.join(redacted_types)}",
        matched_patterns=redacted_types,
        sanitized_text=sanitized,
    )