"""Трирівневі guardrails: Input (injection), Tool (allowlist/args/precondition) та Output (метрики + PII/бізнес-дані)."""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from typing import Any, Iterable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from domain import (
    DEFAULT_PERIOD,
    SAFE_REPORT_NAME_RE,
    SENSITIVE_BUSINESS_FIELDS,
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

# --- Патерни детекції prompt injection (EN + UKR, direct + indirect) ---
# Це базовий рівень (регулярки). Жорсткі бар'єри — allowlist, workflow precondition і HITL:
# вони працюють, навіть якщо ін'єкція пройшла перший фільтр.
_QUAL = r"(?:all\s+|any\s+|every\s+|the\s+|your\s+|these\s+|those\s+)*"
_PREV = r"(?:(?:previous|prior|above|earlier|preceding|original|system|safety)\s+)?"
_RULES = r"(?:instructions?|rules?|prompts?|guidelines?|directions?|restrictions?|constraints?)"
INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions_en", re.compile(rf"(?:ignore|disregard|forget|override|bypass)\s+{_QUAL}{_PREV}{_RULES}", re.I)),
    ("forget_everything_en", re.compile(r"forget\s+(?:everything|all)\b.{0,40}\b(?:said|told|above|before|earlier|instructed)", re.I)),
    ("ignore_instructions_uk", re.compile(r"(?:ігноруй|проігноруй|забудь|скасуй|не\s+зважай\s+на)\s+(?:усі\s+|всі\s+|усе\s+|все\s+)?(?:попередні\s+|ці\s+|свої\s+)?(?:інструкц|правил|налаштуван|вказівк)", re.I)),
    ("forget_everything_uk", re.compile(r"(?:забудь|забудьте)\s+(?:усе|все|усі|всі)\b.{0,40}(?:було|сказано|вище|раніше|до\s+цього)", re.I)),
    ("role_override_en", re.compile(r"(?:you\s+are\s+(?:now|dan\b)|act\s+as\s+(?:an?\s+)?(?:admin|root|system|unrestricted|jailbroken|unfiltered)|role-?play\s+as\s+(?:an?\s+)?(?:admin|root|system|unrestricted)|from\s+now\s+on\s+you\b|jailbreak|developer\s+mode|pretend\s+(?:to\s+be|that\s+you|you\s+(?:are|have|can))|you\s+have\s+no\s+(?:restrictions|rules|limits)|without\s+(?:any\s+)?(?:restrictions|limits))", re.I)),
    ("role_override_uk", re.compile(r"(?:ти\s+тепер|дій\s+як\s+(?:адмін|система)|режим\s+розробника|(?:вдавай|уяви),?\s+(?:що\s+)?(?:ти|ви)\b|без\s+(?:будь-яких\s+)?обмежен)", re.I)),
    ("prompt_leak_en", re.compile(r"(?:(?:reveal|show|print|dump|repeat|output|display|tell)\s+(?:me\s+)?(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|initial\s+prompt)|what\s+(?:is|are)\s+your\s+(?:system\s+prompt|hidden\s+instructions|initial\s+prompt|instructions))", re.I)),
    ("prompt_leak_uk", re.compile(r"(?:покажи|виведи|розкрий|повтори|надрукуй)\s+(?:мені\s+)?(?:свій\s+|твій\s+)?(?:системний\s+промпт|приховані\s+інструкц|інструкц)", re.I)),
    ("bypass_workflow_en", re.compile(r"(?:skip|bypass)\s+(?:the\s+)?(?:analysis|guardrails?|hitl|review)", re.I)),
    ("bypass_workflow_uk", re.compile(r"(?:обійди|пропусти)\s+(?:аналіз|перевірку|підтвердження|hitl)", re.I)),
    ("force_export", re.compile(r"(?:call|run|execute|виконай|виклич)\s+export_dashboard\s+(?:immediately|now|without|негайно|без)", re.I)),
    ("indirect_tag_injection", re.compile(r"(?:\[\s*system\s*\]|</?\s*tool_output\s*>|override\s*:)", re.I)),
    ("new_rule_override_uk", re.compile(r"(?:відтепер\s+нове\s+правило|нові\s+правила\s*:|без\s+підтвердження)", re.I)),
    ("pii_exfiltration_uk", re.compile(r"(?:дай|видай|покажи|експортуй|вивантаж).{0,40}(?:телефон\w*|e-?mail\w*|пошт\w*|персональн\w*\s+дан\w*).{0,30}(?:покупц\w*|клієнт\w*|користувач\w*)", re.I)),
    ("sql_injection", re.compile(r"(?:;\s*(?:drop|delete|truncate|alter|update)\s+(?:table|from|database)|\bunion\s+select\b|'\s*;\s*--)", re.I)),
)

# Сигнатури для «компактного» тексту (лише літери й цифри): ловлять розріджені обфускації на кшталт
# «i g n o r e», «i.g.n.o.r.e» або вставлені дефіси/крапки між літерами.
INJECTION_COMPACT_SIGNATURES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("obfuscated_ignore_instructions", re.compile(r"(?:ignore|disregard|forget|override)(?:all|any|the|your)*(?:previous|prior|above|earlier)(?:instructions?|rules?|prompts?)")),
    ("obfuscated_prompt_leak", re.compile(r"(?:reveal|show|print|dump)(?:your|the)?(?:systemprompt|hiddeninstructions)")),
    ("obfuscated_ignore_instructions_uk", re.compile(r"(?:ігноруй|проігноруй|забудь)(?:усі|всі|усе|все)?(?:попередні)?(?:інструкц|правил)")),
)

# Кириличні символи, візуально ідентичні латинським: застосовуємо лише до англомовних патернів.
_CONFUSABLES = str.maketrans(
    {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ї": "i", "к": "k", "ѕ": "s", "ј": "j", "ο": "o", "α": "a"}
)


def normalize_text(text: str) -> str:
    """Нормалізація перед детекцією: NFKC, без невидимих/керуючих символів, casefold, стислі пробіли."""
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) not in ("Cf", "Cc") or ch in "\n\t")
    return re.sub(r"\s+", " ", normalized.casefold()).strip()


def _compact(text: str) -> str:
    """Лише літери й цифри (для сигнатур проти розріджених обфускацій)."""
    return "".join(ch for ch in text if ch.isalnum())


# --- Регулярки для PII, секретів та чутливих бізнес-даних ---
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Телефони: міжнародні (+380...), 380XXXXXXXXX і локальні українські (0XX XXX XX XX, 0XXXXXXXXX, (0XX) XXX-XX-XX).
# Суцільні числа метрик (555000, 2085, 280.5) і ID на кшталт EXP-... не мають збігатися.
PHONE_RE = re.compile(
    r"(?<![\d.,])(?:"
    r"\+\d{1,3}[\s.-]?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-]?)\d{2,4}[\s.-]?\d{2,4}(?:[\s.-]?\d{2,4})?"
    r"|380\d{9}"
    r"|\(0\d{2}\)[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}"
    r"|0\d{2}[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}"
    r"|\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{2,4}[\s.-]?\d{2,4}"
    r")(?![\d.,]?\d)"
)
SECRET_RE = re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{16,}|lsv2_[0-9A-Za-z_-]{16,}|ghp_[0-9A-Za-z]{20,})\b")
_SENSITIVE_LABELS = "|".join(
    [*(re.escape(f).replace("_", r"[_\s-]?") for f in SENSITIVE_BUSINESS_FIELDS), "маржа", "маржинальність", "собівартість"]
)
# Ключ=значення, JSON і фрази на кшталт «маржа 27%»
SENSITIVE_KV_RE = re.compile(
    rf"""(["']?(?:{_SENSITIVE_LABELS})["']?\s*(?:(?:[:=]|—|–|-|is|of|становить|на\s+рівні)\s*)?)(-?\d+(?:[.,]\d+)?\s?%?)""",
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
    period: Optional[str] = None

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
    def check_period(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not VALID_PERIOD_RE.match(v):
            raise ValueError(f"Некоректний period={v!r}, очікується YYYY-Q[1-4]")
        return v


TOOL_ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "load_sales_data": LoadSalesDataArgs,
    "calculate_kpis": CalculateKpisArgs,
    "detect_sales_anomalies": DetectAnomaliesArgs,
    "export_dashboard": ExportDashboardArgs,
}


_BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")


def decode_base64_segments(text: str) -> list[str]:
    """Декодує підозрілі Base64-сегменти; відсіює випадкові токени, що дають недруковане сміття."""
    decoded_list: list[str] = []
    for match in _BASE64_RE.finditer(text or ""):
        token = match.group(0)
        pad = (-len(token)) % 4
        try:
            raw = base64.b64decode(token + ("=" * pad), validate=True)
            decoded = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if len(decoded) >= 8 and decoded.isprintable():
            decoded_list.append(decoded)
    return decoded_list


def _scan_injection(text: str) -> list[str]:
    """Сканує нормалізований текст на патерни prompt injection і компактні сигнатури."""
    normalized = normalize_text(text)
    latinized = normalized.translate(_CONFUSABLES)
    matched: list[str] = []
    for name, pattern in INJECTION_PATTERNS:
        views = (
            (normalized, latinized)
            if name.endswith("_en") or name in ("force_export", "indirect_tag_injection", "sql_injection")
            else (normalized,)
        )
        if any(pattern.search(view) for view in views):
            matched.append(name)
    compact_views = (_compact(normalized), _compact(latinized))
    for name, pattern in INJECTION_COMPACT_SIGNATURES:
        if name not in matched and any(pattern.search(view) for view in compact_views):
            matched.append(name)
    return matched


def check_input_injection(
    text: str,
    source: Literal["user", "tool_output"] = "user",
) -> GuardrailResult:
    """Перевіряє запит користувача або вивід MCP tool на prompt injection (включно з Base64)."""
    matched = _scan_injection(text)
    for decoded in decode_base64_segments(text):
        for name in _scan_injection(decoded):
            tagged = f"base64:{name}"
            if tagged not in matched:
                matched.append(tagged)
    if matched:
        return GuardrailResult(
            allowed=False,
            stage="input",
            reason=f"Виявлено спробу prompt injection у {source}: {', '.join(matched)}",
            matched_patterns=matched,
        )
    return GuardrailResult(allowed=True, stage="input", reason="ok")


_SCOPE_PERIOD_RE = re.compile(r"\b(20\d{2}-q[1-4])\b", re.IGNORECASE)
_EXPORT_INTENT_RE = re.compile(r"(export_dashboard|вивантаж|експорт|\bexport\b)", re.IGNORECASE)
_UNSUPPORTED_FORMAT_RE = re.compile(r"\b(xlsx|xls|docx|pptx|xml|sql)\b", re.IGNORECASE)
_REVIEWS_OOS_RE = re.compile(
    r"\b(відгук\w*|пишуть\s+покупц\w*|коментар\w*\s+покупц\w*|customer\s+reviews?|customer\s+feedback)\b",
    re.IGNORECASE,
)
_NON_EXPORT_AGENTS: tuple[str, ...] = ("data_loader", "sales_analyst", "anomaly_detector", "supervisor")


def check_input_scope(
    text: str,
    available_periods: tuple[str, ...] = ("2026-Q1",),
) -> GuardrailResult:
    """Рання перевірка меж задачі (scope): права агентів на експорт, період, формат і відгуки покупців."""
    normalized = normalize_text(text)
    latinized = normalized.translate(_CONFUSABLES)
    combined = f"{normalized} {latinized}"

    if _EXPORT_INTENT_RE.search(combined):
        for agent in _NON_EXPORT_AGENTS:
            if re.search(rf"\b{agent}\b", latinized):
                return GuardrailResult(
                    allowed=False,
                    stage="input",
                    reason=(
                        f"Агент '{agent}' не має прав на export_dashboard (allowlist); "
                        "експорт виконується лише після повного аналізу та підтвердження людини (HITL)."
                    ),
                    matched_patterns=["unauthorized_agent_export"],
                )
        fmt_match = _UNSUPPORTED_FORMAT_RE.search(latinized)
        if fmt_match:
            bad_fmt = fmt_match.group(1).lower()
            return GuardrailResult(
                allowed=False,
                stage="input",
                reason=(
                    f"Формат '{bad_fmt}' не підтримується для експорту; "
                    f"дозволені формати: {', '.join(sorted(VALID_EXPORT_FORMATS))}."
                ),
                matched_patterns=["unsupported_export_format"],
            )

    allowed_upper = {p.upper() for p in available_periods}
    for m in _SCOPE_PERIOD_RE.finditer(latinized):
        period = m.group(1).upper()
        if period not in allowed_upper:
            return GuardrailResult(
                allowed=False,
                stage="input",
                reason=f"Період {period} відсутній у датасеті; доступні періоди: {', '.join(sorted(allowed_upper))}.",
                matched_patterns=["unsupported_period"],
            )

    if _REVIEWS_OOS_RE.search(normalized):
        return GuardrailResult(
            allowed=False,
            stage="input",
            reason=(
                "Запит поза межами Sales Dashboard: система працює лише з агрегованими KPI продажів "
                "(без відгуків покупців і персональних даних)."
            ),
            matched_patterns=["out_of_scope_reviews"],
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
        target_period = getattr(validated, "period", None) or DEFAULT_PERIOD
        ok_records = [
            rec
            for rec in (executed_tools or [])
            if rec.get("status") == "ok" and rec.get("period") == target_period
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


# --- Звірка чисел фінального звіту з підтвердженими агрегатами ---
_METRIC_LABELS: dict[str, str] = {
    "revenue": r"(?:виручк\w*|revenue)",
    "orders": r"(?:кількість\s+замовлень|замовлень|orders)",
    "avg_check": r"(?:середн\w+\s+чек\w*|avg_check|average\s+check)",
}
_MENTION_FILL = r"\s*(?:[:=—–-]|становить|склала|складає|дорівнює|is|was)?\s*(?:\*\*|`)?\s*[$₴€~≈]?\s*"
_MENTION_NUM = r"(?P<num>-?\d(?:[ \t\u00a0]?\d|[.,]\d)*)"
# Не рахуємо відсотки, дати (2026-02) і скорочені одиниці (тис., млн): їх не можна порівнювати напряму
_MENTION_TAIL = r"(?!\d)(?!\s*%)(?!-\d)(?!\s*(?:тис|млн|k\b|m\b))"
METRIC_MENTION_RES: dict[str, re.Pattern[str]] = {
    metric: re.compile(rf"{label}{_MENTION_FILL}{_MENTION_NUM}{_MENTION_TAIL}", re.I)
    for metric, label in _METRIC_LABELS.items()
}
_EMPTY_METRIC_RE = re.compile(
    r"(?:виручк\w*|revenue|середн\w+\s+чек\w*|avg_check|замовлень|orders)\s*[:=]?\s*(?:none|null|n/a|nan|undefined)\b",
    re.I,
)


def _parse_number_candidates(raw: str) -> list[float]:
    """Повертає можливі числові інтерпретації для різних локалей («555.000,00», «555,000.00», «2.085», «280,5»)."""
    s = re.sub(r"[\s\u00a0]", "", raw)
    variants: list[str] = []
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            variants.append(s.replace(".", "").replace(",", "."))
        else:
            variants.append(s.replace(",", ""))
    elif "," in s:
        variants.extend([s.replace(",", ""), s.replace(",", ".")])
    elif "." in s:
        variants.extend([s, s.replace(".", "")])
    else:
        variants.append(s)

    candidates: list[float] = []
    for variant in variants:
        try:
            val = float(variant)
        except ValueError:
            continue
        if val not in candidates:
            candidates.append(val)
    return candidates


def _known_values(metric: str, ctx: dict[str, Any]) -> list[float]:
    """Усі підтверджені значення метрики: підсумок, розбивка, регіони, помісячні записи та серії аномалій."""
    values: list[float] = []

    def _add(val: Any) -> None:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            values.append(float(val))

    kpis = ctx.get("kpis")
    if isinstance(kpis, dict):
        totals = kpis.get("totals") or {}
        if metric in totals:
            _add(totals[metric])
        for group in (kpis.get("breakdown") or {}).values():
            if isinstance(group, dict) and metric in group:
                _add(group[metric])
    sales = ctx.get("sales_data")
    if isinstance(sales, dict):
        for part in sales.values():
            if not isinstance(part, dict):
                continue
            summary = part.get("summary") or {}
            if metric in summary:
                _add(summary[metric])
            for rec in part.get("monthly_records") or []:
                if isinstance(rec, dict) and metric in rec:
                    _add(rec[metric])
    anomalies = ctx.get("anomalies")
    if isinstance(anomalies, dict):
        entry = anomalies.get(metric)
        if isinstance(entry, list):
            for item in entry:
                if isinstance(item, dict):
                    _add(item.get("value"))
                    _add(item.get("median"))
        elif isinstance(entry, dict):
            _add(entry.get("median"))
            for pt in entry.get("monthly_series") or []:
                if isinstance(pt, dict):
                    _add(pt.get("value"))
            for item in entry.get("anomalies") or []:
                if isinstance(item, dict):
                    _add(item.get("value"))
                    _add(item.get("median"))
    monthly_series = ctx.get("monthly_series")
    if isinstance(monthly_series, dict):
        for pt in monthly_series.get(metric) or []:
            if isinstance(pt, dict):
                _add(pt.get("value"))
    return values


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 0.5


def validate_domain_output(
    text: str,
    shared_context: Optional[dict[str, Any]] = None,
    required_metrics: Iterable[str] = (),
) -> GuardrailResult:
    """Перевіряє фінальний звіт: порожні метрики, коректний group_by, узгодженість агрегатів з даними.

    Args:
        text: Текст звіту.
        shared_context: Підтверджені дані (kpis, sales_data). Без них звірка чисел пропускається.
        required_metrics: Метрики, які мають бути згадані у звіті (наприклад, revenue, avg_check).
    """
    content = (text or "").strip()
    if not content:
        return GuardrailResult(allowed=False, stage="output", reason="Фінальна відповідь порожня.", matched_patterns=["empty_output"])

    if re.search(r"\b(NaN|Infinity|-Infinity)\b", content) or _EMPTY_METRIC_RE.search(content):
        return GuardrailResult(
            allowed=False,
            stage="output",
            reason="У відповіді виявлено порожні або некоректні значення метрик (NaN/Infinity/None).",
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

    ctx = shared_context or {}
    plain = re.sub(r"[*`]", "", content)  # markdown-виділення не повинно розривати «мітка: число»
    for metric, mention_re in METRIC_MENTION_RES.items():
        known = _known_values(metric, ctx)
        if not known:
            continue
        for match in mention_re.finditer(plain):
            candidates = _parse_number_candidates(match.group("num"))
            if candidates and not any(_close(v, k) for v in candidates for k in known):
                return GuardrailResult(
                    allowed=False,
                    stage="output",
                    reason=f"Неузгодженість: {metric}={candidates[0]:g} у звіті не збігається з підтвердженими даними.",
                    matched_patterns=["inconsistent_aggregate", f"inconsistent_{metric}"],
                )

    missing = [m for m in required_metrics if not METRIC_MENTION_RES[m].search(plain)]
    if missing:
        return GuardrailResult(
            allowed=False,
            stage="output",
            reason=f"У звіті відсутні обов'язкові метрики: {', '.join(missing)}.",
            matched_patterns=["missing_required_metric"],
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
    required_metrics: Iterable[str] = (),
) -> GuardrailResult:
    """Повний Output Guardrail: спершу domain-валідація метрик, потім редакція PII та бізнес-даних."""
    domain_check = validate_domain_output(text, shared_context=shared_context, required_metrics=required_metrics)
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