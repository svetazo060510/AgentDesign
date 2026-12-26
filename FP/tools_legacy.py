"""Доменні інструменти вступу до університетів.

Містить бізнес-логіку, Pydantic v2 схеми та уніфікований JSON-контракт
{status, data, error, hint}, який експортується через MCP-сервер і граф агентів.
Статичний каталог університетів, курси валют і словники аліасів завантажуються
з data/admissions_catalog.json.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Literal, TypedDict

import re

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CATALOG_PATH = PROJECT_ROOT / "data" / "admissions_catalog.json"

Currency = Literal["EUR", "USD", "UAH", "GBP", "PLN"]
REQUIRED_CURRENCIES: frozenset[str] = frozenset({"EUR", "USD", "UAH", "GBP", "PLN"})


class UniversityRecord(TypedDict):
    """Схема запису університету в каталозі."""

    id: str
    name: str
    aliases: list[str]
    country: str
    city: str
    degree_levels: list[str]
    fields: list[str]
    language: str
    tuition_eur_per_year: float
    living_cost_eur_per_year: float
    application_fee_eur: float
    min_gpa: float
    min_ielts: float
    deadline: str
    financial_proof_eur: float
    required_docs: list[str]
    scholarships_available: list[str]


class UniversitySchema(BaseModel):
    """Pydantic v2 валідація одного запису в data/admissions_catalog.json."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    country: str = Field(min_length=1)
    city: str = Field(min_length=1)
    degree_levels: list[str] = Field(min_length=1)
    fields: list[str] = Field(min_length=1)
    language: str = Field(min_length=1)
    tuition_eur_per_year: float = Field(ge=0.0)
    living_cost_eur_per_year: float = Field(ge=0.0)
    application_fee_eur: float = Field(ge=0.0)
    min_gpa: float = Field(ge=0.0, le=4.0)
    min_ielts: float = Field(ge=0.0, le=9.0)
    deadline: str = Field(min_length=1)
    financial_proof_eur: float = Field(ge=0.0)
    required_docs: list[str] = Field(default_factory=list)
    scholarships_available: list[str] = Field(default_factory=list)


class AdmissionsCatalogSchema(BaseModel):
    """Pydantic v2 валідація файлу каталогу data/admissions_catalog.json."""

    model_config = ConfigDict(extra="forbid")

    universities: list[UniversitySchema] = Field(min_length=1)
    fx_rates_from_eur: dict[Currency, float]
    country_aliases: dict[str, str]
    degree_aliases: dict[str, str]
    field_aliases: dict[str, str]

    @model_validator(mode="after")
    def _validate_catalog_integrity(self) -> AdmissionsCatalogSchema:
        seen_ids: set[str] = set()
        for uni in self.universities:
            if uni.id in seen_ids:
                raise ValueError(f"Дублікат id університету в каталозі: {uni.id!r}.")
            seen_ids.add(uni.id)

        missing_fx = REQUIRED_CURRENCIES - set(self.fx_rates_from_eur.keys())
        if missing_fx:
            raise ValueError(
                f"У fx_rates_from_eur відсутні обов'язкові валюти: {sorted(missing_fx)}."
            )
        for cur, rate in self.fx_rates_from_eur.items():
            if not math.isfinite(rate) or rate <= 0.0:
                raise ValueError(
                    f"Курс валюти {cur} має бути скінченним числом > 0, отримано {rate}."
                )
        return self


def load_catalog(path: Path = CATALOG_PATH) -> AdmissionsCatalogSchema:
    """Читає та валідує JSON-каталог університетів і довідників."""
    if not path.is_file():
        raise FileNotFoundError(f"Файл каталогу університетів не знайдено: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return AdmissionsCatalogSchema.model_validate(raw)


_CATALOG = load_catalog()

UNIVERSITIES_DB: list[UniversityRecord] = [
    uni.model_dump() for uni in _CATALOG.universities  # type: ignore[misc]
]
FX_RATES_FROM_EUR: dict[str, float] = dict(_CATALOG.fx_rates_from_eur)
COUNTRY_ALIASES: dict[str, str] = dict(_CATALOG.country_aliases)
DEGREE_ALIASES: dict[str, str] = dict(_CATALOG.degree_aliases)
FIELD_ALIASES: dict[str, str] = dict(_CATALOG.field_aliases)


# --- Спільні хелпери контракту та валідації ---
def _ok(data: dict[str, Any], hint: str | None = None) -> dict[str, Any]:
    return {"status": "ok", "data": data, "error": None, "hint": hint}


def _err(error: str, hint: str | None = None) -> dict[str, Any]:
    return {"status": "error", "data": None, "error": error, "hint": hint}


def _university_not_found(
    identifier: str, *, extra_hint: str = ""
) -> dict[str, Any]:
    available = ", ".join(u["id"] for u in UNIVERSITIES_DB)
    hint = f"Доступні id: {available}."
    if extra_hint:
        hint = f"{hint} {extra_hint}"
    return _err(
        f"Університет '{identifier}' не знайдено в каталозі.",
        hint=hint,
    )


def _require_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Перевіряє, що значення є скінченним числом (відсікає bool, NaN, Inf, -Inf)."""
    if isinstance(value, bool):
        raise ValueError(f"Поле '{field_name}' має бути числом, а не bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Поле '{field_name}' має бути числом.") from exc
    if not math.isfinite(num):
        raise ValueError(
            f"Поле '{field_name}' має бути скінченним числом (без NaN/Inf)."
        )
    if min_value is not None and num < min_value:
        raise ValueError(
            f"Поле '{field_name}' не може бути меншим за {min_value}."
        )
    if max_value is not None and num > max_value:
        raise ValueError(
            f"Поле '{field_name}' не може перевищувати {max_value}."
        )
    return num


def _require_finite_int(
    value: Any,
    field_name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Перевіряє скінченне ціле число (відсікає bool, float із дробом, NaN/Inf)."""
    if isinstance(value, bool):
        raise ValueError(
            f"Поле '{field_name}' має бути цілим числом, а не bool."
        )
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(
                f"Поле '{field_name}' має бути скінченним цілим числом."
            )
        num = int(value)
    else:
        try:
            num = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Поле '{field_name}' має бути цілим числом."
            ) from exc
    if min_value is not None and num < min_value:
        raise ValueError(
            f"Поле '{field_name}' не може бути меншим за {min_value}."
        )
    if max_value is not None and num > max_value:
        raise ValueError(
            f"Поле '{field_name}' не може перевищувати {max_value}."
        )
    return num


def _normalize_country(country: str | None) -> str | None:
    if not country or not country.strip():
        return None
    key = country.strip().lower()
    return COUNTRY_ALIASES.get(key, key)


def _normalize_degree(degree: str | None) -> str | None:
    if not degree or not degree.strip():
        return None
    key = degree.strip().lower()
    return DEGREE_ALIASES.get(key, key)


def _normalize_field(field_query: str | None) -> str | None:
    if not field_query or not field_query.strip():
        return None
    key = field_query.strip().lower().replace("’", "'").replace("ʼ", "'")
    return FIELD_ALIASES.get(key, key)


def _match_university(query: str) -> UniversityRecord | None:
    query = re.sub(r"^(?:tu|tum)\s+m(?:ü|ue|u)n(?:chen|ich)$", "tum", query)
    if not query:
        return None
    for uni in UNIVERSITIES_DB:
        if query == uni["id"] or query == uni["name"].lower():
            return copy.deepcopy(uni)
        if query in uni["aliases"]:
            return copy.deepcopy(uni)
    for uni in UNIVERSITIES_DB:
        if query in uni["name"].lower() or any(
            query in alias for alias in uni["aliases"]
        ):
            return copy.deepcopy(uni)
    return None


def find_university(identifier: str) -> UniversityRecord | None:
    """Шукає університет за id, точною назвою або частковим збігом аліасу."""
    if not isinstance(identifier, str):
        return None
    query = identifier.strip().lower()
    found = _match_university(query)
    if found is not None:
        return found
    cleaned = re.sub(r"\s*\([^)]*\)", "", query).strip()
    if cleaned and cleaned != query:
        return _match_university(cleaned)
    return None

def get_university_catalog() -> list[UniversityRecord]:
    """Повертає глибоку копію каталогу університетів для MCP resources і тестів."""
    return copy.deepcopy(UNIVERSITIES_DB)


def _format_validation_error(exc: ValidationError) -> str:
    parts = [err.get("msg", "Помилка валідації") for err in exc.errors()]
    return "; ".join(parts)


# --- Pydantic v2 схеми вхідних аргументів ---
class SearchUniversitiesInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    country: str | None = Field(
        default=None,
        description=(
            "Країна навчання (наприклад, Germany, Німеччина, Ukraine, Netherlands)."
        ),
    )
    degree_level: str | None = Field(
        default=None,
        description="Рівень освіти: bachelor / master (або бакалавр / магістр).",
    )
    field: str | None = Field(
        default=None,
        description=(
            "Напрям підготовки (наприклад, Computer Science, AI, Data Science)."
        ),
    )
    max_tuition_eur: float | None = Field(
        default=None,
        description="Максимальна річна вартість навчання в EUR.",
    )
    max_results: int = Field(
        default=5,
        description="Максимальна кількість результатів (1..10).",
    )

    @field_validator("max_tuition_eur", mode="before")
    @classmethod
    def _val_max_tuition(cls, v: Any) -> float | None:
        if v is None:
            return None
        return _require_finite_float(
            v, "max_tuition_eur", min_value=0.0, max_value=200_000.0
        )

    @field_validator("max_results", mode="before")
    @classmethod
    def _val_max_results(cls, v: Any) -> int:
        return _require_finite_int(v, "max_results", min_value=1, max_value=10)


class SearchKnowledgeInput(BaseModel):
    """Аргументи пошуку в базі знань (RAG)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=3,
        max_length=500,
        description="Пошуковий запит українською або англійською з ключовими термінами.",
    )
    top_k: int = Field(default=3, description="Кількість фрагментів (1..5).")

    @field_validator("top_k", mode="before")
    @classmethod
    def _val_top_k(cls, v: Any) -> int:
        return _require_finite_int(v, "top_k", min_value=1, max_value=5)


class GetAdmissionRequirementsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    university: str = Field(
        min_length=2,
        description=(
            "ID або назва університету (наприклад, 'tum', 'TU Delft', 'КПІ')."
        ),
    )


class CheckEligibilityInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    university: str = Field(
        min_length=2,
        description="ID або назва університету.",
    )
    gpa: float = Field(description="Середній бал абітурієнта за шкалою 0.0..4.0.")
    ielts: float = Field(description="Бал IELTS абітурієнта за шкалою 0.0..9.0.")
    annual_budget_eur: float | None = Field(
        default=None,
        description="Доступний річний бюджет (навчання + проживання) в EUR.",
    )

    @field_validator("gpa", mode="before")
    @classmethod
    def _val_gpa(cls, v: Any) -> float:
        return _require_finite_float(v, "gpa", min_value=0.0, max_value=4.0)

    @field_validator("ielts", mode="before")
    @classmethod
    def _val_ielts(cls, v: Any) -> float:
        return _require_finite_float(v, "ielts", min_value=0.0, max_value=9.0)

    @field_validator("annual_budget_eur", mode="before")
    @classmethod
    def _val_budget(cls, v: Any) -> float | None:
        if v is None:
            return None
        return _require_finite_float(
            v, "annual_budget_eur", min_value=0.0, max_value=500_000.0
        )


class EstimateTotalCostInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    university: str = Field(
        min_length=2,
        description="ID або назва університету.",
    )
    years: int = Field(
        default=2,
        description="Тривалість навчання у роках (1..6).",
    )
    scholarship_eur_per_year: float = Field(
        default=0.0,
        description="Фіксована річна стипендія в EUR.",
    )
    scholarship_tuition_pct: float = Field(
        default=0.0,
        description="Знижка на навчання у відсотках (0..100).",
    )
    currency: Currency = Field(
        default="EUR",
        description="Цільова валюта розрахунку (EUR, USD, UAH, GBP, PLN).",
    )

    @field_validator("years", mode="before")
    @classmethod
    def _val_years(cls, v: Any) -> int:
        return _require_finite_int(v, "years", min_value=1, max_value=6)

    @field_validator("scholarship_eur_per_year", mode="before")
    @classmethod
    def _val_scholarship_eur(cls, v: Any) -> float:
        return _require_finite_float(
            v, "scholarship_eur_per_year", min_value=0.0, max_value=200_000.0
        )

    @field_validator("scholarship_tuition_pct", mode="before")
    @classmethod
    def _val_scholarship_pct(cls, v: Any) -> float:
        return _require_finite_float(
            v, "scholarship_tuition_pct", min_value=0.0, max_value=100.0
        )

    @field_validator("currency", mode="before")
    @classmethod
    def _val_currency(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(
                "Валюта має бути рядком: EUR, USD, UAH, GBP або PLN."
            )
        return v.strip().upper()


# --- 4 доменні функції з уніфікованим JSON-контрактом ---
def search_universities(
    country: str | None = None,
    degree_level: str | None = None,
    field: str | None = None,
    max_tuition_eur: float | None = None,
    max_results: int = 5,
) -> dict[str, Any]:
    """Шукає університети за країною, рівнем освіти, спеціальністю та максимальним tuition."""
    try:
        params = SearchUniversitiesInput(
            country=country,
            degree_level=degree_level,
            field=field,
            max_tuition_eur=max_tuition_eur,
            max_results=max_results,
        )
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint=(
                "Перевір числові межі (max_tuition_eur >= 0, max_results 1..10) "
                "та відсутність NaN/Inf."
            ),
        )

    norm_country = _normalize_country(params.country)
    norm_degree = _normalize_degree(params.degree_level)
    norm_field = _normalize_field(params.field)

    matches: list[dict[str, Any]] = []
    for uni in UNIVERSITIES_DB:
        if norm_country and uni["country"].lower() != norm_country:
            continue
        if norm_degree and norm_degree not in uni["degree_levels"]:
            continue
        if norm_field and not any(
            norm_field in f.lower() for f in uni["fields"]
        ):
            continue
        if (
            params.max_tuition_eur is not None
            and uni["tuition_eur_per_year"] > params.max_tuition_eur
        ):
            continue
        matches.append(
            {
                "id": uni["id"],
                "name": uni["name"],
                "country": uni["country"],
                "city": uni["city"],
                "degree_levels": list(uni["degree_levels"]),
                "fields": list(uni["fields"]),
                "tuition_eur_per_year": uni["tuition_eur_per_year"],
                "min_gpa": uni["min_gpa"],
                "min_ielts": uni["min_ielts"],
                "deadline": uni["deadline"],
            }
        )

    matches.sort(key=lambda item: item["tuition_eur_per_year"])
    clipped = matches[: params.max_results]
    hint = (
        None
        if clipped
        else (
            "Нічого не знайдено за фільтрами — спробуй збільшити "
            "max_tuition_eur або прибрати один із фільтрів."
        )
    )
    return _ok(
        {
            "count": len(clipped),
            "total_matched": len(matches),
            "filters_applied": {
                "country": norm_country,
                "degree_level": norm_degree,
                "field": norm_field,
                "max_tuition_eur": params.max_tuition_eur,
            },
            "universities": clipped,
        },
        hint=hint,
    )


def get_admission_requirements(university: str) -> dict[str, Any]:
    """Повертає деталізовані вимоги до вступу для конкретного університету."""
    try:
        params = GetAdmissionRequirementsInput(university=university)
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint="Передай коректний id або назву університету (мінімум 2 символи).",
        )

    uni = find_university(params.university)
    if uni is None:
        return _university_not_found(
            params.university,
            extra_hint="Або спочатку виклич search_universities.",
        )

    return _ok(
        {
            "id": uni["id"],
            "name": uni["name"],
            "country": uni["country"],
            "city": uni["city"],
            "language": uni["language"],
            "degree_levels": list(uni["degree_levels"]),
            "fields": list(uni["fields"]),
            "min_gpa": uni["min_gpa"],
            "min_ielts": uni["min_ielts"],
            "tuition_eur_per_year": uni["tuition_eur_per_year"],
            "living_cost_eur_per_year": uni["living_cost_eur_per_year"],
            "application_fee_eur": uni["application_fee_eur"],
            "financial_proof_eur": uni["financial_proof_eur"],
            "deadline": uni["deadline"],
            "required_docs": list(uni["required_docs"]),
            "scholarships_available": list(uni["scholarships_available"]),
        }
    )


def check_eligibility(
    university: str,
    gpa: float,
    ielts: float,
    annual_budget_eur: float | None = None,
) -> dict[str, Any]:
    """Оцінює відповідність профілю абітурієнта вимогам обраного університету."""
    try:
        params = CheckEligibilityInput(
            university=university,
            gpa=gpa,
            ielts=ielts,
            annual_budget_eur=annual_budget_eur,
        )
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint=(
                "Перевір межі: gpa 0.0..4.0, ielts 0.0..9.0, "
                "annual_budget_eur >= 0 (без NaN/Inf)."
            ),
        )

    uni = find_university(params.university)
    if uni is None:
        return _university_not_found(params.university)

    gpa_ok = params.gpa >= uni["min_gpa"]
    ielts_ok = params.ielts >= uni["min_ielts"]
    required_annual_eur = round(
        uni["tuition_eur_per_year"] + uni["living_cost_eur_per_year"], 2
    )
    budget_ok: bool | None = None
    if params.annual_budget_eur is not None:
        budget_ok = params.annual_budget_eur >= required_annual_eur

    gaps: list[str] = []
    if not gpa_ok:
        gaps.append(
            f"GPA нижчий за мінімум на {round(uni['min_gpa'] - params.gpa, 2)} "
            f"(маєш {params.gpa}, потрібно >= {uni['min_gpa']})."
        )
    if not ielts_ok:
        gaps.append(
            f"IELTS нижчий за мінімум на {round(uni['min_ielts'] - params.ielts, 2)} "
            f"(маєш {params.ielts}, потрібно >= {uni['min_ielts']})."
        )
    if budget_ok is False and params.annual_budget_eur is not None:
        deficit = round(required_annual_eur - params.annual_budget_eur, 2)
        gaps.append(
            f"Річний бюджет менший на {deficit} EUR "
            f"(маєш {params.annual_budget_eur} EUR, "
            f"орієнтовно потрібно {required_annual_eur} EUR)."
        )

    academic_ok = gpa_ok and ielts_ok
    if academic_ok and (budget_ok is None or budget_ok):
        verdict = "eligible"
        eligible = True
    elif academic_ok and budget_ok is False:
        verdict = "academically_eligible_budget_gap"
        eligible = False
    else:
        verdict = "not_eligible"
        eligible = False

    hint = (
        "Можна розглянути стипендії: " + ", ".join(uni["scholarships_available"])
        if budget_ok is False and uni["scholarships_available"]
        else None
    )
    return _ok(
        {
            "university_id": uni["id"],
            "university_name": uni["name"],
            "eligible": eligible,
            "verdict": verdict,
            "checks": {
                "gpa": {
                    "applicant": params.gpa,
                    "required": uni["min_gpa"],
                    "passed": gpa_ok,
                },
                "ielts": {
                    "applicant": params.ielts,
                    "required": uni["min_ielts"],
                    "passed": ielts_ok,
                },
                "annual_budget_eur": {
                    "applicant": params.annual_budget_eur,
                    "estimated_required": required_annual_eur,
                    "passed": budget_ok,
                },
            },
            "gaps": gaps,
        },
        hint=hint,
    )


def estimate_total_cost(
    university: str,
    years: int = 2,
    scholarship_eur_per_year: float = 0.0,
    scholarship_tuition_pct: float = 0.0,
    currency: str = "EUR",
) -> dict[str, Any]:
    """Розраховує річні та повні витрати на навчання з урахуванням стипендій і валюти."""
    try:
        params = EstimateTotalCostInput.model_validate(
            {
                "university": university,
                "years": years,
                "scholarship_eur_per_year": scholarship_eur_per_year,
                "scholarship_tuition_pct": scholarship_tuition_pct,
                "currency": currency,
            }
        )
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint=(
                "Перевір параметри: years 1..6, scholarship_tuition_pct 0..100, "
                "currency у {EUR, USD, UAH, GBP, PLN}."
            ),
        )

    uni = find_university(params.university)
    if uni is None:
        return _university_not_found(params.university)

    base_tuition = uni["tuition_eur_per_year"]
    tuition_after_pct = base_tuition * (
        1.0 - params.scholarship_tuition_pct / 100.0
    )
    annual_gross_eur = tuition_after_pct + uni["living_cost_eur_per_year"]
    annual_net_eur = max(0.0, annual_gross_eur - params.scholarship_eur_per_year)
    total_net_eur = annual_net_eur * params.years + uni["application_fee_eur"]

    rate = FX_RATES_FROM_EUR[params.currency]
    return _ok(
        {
            "university_id": uni["id"],
            "university_name": uni["name"],
            "years": params.years,
            "currency": params.currency,
            "fx_rate_from_eur": rate,
            "fx_is_estimate": True,
            "breakdown_eur": {
                "base_tuition_per_year": round(base_tuition, 2),
                "tuition_after_discount_per_year": round(tuition_after_pct, 2),
                "living_cost_per_year": round(
                    uni["living_cost_eur_per_year"], 2
                ),
                "scholarship_eur_per_year": round(
                    params.scholarship_eur_per_year, 2
                ),
                "application_fee_one_time": round(uni["application_fee_eur"], 2),
                "annual_net_eur": round(annual_net_eur, 2),
                "total_net_eur": round(total_net_eur, 2),
            },
            "annual_net_converted": round(annual_net_eur * rate, 2),
            "total_net_converted": round(total_net_eur * rate, 2),
        }
    )

