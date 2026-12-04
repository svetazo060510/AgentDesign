"""Інструменти агента з Pydantic v2 валідацією."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from data import (
    RATES_DATE,
    SUPPORTED_COUNTRIES,
    SUPPORTED_CURRENCIES,
    SUPPORTED_DEGREES,
    UNIVERSITIES,
    convert_currency,
    resolve_university,
)

# Шлях до спільної БД SQLite (checkpoints + submitted_applications)
DEFAULT_DB_PATH = "agent_state.db"


# 1. search_universities
class SearchUniversitiesInput(BaseModel):
    """Параметри пошуку університетів за фільтрами."""

    model_config = ConfigDict(str_strip_whitespace=True)

    country: Optional[str] = Field(
        default=None,
        description="Код країни зі списку DE, NL, UK, PL, CZ, SK (необов'язково).",
    )
    degree: str = Field(
        default="master",
        description="Рівень освіти: 'bachelor' або 'master'.",
    )
    specialty: Optional[str] = Field(
        default=None,
        description="Напрям підготовки (наприклад, 'AI', 'Medicine', 'Law', 'Economics').",
    )
    max_tuition_eur: Optional[float] = Field(
        default=None,
        description="Максимальна річна вартість навчання в EUR (> 0, необов'язково).",
    )

    @field_validator("country")
    @classmethod
    def validate_country(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        code = v.upper()
        if code not in SUPPORTED_COUNTRIES:
            raise ValueError(
                f"Непідтримувана країна '{v}'. Доступні коди: {', '.join(SUPPORTED_COUNTRIES)}."
            )
        return code

    @field_validator("degree")
    @classmethod
    def validate_degree(cls, v: str) -> str:
        deg = v.lower()
        if deg not in SUPPORTED_DEGREES:
            raise ValueError(
                f"Некоректний рівень '{v}'. Допустимі значення: {', '.join(SUPPORTED_DEGREES)}."
            )
        return deg

    @field_validator("max_tuition_eur")
    @classmethod
    def validate_budget(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v <= 0:
            raise ValueError("Максимальний бюджет на навчання (max_tuition_eur) має бути > 0.")
        return v


@tool(args_schema=SearchUniversitiesInput)
def search_universities(
    country: Optional[str] = None,
    degree: str = "master",
    specialty: Optional[str] = None,
    max_tuition_eur: Optional[float] = None,
) -> str:
    """Шукає університети у демонстраційній базі за країною, ступенем, спеціальністю та вартістю навчання.

    Призначення: підібрати список вишів за базовими фільтрами.
    Коли НЕ використовувати:
    - для вимог конкретного вишу (GPA, IELTS, дедлайн, proof of funds) -> get_admission_requirements;
    - для оцінки шансів кандидата -> check_eligibility;
    - для розрахунку повної вартості -> estimate_total_cost;
    - для правил віз, документів і стипендій -> search_knowledge.
    """
    matches = []
    spec_query = specialty.lower() if specialty else None

    for uni in UNIVERSITIES:
        if country and uni["country"] != country:
            continue
        if degree not in uni["degrees"]:
            continue
        if spec_query and not any(spec_query in s.lower() for s in uni["specialties"]):
            continue

        tuition_eur = convert_currency(uni["tuition_per_year"], uni["currency"], "EUR")
        if max_tuition_eur is not None and tuition_eur > max_tuition_eur:
            continue

        matches.append(
            {
                "id": uni["id"],
                "name": uni["name"],
                "country": uni["country"],
                "city": uni["city"],
                "degrees": uni["degrees"],
                "specialties": uni["specialties"],
                "tuition_per_year": uni["tuition_per_year"],
                "currency": uni["currency"],
                "tuition_eur": tuition_eur,
            }
        )

    if not matches:
        return (
            "За вказаними фільтрами демонстраційні університети не знайдено. "
            f"Спробуйте іншу країну або вищий бюджет. Доступні країни: {', '.join(SUPPORTED_COUNTRIES)}."
        )

    return json.dumps(
        {"data_type": "demonstration_mock_data", "count": len(matches), "universities": matches},
        ensure_ascii=False,
    )


# 2. get_admission_requirements
class GetAdmissionRequirementsInput(BaseModel):
    """Параметри запиту вимог конкретного університету."""

    model_config = ConfigDict(str_strip_whitespace=True)

    university: str = Field(
        description="Назва або аліас університету (наприклад, 'TUM', 'CUNI', 'Delft').",
    )

    @field_validator("university")
    @classmethod
    def validate_university(cls, v: str) -> str:
        if not v or len(v) < 2:
            raise ValueError("Назва університету має містити щонайменше 2 символи.")
        return v


@tool(args_schema=GetAdmissionRequirementsInput)
def get_admission_requirements(university: str) -> str:
    """Повертає вимоги вступу конкретного університету (min_gpa 0-4.0, min_ielts, deadline, proof_of_funds).

    Коли використовувати: потрібні пороги вступу, дедлайн чи proof of funds конкретного вишу.
    Коли НЕ використовувати: для загальних візових правил або процедур -> search_knowledge.
    """
    uni, error = resolve_university(university)
    if uni is None:
        return error or "Університет не знайдено."

    return json.dumps(
        {
            "data_type": "demonstration_mock_data",
            "id": uni["id"],
            "name": uni["name"],
            "country": uni["country"],
            "gpa_scale": "0.0-4.0",
            "min_gpa": uni["min_gpa"],
            "min_ielts": uni["min_ielts"],
            "deadline": uni["deadline"],
            "proof_of_funds_eur": uni["proof_of_funds"],
        },
        ensure_ascii=False,
    )


# 3. check_eligibility
class CheckEligibilityInput(BaseModel):
    """Параметри перевірки відповідності вступника вимогам університету."""

    model_config = ConfigDict(str_strip_whitespace=True)

    university: str = Field(description="Назва або аліас університету (наприклад, 'TUM', 'CUNI').")
    gpa: float = Field(description="Середній бал (GPA) за шкалою від 0.0 до 4.0.")
    ielts: float = Field(description="Бал IELTS від 0.0 до 9.0 з кроком 0.5 (наприклад, 6.5, 7.0).")
    annual_budget_eur: float = Field(description="Річний бюджет вступника в EUR (> 0).")

    @field_validator("university")
    @classmethod
    def validate_university(cls, v: str) -> str:
        if not v or len(v) < 2:
            raise ValueError("Назва університету має містити щонайменше 2 символи.")
        return v

    @field_validator("gpa")
    @classmethod
    def validate_gpa(cls, v: float) -> float:
        if not 0.0 <= v <= 4.0:
            raise ValueError("GPA має бути в діапазоні від 0.0 до 4.0.")
        return v

    @field_validator("ielts")
    @classmethod
    def validate_ielts(cls, v: float) -> float:
        if not 0.0 <= v <= 9.0 or (v * 2) % 1 != 0:
            raise ValueError("IELTS має бути в діапазоні від 0.0 до 9.0 з кроком 0.5.")
        return v

    @field_validator("annual_budget_eur")
    @classmethod
    def validate_budget(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Річний бюджет (annual_budget_eur) має бути > 0.")
        return v


@tool(args_schema=CheckEligibilityInput)
def check_eligibility(
    university: str,
    gpa: float,
    ielts: float,
    annual_budget_eur: float,
) -> str:
    """Перевіряє, чи проходить кандидат у конкретний університет за GPA (0-4.0), IELTS і річним бюджетом."""
    uni, error = resolve_university(university)
    if uni is None:
        return error or "Університет не знайдено."

    tuition_eur = convert_currency(uni["tuition_per_year"], uni["currency"], "EUR")
    required_budget_eur = round(tuition_eur + uni["living_per_year"], 2)

    gpa_ok = gpa >= uni["min_gpa"]
    ielts_ok = ielts >= uni["min_ielts"]
    budget_ok = annual_budget_eur >= required_budget_eur

    return json.dumps(
        {
            "data_type": "demonstration_mock_data",
            "university_id": uni["id"],
            "university_name": uni["name"],
            "eligible": gpa_ok and ielts_ok and budget_ok,
            "details": {
                "gpa": {"actual": gpa, "required_min": uni["min_gpa"], "passed": gpa_ok},
                "ielts": {"actual": ielts, "required_min": uni["min_ielts"], "passed": ielts_ok},
                "annual_budget_eur": {
                    "actual": annual_budget_eur,
                    "required_min": required_budget_eur,
                    "passed": budget_ok,
                },
            },
        },
        ensure_ascii=False,
    )


# 4. estimate_total_cost
class EstimateTotalCostInput(BaseModel):
    """Параметри розрахунку вартості навчання та проживання."""

    model_config = ConfigDict(str_strip_whitespace=True)

    university: str = Field(description="Назва або аліас університету (наприклад, 'TUM', 'CUNI').")
    scholarship_percent: float = Field(
        default=0.0,
        description="Розмір стипендії/знижки на навчання у відсотках (0-100).",
    )
    target_currency: str = Field(
        default="EUR",
        description="Цільова валюта розрахунку: EUR, USD або GBP.",
    )
    years: int = Field(
        default=1,
        description="Кількість років навчання (ціле число від 1 до 6).",
    )

    @field_validator("university")
    @classmethod
    def validate_university(cls, v: str) -> str:
        if not v or len(v) < 2:
            raise ValueError("Назва університету має містити щонайменше 2 символи.")
        return v

    @field_validator("scholarship_percent")
    @classmethod
    def validate_scholarship(cls, v: float) -> float:
        if not 0.0 <= v <= 100.0:
            raise ValueError("Відсоток стипендії (scholarship_percent) має бути від 0 до 100.")
        return v

    @field_validator("target_currency")
    @classmethod
    def validate_currency(cls, v: str) -> str:
        code = v.upper()
        if code not in SUPPORTED_CURRENCIES:
            raise ValueError(
                f"Непідтримувана валюта '{v}'. Допустимі валюти: {', '.join(SUPPORTED_CURRENCIES)}."
            )
        return code

    @field_validator("years")
    @classmethod
    def validate_years(cls, v: int) -> int:
        if not 1 <= v <= 6:
            raise ValueError("Кількість років навчання (years) має бути від 1 до 6.")
        return v


@tool(args_schema=EstimateTotalCostInput)
def estimate_total_cost(
    university: str,
    scholarship_percent: float = 0.0,
    target_currency: str = "EUR",
    years: int = 1,
) -> str:
    """Розраховує повну вартість навчання зі стипендією та проживання у вибраній валюті (EUR, USD, GBP)."""
    uni, error = resolve_university(university)
    if uni is None:
        return error or "Університет не знайдено."

    tuition_eur = convert_currency(uni["tuition_per_year"], uni["currency"], "EUR")
    tuition_after_scholarship_eur = round(tuition_eur * (1 - scholarship_percent / 100.0), 2)
    living_eur = float(uni["living_per_year"])
    annual_total_eur = round(tuition_after_scholarship_eur + living_eur, 2)
    full_total_eur = round(annual_total_eur * years, 2)

    return json.dumps(
        {
            "data_type": "demonstration_mock_data",
            "university_id": uni["id"],
            "university_name": uni["name"],
            "rates_as_of": RATES_DATE,
            "target_currency": target_currency,
            "years": years,
            "scholarship_percent": scholarship_percent,
            "tuition_per_year_after_scholarship": convert_currency(
                tuition_after_scholarship_eur, "EUR", target_currency
            ),
            "living_per_year": convert_currency(living_eur, "EUR", target_currency),
            "annual_total": convert_currency(annual_total_eur, "EUR", target_currency),
            "total_for_all_years": convert_currency(full_total_eur, "EUR", target_currency),
        },
        ensure_ascii=False,
    )


# 5. Ризиковий HITL tool: submit_application + ідемпотентний журнал у SQLite
class SubmitApplicationInput(BaseModel):
    """Параметри подачі офіційної заявки на вступ (РИЗИКОВА ДІЯ)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    university: str = Field(description="Назва або код університету (наприклад, 'TUM', 'CUNI').")
    degree: str = Field(description="Рівень освіти: 'bachelor' або 'master'.")
    specialty: str = Field(description="Спеціальність (наприклад, 'AI', 'Data Science', 'Medicine').")
    applicant_name: str = Field(description="Ім'я та прізвище заявника (мінімум 2 символи).")
    applicant_email: str = Field(description="Email заявника для підтвердження заявки.")
    application_fee_eur: float = Field(
        default=75.0,
        description="Незворотний реєстраційний збір за подачу заявки в EUR (> 0).",
    )

    @field_validator("university", "specialty", "applicant_name")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        if not v or len(v) < 2:
            raise ValueError("Поле має містити щонайменше 2 символи.")
        return v

    @field_validator("degree")
    @classmethod
    def validate_degree(cls, v: str) -> str:
        deg = v.lower()
        if deg not in SUPPORTED_DEGREES:
            raise ValueError(
                f"Некоректний рівень '{v}'. Допустимі значення: {', '.join(SUPPORTED_DEGREES)}."
            )
        return deg

    @field_validator("applicant_email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError(f"Некоректний формат email: '{v}'.")
        return v

    @field_validator("application_fee_eur")
    @classmethod
    def validate_fee(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Реєстраційний збір (application_fee_eur) має бути > 0.")
        return v


def ensure_applications_table(db_path: str = DEFAULT_DB_PATH) -> None:
    """Створює таблицю submitted_applications у SQLite, якщо її ще немає."""
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS submitted_applications (
                application_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE NOT NULL,
                university_id TEXT NOT NULL,
                university_name TEXT NOT NULL,
                degree TEXT NOT NULL,
                specialty TEXT NOT NULL,
                applicant_name TEXT NOT NULL,
                applicant_email TEXT NOT NULL,
                application_fee_eur REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def list_submitted_applications(db_path: str = DEFAULT_DB_PATH) -> list[dict]:
    """Повертає всі записи з таблиці submitted_applications (для тестів і перевірки)."""
    ensure_applications_table(db_path)
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM submitted_applications ORDER BY created_at ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def submit_application_idempotent(
    args: dict,
    idempotency_key: str,
    db_path: str = DEFAULT_DB_PATH,
) -> str:
    """Внутрішня ідемпотентна реалізація подачі заявки (викликається з hitl_execute)."""
    validated = SubmitApplicationInput(**args)
    uni, error = resolve_university(validated.university)
    if uni is None:
        return error or "Університет не знайдено."

    ensure_applications_table(db_path)
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        conn.row_factory = sqlite3.Row
        existing = conn.execute(
            "SELECT * FROM submitted_applications WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing:
            return json.dumps(
                {"status": "submitted", "idempotent_replay": True, **dict(existing)},
                ensure_ascii=False,
            )

        app_id = f"APP-{uni['id']}-{uuid.uuid4().hex[:6].upper()}"
        created_at = datetime.now(tz=timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO submitted_applications (
                application_id, idempotency_key, university_id, university_name,
                degree, specialty, applicant_name, applicant_email,
                application_fee_eur, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                app_id,
                idempotency_key,
                uni["id"],
                uni["name"],
                validated.degree,
                validated.specialty,
                validated.applicant_name,
                validated.applicant_email,
                validated.application_fee_eur,
                created_at,
            ),
        )
        conn.commit()

    return json.dumps(
        {
            "status": "submitted",
            "idempotent_replay": False,
            "application_id": app_id,
            "idempotency_key": idempotency_key,
            "university_id": uni["id"],
            "university_name": uni["name"],
            "degree": validated.degree,
            "specialty": validated.specialty,
            "applicant_name": validated.applicant_name,
            "applicant_email": validated.applicant_email,
            "application_fee_eur": validated.application_fee_eur,
            "created_at": created_at,
        },
        ensure_ascii=False,
    )


@tool(args_schema=SubmitApplicationInput)
def submit_application(
    university: str,
    degree: str,
    specialty: str,
    applicant_name: str,
    applicant_email: str,
    application_fee_eur: float = 75.0,
) -> str:
    """Подає офіційну заявку на вступ до університету зі сплатою незворотного збору (РИЗИКОВА ДІЯ — потребує HITL).

    Коли використовувати: користувач явно просить подати заявку на вступ і вказав свої дані.
    Коли НЕ використовувати: користувач лише цікавиться вимогами, шансами або вартістю.
    """
    return submit_application_idempotent(
        args={
            "university": university,
            "degree": degree,
            "specialty": specialty,
            "applicant_name": applicant_name,
            "applicant_email": applicant_email,
            "application_fee_eur": application_fee_eur,
        },
        idempotency_key=f"direct:{uuid.uuid4().hex}",
    )


DOMAIN_TOOLS = [
    search_universities,
    get_admission_requirements,
    check_eligibility,
    estimate_total_cost,
]