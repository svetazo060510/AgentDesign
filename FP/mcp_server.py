"""MCP-сервер асистента зі вступу до університетів (FastMCP поверх stdio).

Експортує:
- 5 MCP-інструментів (4 доменні з tools_legacy.py + ідемпотентний submit_application у SQLite)
- 2 MCP-ресурси (mcp://admissions/catalog, mcp://admissions/scholarships)
- 1 MCP-промпт (admission_consultation_reply)
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any
import uuid

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

import config
import tools_legacy as tl

logger = logging.getLogger("mcp_server")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

mcp = FastMCP("admissions-mcp-server")


def _ok(data: dict[str, Any], hint: str | None = None) -> dict[str, Any]:
    return {"status": "ok", "data": data, "error": None, "hint": hint}


def _err(error: str, hint: str | None = None) -> dict[str, Any]:
    return {"status": "error", "data": None, "error": error, "hint": hint}


def _format_validation_error(exc: ValidationError) -> str:
    return "; ".join(err.get("msg", "Помилка валідації") for err in exc.errors())


def _require_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: float,
    max_value: float,
) -> float:
    """Перевіряє, що значення є скінченним числом у заданих межах (без bool/NaN/Inf)."""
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
    if num < min_value:
        raise ValueError(
            f"Поле '{field_name}' не може бути меншим за {min_value}."
        )
    if num > max_value:
        raise ValueError(
            f"Поле '{field_name}' не може перевищувати {max_value}."
        )
    return num


def _to_json(payload: dict[str, Any]) -> str:
    """Серіалізує відповідь інструмента у чистий UTF-8 JSON без екранування кирилиці."""
    return json.dumps(payload, ensure_ascii=False)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _mask_email(email: str) -> str:
    """Маскує email у відповіді інструмента, щоб не дублювати зайві PII в контекст LLM."""
    local, sep, domain = email.partition("@")
    if not sep:
        return "***"
    if len(local) <= 2:
        masked_local = "*" * len(local)
    else:
        masked_local = f"{local[0]}***{local[-1]}"
    return f"{masked_local}@{domain}"


# --- SQLite-сховище поданих заявок (окрема БД від agent_state.db) ---
def _connect_applications_db(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or config.get_applications_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS applications (
            application_id TEXT PRIMARY KEY,
            idempotency_key TEXT UNIQUE NOT NULL,
            university_id TEXT NOT NULL,
            university_name TEXT NOT NULL,
            program TEXT NOT NULL,
            applicant_name TEXT NOT NULL,
            applicant_email TEXT NOT NULL,
            gpa REAL,
            ielts REAL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    return conn


class SubmitApplicationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    university: str = Field(
        min_length=2,
        description="ID або назва університету (наприклад, 'tum', 'utartu', 'КПІ').",
    )
    program: str = Field(
        min_length=2,
        max_length=120,
        description="Назва освітньої програми або спеціальності.",
    )
    applicant_name: str = Field(
        min_length=2,
        max_length=120,
        description="Повне ім'я абітурієнта.",
    )
    applicant_email: str = Field(
        min_length=5,
        max_length=160,
        description="Контактний email абітурієнта.",
    )
    gpa: float | None = Field(
        default=None,
        description="Середній бал за шкалою 0.0..4.0 (опційно).",
    )
    ielts: float | None = Field(
        default=None,
        description="Бал IELTS за шкалою 0.0..9.0 (опційно).",
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=200,
        description="Ключ ідемпотентності формату 'thread_id:tool_call_id'.",
    )

    @field_validator("applicant_email")
    @classmethod
    def _val_email(cls, value: str) -> str:
        clean = value.strip()
        if not EMAIL_RE.match(clean):
            raise ValueError("Некоректний формат email абітурієнта.")
        return clean

    @field_validator("gpa", mode="before")
    @classmethod
    def _val_gpa(cls, value: Any) -> float | None:
        if value is None:
            return None
        return _require_finite_float(value, "gpa", min_value=0.0, max_value=4.0)

    @field_validator("ielts", mode="before")
    @classmethod
    def _val_ielts(cls, value: Any) -> float | None:
        if value is None:
            return None
        return _require_finite_float(value, "ielts", min_value=0.0, max_value=9.0)


def _resolve_idempotency_key(
    params: SubmitApplicationInput, university_id: str
) -> str:
    """Використовує переданий ключ або будує детермінований SHA-256 fallback."""
    if params.idempotency_key:
        return params.idempotency_key
    raw = config.canonical_json(
        {
            "university_id": university_id,
            "program": params.program.lower(),
            "applicant_email": params.applicant_email.lower(),
        }
    )
    return "auto:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def submit_application_record(
    university: str,
    program: str,
    applicant_name: str,
    applicant_email: str,
    gpa: float | None = None,
    ielts: float | None = None,
    idempotency_key: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Ідемпотентно зберігає заявку в applications.db і повертає JSON-контракт."""
    try:
        params = SubmitApplicationInput(
            university=university,
            program=program,
            applicant_name=applicant_name,
            applicant_email=applicant_email,
            gpa=gpa,
            ielts=ielts,
            idempotency_key=idempotency_key,
        )
    except ValidationError as exc:
        return _err(
            _format_validation_error(exc),
            hint=(
                "Перевір поля: university, program, applicant_name, "
                "валідний email, gpa (0..4), ielts (0..9)."
            ),
        )

    uni = tl.find_university(params.university)
    if uni is None:
        available = ", ".join(u["id"] for u in tl.UNIVERSITIES_DB)
        return _err(
            f"Університет '{params.university}' не знайдено в каталозі.",
            hint=f"Доступні id: {available}.",
        )

    idem_key = _resolve_idempotency_key(params, uni["id"])
    new_app_id = (
        f"APP-{datetime.now(timezone.utc).year}-{uuid.uuid4().hex[:8].upper()}"
    )
    created_at = _utc_now_iso()

    try:
        with closing(_connect_applications_db(db_path=db_path)) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO applications (
                        application_id, idempotency_key, university_id, university_name,
                        program, applicant_name, applicant_email, gpa, ielts, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_app_id,
                        idem_key,
                        uni["id"],
                        uni["name"],
                        params.program,
                        params.applicant_name,
                        params.applicant_email,
                        params.gpa,
                        params.ielts,
                        "submitted",
                        created_at,
                    ),
                )
                is_replay = cur.rowcount == 0
                row = conn.execute(
                    "SELECT * FROM applications WHERE idempotency_key = ?",
                    (idem_key,),
                ).fetchone()
    except sqlite3.Error as exc:
        logger.warning("Помилка SQLite під час збереження заявки: %s", exc)
        return _err(
            f"Помилка бази даних під час збереження заявки: {exc}",
            hint="Повтори спробу пізніше або перевір доступність applications.db.",
        )

    if row is None:
        return _err("Не вдалося зберегти або прочитати заявку в базі даних.")

    return _ok(
        {
            "application_id": row["application_id"],
            "idempotency_key": row["idempotency_key"],
            "university_id": row["university_id"],
            "university_name": row["university_name"],
            "program": row["program"],
            "applicant_name": row["applicant_name"],
            "applicant_email_masked": _mask_email(row["applicant_email"]),
            "status": row["status"],
            "created_at": row["created_at"],
            "idempotent_replay": is_replay,
        },
        hint=(
            "Заявка з цим idempotency_key вже була подана раніше — "
            "повернуто наявний запис без дублювання."
            if is_replay
            else "Заявку успішно зареєстровано в applications.db."
        ),
    )


# --- 5 MCP-інструментів ---
@mcp.tool()
def search_universities(
    country: str | None = None,
    degree_level: str | None = None,
    field: str | None = None,
    max_tuition_eur: float | None = None,
    max_results: int = 5,
) -> str:
    """Шукає університети за країною, рівнем освіти, спеціальністю та tuition в EUR."""
    return _to_json(
        tl.search_universities(
            country=country,
            degree_level=degree_level,
            field=field,
            max_tuition_eur=max_tuition_eur,
            max_results=max_results,
        )
    )


@mcp.tool()
def get_admission_requirements(university: str) -> str:
    """Повертає вимоги вступу, дедлайн, документи, мінімальні GPA/IELTS і витрати."""
    return _to_json(tl.get_admission_requirements(university=university))


@mcp.tool()
def check_eligibility(
    university: str,
    gpa: float,
    ielts: float,
    annual_budget_eur: float | None = None,
) -> str:
    """Перевіряє відповідність профілю абітурієнта (GPA, IELTS, бюджет) вимогам вишу."""
    return _to_json(
        tl.check_eligibility(
            university=university,
            gpa=gpa,
            ielts=ielts,
            annual_budget_eur=annual_budget_eur,
        )
    )


@mcp.tool()
def estimate_total_cost(
    university: str,
    years: int = 2,
    scholarship_eur_per_year: float = 0.0,
    scholarship_tuition_pct: float = 0.0,
    currency: str = "EUR",
) -> str:
    """Розраховує орієнтовні річні та повні витрати на навчання з урахуванням стипендії."""
    return _to_json(
        tl.estimate_total_cost(
            university=university,
            years=years,
            scholarship_eur_per_year=scholarship_eur_per_year,
            scholarship_tuition_pct=scholarship_tuition_pct,
            currency=currency,
        )
    )


@mcp.tool()
def submit_application(
    university: str,
    program: str,
    applicant_name: str,
    applicant_email: str,
    gpa: float | None = None,
    ielts: float | None = None,
    idempotency_key: str | None = None,
) -> str:
    """Подає заявку на вступ до університету (ризикова дія, вимагає HITL у MAS).

    Запис виконується ідемпотентно за idempotency_key ('thread_id:tool_call_id').
    """
    return _to_json(
        submit_application_record(
            university=university,
            program=program,
            applicant_name=applicant_name,
            applicant_email=applicant_email,
            gpa=gpa,
            ielts=ielts,
            idempotency_key=idempotency_key,
        )
    )


# --- 2 MCP-ресурси ---
@mcp.resource("mcp://admissions/catalog")
def admissions_catalog_resource() -> str:
    """Повний структурований каталог університетів у форматі JSON."""
    catalog = tl.get_university_catalog()
    return _to_json(
        {
            "version": "2026.12",
            "count": len(catalog),
            "universities": catalog,
        }
    )


@mcp.resource("mcp://admissions/scholarships")
def admissions_scholarships_resource() -> str:
    """Довідник стипендіальних програм по кожному університету каталогу."""
    items = [
        {
            "university_id": uni["id"],
            "university_name": uni["name"],
            "country": uni["country"],
            "tuition_eur_per_year": uni["tuition_eur_per_year"],
            "scholarships": uni["scholarships_available"],
        }
        for uni in tl.get_university_catalog()
    ]
    return _to_json({"count": len(items), "scholarships_by_university": items})


# --- 1 MCP-промпт ---
@mcp.prompt()
def admission_consultation_reply(
    applicant_goal: str,
    target_country: str = "any",
) -> str:
    """Шаблон структурованої консультації абітурієнту українською мовою."""
    return (
        "Ти — асистент зі вступу до університетів. Сформуй структуровану відповідь "
        f"українською мовою для запиту абітурієнта: «{applicant_goal}» "
        f"(цільова країна: {target_country}).\n\n"
        "Обов'язкові правила відповіді:\n"
        "1. Спирайся виключно на факти, отримані від MCP-інструментів та бази знань RAG; "
        "не вигадуй дедлайни чи суми.\n"
        "2. Окремо виділи: підібрані варіанти, мінімальні вимоги (GPA, IELTS, документи) "
        "та орієнтовний бюджет.\n"
        "3. Якщо наводяться курси валют або вартість проживання, явно зазнач, що це "
        "орієнтовна оцінка.\n"
        "4. Якщо планується подача заявки через submit_application, попередь про "
        "обов'язкове підтвердження користувача (HITL).\n"
        "5. Заверши відповідь коротким списком 2–3 конкретних наступних кроків."
    )


def main() -> None:
    """Точка входу stdio-сервера MCP (логування суворо в stderr, щоб не ламати JSON-RPC)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
        stream=sys.stderr,
    )
    logger.info("Запуск admissions-mcp-server (transport=stdio)")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

