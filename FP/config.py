"""Конфігурація: перемикач OpenRouter/Gemini, fallback, бюджет запиту, осциляції та ретраї."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Literal, TypeVar

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent

Provider = Literal["openrouter", "gemini"]

# --- Налаштування провайдерів, моделей і ланцюжка резервування ---
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "google/gemini-3.5-flash-lite"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LANGSMITH_PROJECT = "hw3-mas-admissions"
OPENROUTER_REFERER = "https://github.com/svetazo060510/AgentDesign/tree/finalProject/FP"
OPENROUTER_TITLE = "Admissions MAS Assistant"

OPENROUTER_FALLBACK_MODELS: tuple[str, ...] = (
    DEFAULT_OPENROUTER_MODEL,
    "google/gemini-3.8-flash",
)
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    DEFAULT_GEMINI_MODEL,
    "gemini-3.8-flash",
)

# Орієнтовні тарифи (USD за 1M токенів, оцінка станом на 2026-12)
PRICING_AS_OF = "2026-12"
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "google/gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "google/gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
}
DEFAULT_PRICING_USD_PER_1M: dict[str, float] = {"input": 0.30, "output": 2.50}

# --- Ліміти: на агента (steps/timeout), на запит (бюджет), на кеш ---
AGENT_MAX_STEPS: int = 8
RAG_MAX_STEPS: int = 3  # кроки ReAct-циклу RAG-агента (пошук -> оцінка -> відповідь)
AGENT_TIMEOUT_SEC: float = 90.0
PLANNER_MAX_REPLANS: int = 2
PLANNER_MAX_TOTAL_STEPS: int = 8

REQUEST_MAX_LLM_CALLS: int = 20
REQUEST_MAX_TOKENS: int = 80_000
REQUEST_MAX_ACTIVE_SEC: float = 180.0
REQUEST_MAX_COST_USD: float = 0.25

LLM_CALL_TIMEOUT_SEC: float = 45.0
TOOL_CALL_TIMEOUT_SEC: float = 20.0
OSCILLATION_WINDOW: int = 6
OSCILLATION_MAX_REPEATS: int = 3
MCP_CACHE_MAX_SIZE: int = 25

RETRY_ATTEMPTS: int = 3
RETRY_BASE_DELAY: float = 2.0
RETRY_JITTER_RATIO: float = 0.25

NON_RETRIABLE_BUG_TYPES: tuple[type[BaseException], ...] = (
    TypeError,
    AttributeError,
    NameError,
    SyntaxError,
    AssertionError,
    ImportError,
    ZeroDivisionError,
)

TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
TRANSIENT_STATUS_RE = re.compile(r"\b(?:429|500|502|503|504)\b")
TRANSIENT_MARKERS: tuple[str, ...] = (
    "resource_exhausted",
    "unavailable",
    "deadline exceeded",
    "rate limit",
    "timeout",
    "timed out",
    "overloaded",
    "connection reset",
)

FALLBACK_HTTP_CODES: frozenset[int] = frozenset({401, 402, 403, 404})
FALLBACK_STATUS_RE = re.compile(r"\b(?:401|402|403|404)\b")
FALLBACK_MARKERS: tuple[str, ...] = (
    "not found",
    "model_not_found",
    "no endpoints",
    "insufficient credits",
    "payment required",
    "quota",
    "decommissioned",
    "invalid api key",
    "api key not valid",
    "permission denied",
)

T = TypeVar("T")


# --- Безпечне приведення числових значень ---
def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


# --- Шляхи до локальних сховищ (читаються динамічно для зручності тестів) ---
def _resolve_storage_path(env_var: str, default_name: str) -> Path:
    raw = os.getenv(env_var, "").strip()
    return Path(raw) if raw else PROJECT_ROOT / default_name


def get_state_db_path() -> Path:
    """Повертає шлях до SQLite-бази чекпоінтів LangGraph."""
    return _resolve_storage_path("STATE_DB_PATH", "agent_state.db")


def get_applications_db_path() -> Path:
    """Повертає шлях до окремої SQLite-бази поданих заявок."""
    return _resolve_storage_path("APPLICATIONS_DB_PATH", "applications.db")


def get_chroma_dir() -> Path:
    """Повертає шлях до директорії ChromaDB."""
    return _resolve_storage_path("CHROMA_DIR", "chroma_db")


# --- Провайдер LLM, ланцюжок fallback та LangSmith ---
def _validate_provider(raw: str) -> Provider:
    normalized = raw.strip().lower()
    if normalized not in ("openrouter", "gemini"):
        raise ValueError(
            f"Непідтримуваний LLM_PROVIDER={normalized!r}. Допустимі: 'openrouter', 'gemini'."
        )
    return normalized  # type: ignore[return-value]


def get_llm_provider() -> Provider:
    """Повертає активний LLM-провайдер із змінної середовища LLM_PROVIDER."""
    return _validate_provider(os.getenv("LLM_PROVIDER", "openrouter"))


def get_active_model_name(provider: str | None = None) -> str:
    """Повертає ім'я активної моделі для обраного провайдера."""
    active = _validate_provider(provider) if provider is not None else get_llm_provider()
    if active == "openrouter":
        return (
            os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip()
            or DEFAULT_OPENROUTER_MODEL
        )
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def get_fallback_targets() -> list[tuple[Provider, str]]:
    """Формує ланцюжок (provider, model_name): основна, резервна модель і резервний провайдер."""
    primary_provider = get_llm_provider()
    primary_model = get_active_model_name(primary_provider)
    chain: list[tuple[Provider, str]] = [(primary_provider, primary_model)]

    def _add(prov: Provider, model: str) -> None:
        if model and (prov, model) not in chain:
            chain.append((prov, model))

    same_models = (
        OPENROUTER_FALLBACK_MODELS
        if primary_provider == "openrouter"
        else GEMINI_FALLBACK_MODELS
    )
    for model in same_models:
        _add(primary_provider, model)

    secondary_provider: Provider = (
        "gemini" if primary_provider == "openrouter" else "openrouter"
    )
    secondary_key_env = (
        "GOOGLE_API_KEY" if secondary_provider == "gemini" else "OPENROUTER_API_KEY"
    )
    if os.getenv(secondary_key_env, "").strip():
        _add(secondary_provider, get_active_model_name(secondary_provider))
        other_models = (
            GEMINI_FALLBACK_MODELS
            if secondary_provider == "gemini"
            else OPENROUTER_FALLBACK_MODELS
        )
        for model in other_models:
            _add(secondary_provider, model)

    return chain


def configure_langsmith_env(project_name: str | None = None) -> bool:
    """Узгоджує змінні середовища LANGSMITH_* та LANGCHAIN_* для автоматичного трасування."""
    api_key = (
        os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or ""
    ).strip()
    if not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False

    os.environ.setdefault("LANGSMITH_API_KEY", api_key)
    os.environ.setdefault("LANGCHAIN_API_KEY", api_key)
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")

    if project_name is not None:
        resolved_project = project_name.strip() or DEFAULT_LANGSMITH_PROJECT
        os.environ["LANGSMITH_PROJECT"] = resolved_project
        os.environ["LANGCHAIN_PROJECT"] = resolved_project
    else:
        resolved_project = (
            os.getenv("LANGSMITH_PROJECT")
            or os.getenv("LANGCHAIN_PROJECT")
            or DEFAULT_LANGSMITH_PROJECT
        )
        os.environ.setdefault("LANGSMITH_PROJECT", resolved_project)
        os.environ.setdefault("LANGCHAIN_PROJECT", resolved_project)

    return os.environ.get("LANGSMITH_TRACING", "").strip().lower() in ("true", "1", "yes")


def init_llm(
    model_name: str | None = None,
    provider: Provider | None = None,
    temperature: float = 0.0,
    timeout: float = LLM_CALL_TIMEOUT_SEC,
) -> tuple[Any, str]:
    """Ініціалізує клієнт LLM (OpenRouter або прямий Gemini) і повертає (llm, model_name)."""
    active_provider = (
        _validate_provider(provider) if provider is not None else get_llm_provider()
    )
    chosen_model = model_name or get_active_model_name(active_provider)

    if active_provider == "openrouter":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Не задано OPENROUTER_API_KEY у .env (LLM_PROVIDER=openrouter)."
            )
        base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).strip()
        llm = ChatOpenAI(
            model=chosen_model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            timeout=timeout,
            max_retries=0,
            default_headers={
                "HTTP-Referer": OPENROUTER_REFERER,
                "X-Title": OPENROUTER_TITLE,
            },
        )
        logger.info("Ініціалізовано OpenRouter LLM: model=%s", chosen_model)
        return llm, chosen_model

    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Не задано GOOGLE_API_KEY у .env (LLM_PROVIDER=gemini)."
        )

    kwargs: dict[str, Any] = {
        "model": chosen_model,
        "google_api_key": api_key,
        "timeout": timeout,
        "max_retries": 0,
    }
    # Для сімейства Gemini 3 у прямому API temperature не знижуємо, щоб уникнути зациклення
    bare_model = chosen_model.removeprefix("models/")
    if not bare_model.startswith("gemini-3"):
        kwargs["temperature"] = temperature

    llm = ChatGoogleGenerativeAI(**kwargs)
    logger.info("Ініціалізовано Gemini LLM: model=%s", chosen_model)
    return llm, chosen_model


# --- Канонізація, відбитки та текстові утиліти ---
def canonical_json(data: Any) -> str:
    """Канонічний JSON зі стабільним порядком ключів (для кешу, хешів і SHA-256 відбитків)."""
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )


def fingerprint(payload: Mapping[str, Any], text: str = "") -> str:
    """Повний SHA-256 відбиток параметрів ризикової дії та контексту (HITL fail-closed)."""
    body = canonical_json(payload) + "\n" + (text or "")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def message_text(content: Any) -> str:
    """Витягує чистий текст із відповіді LLM (підтримує str і списки content-блоків)."""
    content = getattr(content, "content", content)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type", "text") == "text" and item.get("text"):
                    parts.append(str(item["text"]))
            elif getattr(item, "text", None):
                parts.append(str(item.text))
        return "".join(parts).strip()
    return str(content or "").strip()


def normalize_answer_text(text: str) -> str:
    """Перетворює буквальні '\\n' зі structured output на справжні переноси рядків."""
    return (text or "").replace("\\r\\n", "\n").replace("\\n", "\n").strip()


# --- Ретраї та runtime fallback з урахуванням залишку часу ---
def _extract_http_status(exc: Exception) -> int | None:
    """Дістає числовий HTTP-статус із SDK-винятку, якщо він присутній."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def is_transient_error(exc: Exception) -> bool:
    """Перевіряє, чи є помилка тимчасовим збоєм мережі або лімітом API (429/5xx)."""
    if isinstance(exc, NON_RETRIABLE_BUG_TYPES):
        return False
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    if _extract_http_status(exc) in TRANSIENT_HTTP_CODES:
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return bool(TRANSIENT_STATUS_RE.search(text)) or any(
        marker in text for marker in TRANSIENT_MARKERS
    )


def is_fallback_eligible(exc: Exception) -> bool:
    """Визначає, чи варто перемикатися на резервну модель/провайдер (без маскування багів коду)."""
    if isinstance(exc, NON_RETRIABLE_BUG_TYPES):
        return False
    if is_transient_error(exc):
        return True
    if _extract_http_status(exc) in FALLBACK_HTTP_CODES:
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return bool(FALLBACK_STATUS_RE.search(text)) or any(
        marker in text for marker in FALLBACK_MARKERS
    )


async def acall_with_retry(
    fn: Callable[[], Awaitable[T]],
    remaining_time_s: float | None = None,
    attempts: int = RETRY_ATTEMPTS,
    base_delay: float = RETRY_BASE_DELAY,
) -> T:
    """Асинхронний виклик із експоненційним backoff, jitter і обмеженням за часом."""
    if attempts < 1:
        raise ValueError(f"attempts має бути >= 1, отримано {attempts}.")
    if base_delay < 0:
        raise ValueError(f"base_delay має бути >= 0, отримано {base_delay}.")

    delay = base_delay
    started = time.monotonic()
    for attempt in range(1, attempts + 1):
        try:
            if remaining_time_s is not None:
                left = remaining_time_s - (time.monotonic() - started)
                if left <= 0.1:
                    raise asyncio.TimeoutError("Вичерпано ліміт часу до початку виклику.")
                return await asyncio.wait_for(fn(), timeout=left)
            return await fn()
        except Exception as exc:
            if attempt == attempts or not is_transient_error(exc):
                raise
            jitter = random.uniform(0.0, delay * RETRY_JITTER_RATIO) if delay > 0 else 0.0
            sleep_for = delay + jitter
            if remaining_time_s is not None:
                left = remaining_time_s - (time.monotonic() - started)
                if left <= 0.3:
                    raise
                sleep_for = min(sleep_for, max(0.1, left - 0.2))
            logger.warning(
                "Тимчасова помилка (%s), повтор %d/%d через %.1f с",
                type(exc).__name__,
                attempt,
                attempts - 1,
                sleep_for,
            )
            await asyncio.sleep(sleep_for)
            delay *= 2.0
    raise RuntimeError("Неочікуване завершення циклу ретраїв.")


async def acall_with_fallback(
    call_fn: Callable[[Any, str], Awaitable[T]],
    remaining_time_s: float | None = None,
    targets: Sequence[tuple[Provider, str]] | None = None,
    temperature: float = 0.0,
    attempts_per_target: int = RETRY_ATTEMPTS,
    llm_factory: Callable[..., tuple[Any, str]] = init_llm,
) -> tuple[T, str]:
    """Виконує виклик LLM по ланцюжку fallback і повертає (response, фактична_назва_моделі)."""
    if attempts_per_target < 1:
        raise ValueError(
            f"attempts_per_target має бути >= 1, отримано {attempts_per_target}."
        )

    chain = list(targets) if targets is not None else get_fallback_targets()
    if not chain:
        raise RuntimeError("Порожній ланцюжок LLM-моделей для виклику.")

    started = time.monotonic()
    for idx, (provider, model_name) in enumerate(chain):
        left: float | None = None
        if remaining_time_s is not None:
            left = remaining_time_s - (time.monotonic() - started)
            if left <= 0.1:
                raise asyncio.TimeoutError("Вичерпано ліміт часу перед викликом LLM.")

        resolved_model = model_name
        try:
            llm, resolved_model = llm_factory(
                model_name=model_name,
                provider=provider,
                temperature=temperature,
            )
            attempts = attempts_per_target if idx == 0 else min(2, attempts_per_target)
            result = await acall_with_retry(
                lambda _llm=llm, _m=resolved_model: call_fn(_llm, _m),
                remaining_time_s=left,
                attempts=attempts,
            )
            return result, resolved_model
        except Exception as exc:
            has_next = idx < len(chain) - 1
            time_left_ok = remaining_time_s is None or (
                remaining_time_s - (time.monotonic() - started) > 0.5
            )
            if has_next and time_left_ok and is_fallback_eligible(exc):
                next_provider, next_model = chain[idx + 1]
                logger.warning(
                    "Збій %s (%s): %s. Перемикаюсь на резерв %s (%s).",
                    resolved_model,
                    provider,
                    type(exc).__name__,
                    next_model,
                    next_provider,
                )
                continue
            raise

    raise RuntimeError("Неочікуване завершення ланцюжка fallback.")


# --- Облік бюджету запиту (перезапис полів у MASState) ---
def _resolve_model_pricing(model_name: str) -> dict[str, float]:
    """Знаходить тариф моделі з урахуванням можливих префіксів/суфіксів провайдера."""
    cleaned = (model_name or "").strip().lower()
    if cleaned in MODEL_PRICING_USD_PER_1M:
        return MODEL_PRICING_USD_PER_1M[cleaned]

    without_tag = cleaned.split(":", 1)[0]
    if without_tag in MODEL_PRICING_USD_PER_1M:
        return MODEL_PRICING_USD_PER_1M[without_tag]

    bare = without_tag.split("/", 1)[-1]
    return MODEL_PRICING_USD_PER_1M.get(bare, DEFAULT_PRICING_USD_PER_1M)


def estimate_cost_usd(
    model_name: str, prompt_tokens: int, completion_tokens: int
) -> float:
    """Оцінює вартість у USD за таблицею тарифів config.py (позначається як оцінка)."""
    pricing = _resolve_model_pricing(model_name)
    safe_prompt = max(0, _safe_int(prompt_tokens, 0))
    safe_completion = max(0, _safe_int(completion_tokens, 0))
    cost = (safe_prompt / 1_000_000) * pricing["input"] + (
        safe_completion / 1_000_000
    ) * pricing["output"]
    return round(cost, 6)


def extract_model_name(response: Any) -> str | None:
    """Дістає фактичну назву моделі з response_metadata, якщо провайдер її повернув."""
    raw = (
        response.get("raw")
        if isinstance(response, Mapping) and "raw" in response
        else response
    )
    resp_meta = getattr(raw, "response_metadata", None)
    if isinstance(resp_meta, Mapping):
        name = resp_meta.get("model_name") or resp_meta.get("model")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def extract_token_usage(response: Any) -> tuple[int, int, bool]:
    """Дістає (prompt_tokens, completion_tokens, has_usage) з відповіді LLM або include_raw."""
    raw = (
        response.get("raw")
        if isinstance(response, Mapping) and "raw" in response
        else response
    )
    if raw is None:
        return 0, 0, False

    usage = getattr(raw, "usage_metadata", None)
    if isinstance(usage, Mapping) and any(
        usage.get(k) is not None
        for k in ("input_tokens", "prompt_tokens", "output_tokens", "completion_tokens")
    ):
        p = _safe_int(usage.get("input_tokens") or usage.get("prompt_tokens"), 0)
        c = _safe_int(usage.get("output_tokens") or usage.get("completion_tokens"), 0)
        return max(0, p), max(0, c), True

    # Запасний шлях для OpenAI/OpenRouter response_metadata["token_usage"]
    resp_meta = getattr(raw, "response_metadata", None)
    if isinstance(resp_meta, Mapping):
        tu = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(tu, Mapping) and (
            tu.get("prompt_tokens") is not None
            or tu.get("completion_tokens") is not None
        ):
            p = _safe_int(tu.get("prompt_tokens"), 0)
            c = _safe_int(tu.get("completion_tokens"), 0)
            return max(0, p), max(0, c), True

    return 0, 0, False


def total_tokens_of(state: Mapping[str, Any]) -> int:
    """Обчислює сумарні токени на льоту (окремо в MASState не зберігається)."""
    return _safe_int(state.get("prompt_tokens"), 0) + _safe_int(
        state.get("completion_tokens"), 0
    )


def record_usage(
    state: Mapping[str, Any],
    response: Any,
    started: float,
    model_name: str | None = None,
    count_llm_call: bool = True,
) -> dict[str, Any]:
    """Єдиний хелпер обліку бюджету для всіх вузлів (інкрементальна вартість за моделлю)."""
    elapsed_delta = max(0.0, time.monotonic() - started)
    p_add, c_add, has_usage = (
        extract_token_usage(response) if response is not None else (0, 0, False)
    )

    new_prompt = _safe_int(state.get("prompt_tokens"), 0) + p_add
    new_completion = _safe_int(state.get("completion_tokens"), 0) + c_add
    new_calls = _safe_int(state.get("llm_calls"), 0) + (
        1 if (count_llm_call and response is not None) else 0
    )
    new_missing = _safe_int(state.get("usage_missing_count"), 0) + (
        1 if (count_llm_call and response is not None and not has_usage) else 0
    )
    new_active_s = round(_safe_float(state.get("elapsed_active_s"), 0.0) + elapsed_delta, 4)

    resolved_model = (
        model_name or extract_model_name(response) or get_active_model_name()
    )
    cost_add = estimate_cost_usd(resolved_model, p_add, c_add)
    new_cost = round(_safe_float(state.get("cost_usd"), 0.0) + cost_add, 6)

    return {
        "prompt_tokens": new_prompt,
        "completion_tokens": new_completion,
        "llm_calls": new_calls,
        "usage_missing_count": new_missing,
        "elapsed_active_s": new_active_s,
        "cost_usd": new_cost,
    }


def budget_summary(state: Mapping[str, Any]) -> dict[str, Any]:
    """Формує зведення бюджету запиту з обчисленим tokens_used і позначкою оціночної вартості."""
    return {
        "prompt_tokens": _safe_int(state.get("prompt_tokens"), 0),
        "completion_tokens": _safe_int(state.get("completion_tokens"), 0),
        "tokens_used": total_tokens_of(state),
        "llm_calls": _safe_int(state.get("llm_calls"), 0),
        "usage_missing_count": _safe_int(state.get("usage_missing_count"), 0),
        "elapsed_active_s": round(_safe_float(state.get("elapsed_active_s"), 0.0), 4),
        "cost_usd": _safe_float(state.get("cost_usd"), 0.0),
        "cost_is_estimate": True,
        "pricing_as_of": PRICING_AS_OF,
    }


def check_budget(
    state: Mapping[str, Any],
    max_llm_calls: int = REQUEST_MAX_LLM_CALLS,
    max_tokens: int = REQUEST_MAX_TOKENS,
    max_active_s: float = REQUEST_MAX_ACTIVE_SEC,
    max_cost_usd: float = REQUEST_MAX_COST_USD,
) -> tuple[bool, str]:
    """Перевіряє ліміти бюджету одного запиту (окремо від RateLimiter на сесію)."""
    calls = _safe_int(state.get("llm_calls"), 0)
    tokens = total_tokens_of(state)
    active_s = _safe_float(state.get("elapsed_active_s"), 0.0)
    cost = _safe_float(state.get("cost_usd"), 0.0)

    if calls >= max_llm_calls:
        return False, f"перевищено ліміт LLM-викликів ({calls}/{max_llm_calls})"
    if tokens >= max_tokens:
        return False, f"перевищено ліміт токенів ({tokens}/{max_tokens})"
    if active_s >= max_active_s:
        return False, f"перевищено ліміт активного часу ({active_s:.1f}/{max_active_s:.1f} с)"
    if cost >= max_cost_usd:
        return False, f"перевищено оціночний ліміт вартості (${cost:.4f}/${max_cost_usd:.4f})"
    return True, "ok"


def append_tool_output(
    state: Mapping[str, Any],
    tool_name: str,
    canonical_args: dict[str, Any],
    parsed_result: Mapping[str, Any],
    cache_hit: bool = False,
) -> list[dict[str, Any]]:
    """Додає результат tool до overwrite-поля run_tool_outputs без затирання попередніх."""
    existing = list(state.get("run_tool_outputs") or [])
    entry = {
        "tool": tool_name,
        "args": canonical_args,
        "status": parsed_result.get("status", "ok"),
        "data": parsed_result.get("data"),
        "error": parsed_result.get("error"),
        "cache_hit": cache_hit,
    }
    return [*existing, entry]


# --- Детекція осциляцій у ковзному вікні (чиста функція над tool_history зі стану) ---
def make_call_hash(tool_name: str, args: Mapping[str, Any] | None) -> str:
    """Будує стабільний короткий SHA-256 підпис виклику (tool_name, args)."""
    return hashlib.sha256(
        f"{tool_name}:{canonical_json(args or {})}".encode("utf-8")
    ).hexdigest()[:16]


def is_oscillating(
    tool_history: Sequence[str],
    new_hash: str,
    window_size: int = OSCILLATION_WINDOW,
    max_repeats: int = OSCILLATION_MAX_REPEATS,
) -> bool:
    """Виявляє прямі повтори (A→A→A) та осциляції (A→B→A→B) у ковзному вікні."""
    if window_size < 1:
        raise ValueError(f"window_size має бути >= 1, отримано {window_size}.")
    if max_repeats < 1:
        raise ValueError(f"max_repeats має бути >= 1, отримано {max_repeats}.")

    recent = [*tool_history, new_hash][-window_size:]
    if Counter(recent)[new_hash] >= max_repeats:
        return True
    if len(recent) >= 4:
        a, b, c, d = recent[-4:]
        if a == c and b == d and a != b:
            return True
    return False

