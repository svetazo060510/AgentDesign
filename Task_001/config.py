"""Конфігурація LLM, завантаження змінних середовища та стійкі виклики Gemini API."""

import logging
import os
import time
from typing import Any, Callable, Optional, Protocol, TypeVar

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Завантажуємо змінні з локального .env (ключ GOOGLE_API_KEY, опційно GEMINI_MODEL)
load_dotenv()

logger = logging.getLogger(__name__)

# Перевірений ланцюжок моделей: найстабільніша за квотою Free Tier стоїть першою
DEFAULT_MODEL_CANDIDATES: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
)

# Параметри стійкості до лімітів Gemini Free Tier
DEMO_PAUSE: float = 8.0
RETRY_ATTEMPTS: int = 3
RETRY_BASE_DELAY: float = 5.0
DEFAULT_LLM_TIMEOUT: float = 60.0

# Маркери тимчасових помилок API, при яких має сенс повторити запит
_TRANSIENT_MARKERS: tuple[str, ...] = (
    "429",
    "503",
    "504",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "rate limit",
    "timed out",
)

T = TypeVar("T")


class DeadlineProtocol(Protocol):
    """Мінімальний інтерфейс дедлайну (щоб config.py не залежав від safety.py)."""

    def remaining(self) -> float: ...
    def check(self) -> None: ...


def get_model_candidates() -> list[str]:
    """Повертає список моделей із урахуванням можливого перевизначення GEMINI_MODEL у .env."""
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    candidates = list(DEFAULT_MODEL_CANDIDATES)
    if env_model and env_model not in candidates:
        candidates.insert(0, env_model)
    elif env_model:
        candidates.remove(env_model)
        candidates.insert(0, env_model)
    return candidates


def init_llm(
    model_name: Optional[str] = None,
    timeout: Optional[float] = DEFAULT_LLM_TIMEOUT,
) -> ChatGoogleGenerativeAI:
    """Ініціалізує клієнт Gemini без параметра temperature для стабільності Gemini 3."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Не знайдено GOOGLE_API_KEY. Додай ключ у файл .env перед запуском живих запитів."
        )

    chosen_model = model_name or get_model_candidates()[0]
    kwargs: dict[str, Any] = {
        "model": chosen_model,
        "google_api_key": api_key,
    }
    if timeout is not None:
        kwargs["timeout"] = max(1.0, float(timeout))

    logger.info("Ініціалізація LLM: модель=%s, timeout=%s с", chosen_model, kwargs.get("timeout"))
    return ChatGoogleGenerativeAI(**kwargs)


def _is_transient_error(exc: Exception) -> bool:
    """Перевіряє, чи є помилка тимчасовим збоєм мережі або лімітом квоти."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def call_with_retry(
    fn: Callable[..., T],
    *args: Any,
    deadline: Optional[DeadlineProtocol] = None,
    attempts: int = RETRY_ATTEMPTS,
    base_delay: float = RETRY_BASE_DELAY,
    **kwargs: Any,
) -> T:
    """Викликає функцію з експоненційною паузою при 429/503/504, не перевищуючи deadline."""
    last_exc: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        if deadline is not None:
            deadline.check()

        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc) or attempt == attempts:
                raise

            delay = base_delay * (2 ** (attempt - 1))
            if deadline is not None:
                rem = deadline.remaining()
                if rem <= 1.0:
                    raise TimeoutError(
                        "Залишилося замало часу до дедлайну для повторної спроби API."
                    ) from exc
                # Не спимо довше, ніж дозволяє залишок дедлайну
                delay = min(delay, max(0.0, rem - 1.0))

            logger.warning(
                "Тимчасова помилка API (спроба %d/%d): %s. Пауза %.1f с...",
                attempt,
                attempts,
                exc,
                delay,
            )
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc


def extract_text(content: Any) -> str:
    """Дістає чистий текст із відповіді Gemini (рядок або список блоків контенту)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p.strip() for p in parts if p.strip()).strip()
    return str(content).strip()