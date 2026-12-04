"""Конфігурація проєкту, ініціалізація Gemini LLM та допоміжні утиліти."""

import os
import time
from typing import Any, Callable, TypeVar

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

# Завантажуємо змінні середовища з локального файлу .env
load_dotenv()

MODEL_CANDIDATES: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
)

# Ознаки помилки ключа — перебирати інші моделі немає сенсу
AUTH_ERROR_MARKERS = ("api key not valid", "api_key_invalid", "unauthenticated")

# Тимчасові помилки API (free tier 429 / 503-504), які можна повторити
TRANSIENT_MARKERS = ("429", "resource_exhausted", "503", "504", "unavailable")

RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 5.0
DEMO_PAUSE = 8.0

T = TypeVar("T", bound=BaseModel)


def init_llm(candidates: tuple[str, ...] = MODEL_CANDIDATES) -> tuple[ChatGoogleGenerativeAI, str]:
    """Перебирає моделі зі списку й повертає першу, що відповідає."""
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY не знайдено. Додайте ключ у файл .env або змінні середовища."
        )

    for model_name in candidates:
        # Для Gemini 3 не задаємо temperature (< 1.0 може спричиняти зациклення)
        kwargs: dict[str, Any] = {
            "model": model_name,
            "timeout": 30,
            "max_retries": 2,
        }
        if model_name == "gemini-2.5-flash":
            kwargs["temperature"] = 0.1

        candidate = ChatGoogleGenerativeAI(**kwargs)
        try:
            candidate.invoke("Say hello in 3 words")
            print(f"[config] Активна модель: {model_name}")
            return candidate, model_name
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}".lower()
            if any(marker in error_text for marker in AUTH_ERROR_MARKERS):
                raise RuntimeError(
                    "GOOGLE_API_KEY недійсний. Перевірте значення у файлі .env."
                ) from exc
            print(f"[config] Модель {model_name} тимчасово недоступна ({type(exc).__name__})...")

    raise RuntimeError("Жодна з моделей Gemini не відповіла. Спробуйте трохи пізніше.")


def is_transient_error(exc: Exception) -> bool:
    """Перевіряє, чи є помилка тимчасовою (429 / 503 / 504)."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in TRANSIENT_MARKERS)


def call_with_retry(
    fn: Callable[[], Any],
    attempts: int = RETRY_ATTEMPTS,
    base_delay: float = RETRY_BASE_DELAY,
) -> Any:
    """Виконує fn(); при тимчасовій помилці повторює з експоненційною паузою."""
    delay = base_delay
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts or not is_transient_error(exc):
                raise
            print(f"  [retry {attempt}/{attempts - 1}] {type(exc).__name__}, пауза {delay:.1f} с")
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("Вичерпано спроби call_with_retry")


def extract_text(content: Any) -> str:
    """Дістає чистий текст із відповіді LLM (підтримує str і список блоків Gemini 3)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p).strip()
    return str(content or "")


def normalize_answer_text(text: str) -> str:
    """Перетворює буквальні '\\n' зі structured output на справжні переноси рядків."""
    return text.replace("\\r\\n", "\n").replace("\\n", "\n").strip()


def safe_structured_invoke(
    llm: Any,
    prompt: Any,
    schema: type[T],
    fallback_fn: Callable[[], T],
) -> T:
    """Безпечний виклик with_structured_output із fallback при None або ValidationError."""
    try:
        result = call_with_retry(lambda: llm.with_structured_output(schema).invoke(prompt))
        if isinstance(result, schema):
            return result
        print(f"  [structured fallback] Очікувався {schema.__name__}, отримано {type(result).__name__}")
    except (ValidationError, Exception) as exc:
        print(f"  [structured fallback] {schema.__name__}: {type(exc).__name__}: {exc}")
    return fallback_fn()