"""Конфігурація проєкту Task_002: LLM, LangSmith tracing, ретраї, BudgetController та OscillationDetector."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional, TypeVar

from dotenv import load_dotenv

if TYPE_CHECKING:  # важка залежність імпортується лише під час створення LLM
    from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

logger = logging.getLogger(__name__)

# --- Моделі та тарифи (USD за 1M токенів, на 2026-12) ---
DEFAULT_MODEL_CANDIDATES: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)

MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
}
DEFAULT_PRICING: dict[str, float] = {"input": 0.15, "output": 0.60}

# --- Ліміти бюджету та ретраїв ---
MAX_STEPS: int = 25
MAX_TOKENS: int = 100_000
MAX_TIME_SECONDS: float = 300.0
LLM_CALL_TIMEOUT_SEC: float = 60.0

RETRY_ATTEMPTS: int = 3
RETRY_BASE_DELAY: float = 3.0
# Статус-коди шукаємо як окремі слова, щоб «5030 токенів» не вважалось помилкою 503
TRANSIENT_STATUS_RE = re.compile(r"\b(?:429|500|502|503|504)\b")
TRANSIENT_MARKERS: tuple[str, ...] = (
    "resource_exhausted",
    "unavailable",
    "deadline exceeded",
    "timeout",
    "timed out",
    "overloaded",
)

# Режим маршрутизації supervisor: hybrid — LLM пропонує, validate_route перевіряє; deterministic — без LLM-виклику
ROUTING_MODE: str = os.getenv("ROUTING_MODE", "hybrid").strip().lower()

T = TypeVar("T")


def configure_langsmith(project_name: str = "Task_002_Sales_Dashboard") -> bool:
    """Узгоджує змінні LANGSMITH_* та LANGCHAIN_* для трейсингу."""
    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    if not api_key:
        return False

    os.environ.setdefault("LANGSMITH_API_KEY", api_key)
    os.environ.setdefault("LANGCHAIN_API_KEY", api_key)
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", project_name)
    os.environ.setdefault("LANGCHAIN_PROJECT", project_name)
    return True


def get_model_candidates() -> list[str]:
    """Повертає впорядкований список моделей-кандидатів."""
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    candidates = list(DEFAULT_MODEL_CANDIDATES)
    if env_model:
        candidates = [env_model] + [m for m in candidates if m != env_model]
    return candidates


def init_llm(
    model_name: Optional[str] = None,
    temperature: float = 0.0,
    timeout: float = LLM_CALL_TIMEOUT_SEC,
) -> "ChatGoogleGenerativeAI":
    """Ініціалізує Gemini LLM із temperature=0 для відтворюваних демо."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Не задано GOOGLE_API_KEY у .env або змінних оточення.")
    chosen = model_name or get_model_candidates()[0]
    return ChatGoogleGenerativeAI(
        model=chosen,
        google_api_key=api_key,
        temperature=temperature,
        timeout=timeout,
    )


def estimate_cost_usd(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Обчислює орієнтовну вартість виклику в USD за тарифом моделі."""
    pricing = MODEL_PRICING_USD_PER_1M.get(model_name, DEFAULT_PRICING)
    cost = (prompt_tokens / 1_000_000) * pricing["input"] + (
        completion_tokens / 1_000_000
    ) * pricing["output"]
    return round(cost, 6)


def extract_token_usage(response: Any) -> tuple[int, int, int]:
    """Дістає (prompt_tokens, completion_tokens, total_tokens) з відповіді LLM."""
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, dict):
        return 0, 0, 0
    prompt = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    completion = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    return prompt, completion, total


def message_text(content: Any) -> str:
    """Витягує чистий текст із відповіді LLM.

    Gemini (як і інші моделі) може повертати content списком блоків
    [{'type': 'text', 'text': '...'}]; str() такого списку дає сире repr, яке не можна показувати користувачу.
    """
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


def is_transient_error(exc: Exception) -> bool:
    """Визначає, чи є помилка тимчасовою (429/5xx/timeout) і варто повторити виклик."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return bool(TRANSIENT_STATUS_RE.search(text)) or any(marker in text for marker in TRANSIENT_MARKERS)


async def acall_with_retry(
    fn: Callable[[], Awaitable[T]],
    remaining_time_s: Optional[float] = None,
    attempts: int = RETRY_ATTEMPTS,
    base_delay: float = RETRY_BASE_DELAY,
) -> T:
    """Асинхронний виклик із експоненційним backoff, що не перевищує залишок бюджету часу."""
    delay = base_delay
    started = time.monotonic()
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if attempt == attempts or not is_transient_error(exc):
                raise
            sleep_for = delay
            if remaining_time_s is not None:
                left = remaining_time_s - (time.monotonic() - started)
                if left <= 0.2:
                    raise
                sleep_for = min(delay, max(0.1, left - 0.1))
            logger.warning("Тимчасова помилка (%s), повтор %d/%d через %.1f с", type(exc).__name__, attempt, attempts - 1, sleep_for)
            await asyncio.sleep(sleep_for)
            delay *= 2.0
    raise RuntimeError("Неочікуване завершення циклу ретраїв.")


def call_with_retry(
    fn: Callable[[], T],
    attempts: int = RETRY_ATTEMPTS,
    base_delay: float = RETRY_BASE_DELAY,
) -> T:
    """Синхронний виклик із експоненційним backoff (для CrewAI та утиліт)."""
    delay = base_delay
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts or not is_transient_error(exc):
                raise
            logger.warning("Тимчасова помилка (%s), повтор %d/%d через %.1f с", type(exc).__name__, attempt, attempts - 1, delay)
            time.sleep(delay)
            delay *= 2.0
    raise RuntimeError("Неочікуване завершення циклу ретраїв.")


@dataclass
class BudgetController:
    """Контролер бюджету кроків, токенів, активного часу та вартості.

    Відновлюється з простих серіалізованих полів AgentState на вході кожного вузла.
    Для часу використовує elapsed_active_s (суму тривалостей вузлів), щоб очікування
    людини під час HITL-паузи не спалювало бюджет.
    """

    max_steps: int = MAX_STEPS
    max_tokens: int = MAX_TOKENS
    max_time_seconds: float = MAX_TIME_SECONDS
    model_name: str = field(default_factory=lambda: get_model_candidates()[0])
    current_step: int = 0
    tokens_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    elapsed_active_s: float = 0.0
    llm_calls: int = 0

    def check(self) -> tuple[bool, str]:
        """Перевіряє, чи не перевищено жоден із лімітів бюджету."""
        if self.current_step >= self.max_steps:
            return False, f"перевищено ліміт кроків ({self.current_step}/{self.max_steps})"
        if self.tokens_used >= self.max_tokens:
            return False, f"перевищено ліміт токенів ({self.tokens_used}/{self.max_tokens})"
        if self.elapsed_active_s >= self.max_time_seconds:
            return False, f"перевищено ліміт активного часу ({self.elapsed_active_s:.1f}/{self.max_time_seconds:.1f} с)"
        return True, "ok"

    def remaining_time(self) -> float:
        """Повертає залишок активного бюджету часу в секундах."""
        return max(0.0, self.max_time_seconds - self.elapsed_active_s)

    def step(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: Optional[int] = None,
        active_s: float = 0.0,
        llm_calls: int = 0,
    ) -> None:
        """Реєструє один виконаний крок, токени, активний час і вартість."""
        self.current_step += 1
        self.llm_calls += max(0, int(llm_calls))
        self.prompt_tokens += max(0, int(prompt_tokens))
        self.completion_tokens += max(0, int(completion_tokens))
        added_total = total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
        self.tokens_used += max(0, int(added_total))
        self.elapsed_active_s = round(self.elapsed_active_s + max(0.0, float(active_s)), 4)
        self.cost_usd = estimate_cost_usd(self.model_name, self.prompt_tokens, self.completion_tokens)

    def to_state_updates(self) -> dict[str, Any]:
        """Повертає словник простих полів для оновлення AgentState."""
        return {
            "current_step": self.current_step,
            "tokens_used": self.tokens_used,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "elapsed_active_s": self.elapsed_active_s,
            "llm_calls": self.llm_calls,
        }


class OscillationDetector:
    """Виявляє зациклення в маршрутах supervisor або викликах інструментів (A-A-A та A-B-A-B)."""

    def __init__(self, max_repeats: int = 3) -> None:
        self.max_repeats = max_repeats

    def is_looping(self, history: list[str]) -> bool:
        """Повертає True, якщо в кінці історії є прямі повтори або осциляція A-B-A-B."""
        if len(history) >= self.max_repeats and len(set(history[-self.max_repeats :])) == 1:
            return True
        if len(history) >= 4:
            a, b, c, d = history[-4:]
            if a == c and b == d and a != b:
                return True
        return False