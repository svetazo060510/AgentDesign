"""Smoke-тест: перевірка реального LLM, structured output, bind_tools і LangSmith.

Запуск із кореня проєкту:
    python -m scripts.smoke_test
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

import config

logger = logging.getLogger(__name__)

SMOKE_TAGS = ["smoke-test"]
SMOKE_TOOL_CODE = "FP-OK"


class SmokeDecision(BaseModel):
    """Тестова Pydantic v2 схема для перевірки structured output."""

    status: Literal["ok"] = Field(description="Має бути рівно 'ok'")
    route: Literal["rag", "sql"] = Field(description="Один із варіантів: 'rag' або 'sql'")


@tool
def ping_admissions(code: str) -> str:
    """Повертає тестове підтвердження з переданим кодом."""
    return f"PONG:{code}"


async def run_smoke_test() -> dict[str, Any]:
    """Виконує 3 live-перевірки LLM (basic, structured output, tool calling)."""
    langsmith_on = config.configure_langsmith_env()
    logger.info("Provider:  %s", config.get_llm_provider())
    logger.info("Model:     %s", config.get_active_model_name())
    logger.info("Chain:     %s", config.get_fallback_targets())
    logger.info("LangSmith: %s", "ON" if langsmith_on else "OFF")
    logger.info("%s", "-" * 60)

    state: dict[str, Any] = {}

    # 1. Базовий текстовий виклик
    t0 = time.monotonic()
    resp1, model1 = await config.acall_with_fallback(
        lambda llm, _m: llm.ainvoke(
            "Відповідай одним словом українською: готово.",
            config={"run_name": "smoke_1_basic", "tags": SMOKE_TAGS},
        ),
        remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
    )
    state.update(config.record_usage(state, resp1, t0, model_name=model1))
    basic_text = config.message_text(resp1).strip()
    logger.info("[1/3] Basic        | model=%s | text=%r", model1, basic_text)
    if not basic_text:
        raise RuntimeError("Крок 1 не пройдено: LLM повернула порожню текстову відповідь.")

    # 2. Structured output (Pydantic v2 + include_raw=True для точного обліку токенів)
    t1 = time.monotonic()
    resp2, model2 = await config.acall_with_fallback(
        lambda llm, _m: llm.with_structured_output(
            SmokeDecision, include_raw=True
        ).ainvoke(
            "Користувач питає про вимоги вступу до університету. "
            "Поверни status='ok' і route='rag'.",
            config={"run_name": "smoke_2_structured", "tags": SMOKE_TAGS},
        ),
        remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
    )
    state.update(config.record_usage(state, resp2, t1, model_name=model2))
    parsed = resp2.get("parsed") if isinstance(resp2, dict) else resp2
    parse_err = resp2.get("parsing_error") if isinstance(resp2, dict) else None
    logger.info("[2/3] Structured   | model=%s | parsed=%s | error=%s", model2, parsed, parse_err)
    if parse_err is not None or not isinstance(parsed, SmokeDecision):
        raise RuntimeError(f"Крок 2 не пройдено: помилка structured output ({parse_err!r}).")
    if parsed.status != "ok" or parsed.route != "rag":
        raise RuntimeError(
            f"Крок 2 не пройдено: очікувалось status='ok', route='rag', отримано {parsed}."
        )

    # 3. Tool calling (bind_tools)
    t2 = time.monotonic()
    resp3, model3 = await config.acall_with_fallback(
        lambda llm, _m: llm.bind_tools([ping_admissions]).ainvoke(
            f"Обов'язково виклич інструмент ping_admissions з аргументом code='{SMOKE_TOOL_CODE}'.",
            config={"run_name": "smoke_3_tool_call", "tags": SMOKE_TAGS},
        ),
        remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
    )
    state.update(config.record_usage(state, resp3, t2, model_name=model3))
    tool_calls = getattr(resp3, "tool_calls", None) or []
    logger.info("[3/3] Tool calling | model=%s | tool_calls=%s", model3, tool_calls)

    first_call = tool_calls[0] if tool_calls and isinstance(tool_calls[0], dict) else {}
    call_name = first_call.get("name")
    call_args = first_call.get("args") if isinstance(first_call.get("args"), dict) else {}
    if call_name != "ping_admissions":
        raise RuntimeError(
            f"Крок 3 не пройдено: модель не викликала ping_admissions (отримано {tool_calls!r})."
        )
    if call_args.get("code") != SMOKE_TOOL_CODE:
        raise RuntimeError(
            f"Крок 3 не пройдено: очікувався code={SMOKE_TOOL_CODE!r}, отримано {call_args!r}."
        )

    budget = config.budget_summary(state)
    logger.info("%s", "-" * 60)
    logger.info("Budget summary: %s", budget)
    logger.info("SMOKE TEST PASSED")

    return {
        "status": "passed",
        "models": {"basic": model1, "structured": model2, "tool_calling": model3},
        "basic_text": basic_text,
        "structured": parsed.model_dump(),
        "tool_call": {"name": call_name, "args": call_args},
        "budget": budget,
    }


def main() -> None:
    """Точка входу CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )
    asyncio.run(run_smoke_test())


if __name__ == "__main__":
    main()

