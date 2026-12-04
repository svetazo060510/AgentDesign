"""Захисні механізми Plan-and-Execute агента: детекція осциляцій та ліміти кроків."""

import hashlib
import json
from collections import Counter

# Базові ліміти агента
MAX_REPLANS = 2
MAX_TOTAL_STEPS = 8
OSCILLATION_WINDOW = 6
OSCILLATION_MAX_REPEATS = 3


def recursion_limit_for(max_total_steps: int = MAX_TOTAL_STEPS) -> int:
    """Обчислює recursion_limit для LangGraph із запасом поверх нашого ліміту кроків.

    Один крок плану може пройти максимум 4 вузли (executor -> hitl_gate -> hitl_execute -> replanner),
    плюс початковий вузол planner (+1) і службовий запас (+5).
    """
    return 4 * max_total_steps + 1 + 5


def make_call_hash(tool_name: str, args: dict | None) -> str:
    """Будує стабільний MD5-хеш пари (назва інструменту, відсортовані аргументи)."""
    serialized = json.dumps(args or {}, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(f"{tool_name}:{serialized}".encode("utf-8")).hexdigest()


def is_oscillating(
    tool_history: list[str],
    new_hash: str,
    window_size: int = OSCILLATION_WINDOW,
    max_repeats: int = OSCILLATION_MAX_REPEATS,
) -> bool:
    """Перевіряє, чи виникає зациклення або осциляція у ковзному вікні викликів.

    Ловить як послідовні повтори (A -> A -> A), так і осциляції (A -> B -> A -> B -> A).
    Працює як чиста функція над tool_history зі стану графа.
    """
    recent_window = [*tool_history, new_hash][-window_size:]
    counts = Counter(recent_window)
    return counts[new_hash] >= max_repeats