"""Захисні механізми агентів: кооперативний Deadline, OscillationDetector і TrajectoryLogger."""

import json
import logging
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Глобальні ліміти з плану v2
MAX_REACT_STEPS: int = 10
REACT_TIMEOUT_SEC: float = 120.0
PLAN_TOTAL_TIMEOUT_SEC: float = 300.0
MAX_REPLANS: int = 2
OSCILLATION_WINDOW: int = 6
OSCILLATION_MAX_REPEATS: int = 3
MAX_DELETE_ROWS: int = 50


def recursion_limit_for(max_steps: int = MAX_REACT_STEPS) -> int:
    """Обчислює recursion_limit для LangGraph за формулою 2 * max_steps + 5."""
    return 2 * max_steps + 5


class Deadline:
    """Кооперативний дедлайн на базі монотонного годинника."""

    def __init__(
        self,
        timeout_sec: float = REACT_TIMEOUT_SEC,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.timeout_sec = float(timeout_sec)
        self._clock = clock
        self._started_at = clock()
        self._deadline = self._started_at + self.timeout_sec

    def reset(self) -> None:
        """Перезапускає відлік (новий запит у тому самому графі отримує повний бюджет часу)."""
        self._started_at = self._clock()
        self._deadline = self._started_at + self.timeout_sec

    def elapsed(self) -> float:
        """Скільки секунд минуло від старту."""
        return max(0.0, self._clock() - self._started_at)

    def remaining(self) -> float:
        """Скільки секунд залишилося до дедлайну."""
        return max(0.0, self._deadline - self._clock())

    def expired(self) -> bool:
        """Повертає True, якщо ліміт часу вичерпано."""
        return self.remaining() <= 0.0

    def check(self) -> None:
        """Кидає TimeoutError, якщо дедлайн уже настав."""
        if self.expired():
            raise TimeoutError(
                f"Перевищено ліміт часу виконання ({self.timeout_sec:.0f} с)."
            )

    def llm_timeout(self, cap: float = 60.0) -> float:
        """Таймаут для одного виклику клієнта LLM: min(залишок, cap)."""
        return max(1.0, min(self.remaining(), cap))

    def sqlite_progress_handler(self) -> Callable[[], int]:
        """Колбек для sqlite3.Connection.set_progress_handler: повертає 1 для переривання запиту."""
        def _handler() -> int:
            return 1 if self.expired() else 0

        return _handler


class OscillationDetector:
    """Детектор зациклень на ковзному вікні: ловить повтори (A, A, A) та осциляції (A, B, A, B)."""

    def __init__(
        self,
        window_size: int = OSCILLATION_WINDOW,
        max_repeats: int = OSCILLATION_MAX_REPEATS,
    ) -> None:
        self.window_size = window_size
        self.max_repeats = max_repeats
        self._window: deque[str] = deque(maxlen=window_size)
        self.consecutive_detections: int = 0

    @staticmethod
    def _make_signature(tool_name: str, args: dict[str, Any]) -> str:
        """Будує детермінований рядок-підпис виклику незалежно від порядку ключів у dict."""
        canonical = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        return f"{tool_name}:{canonical}"

    def record_and_check(self, tool_name: str, args: dict[str, Any]) -> bool:
        """Фіксує виклик і повертає True, якщо виявлено цикл або осциляцію."""
        sig = self._make_signature(tool_name, args)
        self._window.append(sig)

        # 1. Перевірка прямих повторів у вікні (наприклад, A, A, A)
        repeated = self._window.count(sig) >= self.max_repeats

        # 2. Перевірка двокрокової осциляції (A, B, A, B)
        oscillating = False
        if len(self._window) >= 4:
            w = list(self._window)
            if w[-4] == w[-2] and w[-3] == w[-1] and w[-4] != w[-3]:
                oscillating = True

        if repeated or oscillating:
            self.consecutive_detections += 1
            logger.warning(
                "Виявлено цикл/осциляцію (поспіль: %d) на інструменті %s",
                self.consecutive_detections,
                tool_name,
            )
            return True

        self.consecutive_detections = 0
        return False


class TrajectoryLogger:
    """Логер траєкторії агента."""

    def __init__(
        self,
        agent_type: str = "react",
        thread_id: str = "default",
        run_id: Optional[str] = None,
    ) -> None:
        self.run_id = run_id or f"{agent_type}-{uuid.uuid4().hex[:8]}"
        self.thread_id = thread_id
        self.agent_type = agent_type
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.events: list[dict[str, Any]] = []
        self.stop_reason: Optional[str] = None

    def log_event(
        self,
        node: str,
        step_id: int,
        event_type: str,
        tool: Optional[str] = None,
        args: Optional[dict[str, Any]] = None,
        status: str = "ok",
        duration_ms: float = 0.0,
        fallback_used: bool = False,
        detail: Optional[str] = None,
    ) -> dict[str, Any]:
        """Додає одну структуровану подію до траєкторії."""
        event: dict[str, Any] = {
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "node": node,
            "step_id": step_id,
            "type": event_type,
            "tool": tool,
            "args": args,
            "status": status,
            "duration_ms": round(duration_ms, 2),
            "fallback_used": fallback_used,
            "stop_reason": self.stop_reason,
        }
        if detail is not None:
            event["detail"] = detail
        self.events.append(event)
        return event

    def add_nested(
        self,
        events: list[dict[str, Any]],
        plan_step: int,
        parent_node: str = "executor",
    ) -> None:
        """Вбудовує події вкладеного ReAct-прогону в траєкторію Plan-and-Execute (один зведений лог)."""
        for ev in events:
            merged = dict(ev)
            merged["nested_run_id"] = ev.get("run_id")
            merged["run_id"] = self.run_id
            merged["thread_id"] = self.thread_id
            merged["parent_node"] = parent_node
            merged["plan_step"] = plan_step
            self.events.append(merged)

    def to_dict(self) -> dict[str, Any]:
        """Повертає повну структуру траєкторії для збереження в JSON."""
        return {
            "run_id": self.run_id,
            "agent_type": self.agent_type,
            "thread_id": self.thread_id,
            "started_at": self.started_at,
            "stop_reason": self.stop_reason,
            "total_events": len(self.events),
            "events": self.events,
        }

    def save(
        self,
        path: Path | str,
        also_copy_to: Optional[Path | str] = None,
    ) -> Path:
        """Зберігає траєкторію у JSON (UTF-8) і опційно дублює в канонічний trajectory.json."""
        payload = self.to_dict()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if also_copy_to is not None:
            canon = Path(also_copy_to)
            canon.parent.mkdir(parents=True, exist_ok=True)
            canon.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return target