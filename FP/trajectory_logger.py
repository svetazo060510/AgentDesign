"""Логер траєкторій мультиагентної системи з атрибуцією за agent_name."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any
import uuid

import guardrails as gr

MAX_STR_LEN = 600
MAX_LIST_ITEMS = 20
MAX_DEPTH = 4


def _utc_now_iso() -> str:
    """Повертає поточний UTC-час у форматі ISO-8601."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Ключі, значення яких — персональні дані заявника: у логах завжди маскуються.
PII_KEYS: frozenset[str] = gr.PII_KEY_NAMES


def _mask_pii(text: str) -> str:
    """Маскує PII та секрети у рядках траєкторії (єдина реалізація з guardrails)."""
    return gr.mask_pii_for_logs(text)


def _is_pii_key(key: Any) -> bool:
    """Повертає True, якщо ключ належить до PII_KEYS або має префікс applicant_."""
    low = str(key).lower()
    return low in PII_KEYS or low.startswith("applicant_")


def _sanitize(
    value: Any,
    max_str_len: int = MAX_STR_LEN,
    depth: int = 0,
    seen: set[int] | None = None,
) -> Any:
    """Готує дані до безпечної JSON-серіалізації та обмежує розмір значень."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        value = _mask_pii(value)
        limit = max(1, int(max_str_len))
        if len(value) <= limit:
            return value
        return f"{value[:limit]}... [truncated {len(value) - limit} chars]"
    if depth >= MAX_DEPTH:
        return _sanitize(
            str(value), max_str_len=max_str_len, depth=MAX_DEPTH, seen=seen
        )

    active_seen = seen if seen is not None else set()
    obj_id = id(value)
    if obj_id in active_seen:
        return "<circular_ref>"

    if isinstance(value, Mapping):
        active_seen.add(obj_id)
        try:
            return {
                str(k): (
                    "[REDACTED]"
                    if _is_pii_key(k) and v not in (None, "")
                    else _sanitize(
                        v, max_str_len=max_str_len, depth=depth + 1, seen=active_seen
                    )
                )
                for k, v in value.items()
            }
        finally:
            active_seen.discard(obj_id)

    if isinstance(value, (list, tuple, set, frozenset)):
        active_seen.add(obj_id)
        try:
            items = list(value)
            clipped = [
                _sanitize(
                    v, max_str_len=max_str_len, depth=depth + 1, seen=active_seen
                )
                for v in items[:MAX_LIST_ITEMS]
            ]
            if len(items) > MAX_LIST_ITEMS:
                clipped.append(f"... [{len(items) - MAX_LIST_ITEMS} more items]")
            return clipped
        finally:
            active_seen.discard(obj_id)

    return _sanitize(
        str(value), max_str_len=max_str_len, depth=depth + 1, seen=active_seen
    )


@dataclass(slots=True)
class TrajectoryEvent:
    """Окрема подія в траєкторії виконання MAS."""

    step: int
    timestamp: str
    elapsed_s: float
    agent_name: str
    event_type: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "elapsed_s": self.elapsed_s,
            "agent_name": self.agent_name,
            "event_type": self.event_type,
            "details": _sanitize(self.details),
        }


class TrajectoryLogger:
    """Фіксує хронологію кроків усіх агентів у межах одного запуску запиту."""

    def __init__(
        self,
        thread_id: str = "default",
        user_query: str = "",
        run_id: str | None = None,
    ) -> None:
        self.run_id: str = run_id or uuid.uuid4().hex[:12]
        self.thread_id: str = (thread_id or "default").strip() or "default"
        self.user_query: str = user_query
        self.started_at: str = _utc_now_iso()
        self.finished_at: str | None = None
        self.status: str = "in_progress"
        self.final_answer: str | None = None
        self.budget: dict[str, Any] = {}
        self.events: list[TrajectoryEvent] = []
        self._t0: float = time.monotonic()
        self._duration_s: float | None = None

    @property
    def duration_s(self) -> float:
        """Повертає тривалість запуску в секундах (зафіксовану або поточну)."""
        if self._duration_s is not None:
            return self._duration_s
        return round(max(0.0, time.monotonic() - self._t0), 4)

    def log_event(
        self,
        agent_name: str,
        event_type: str,
        details: Mapping[str, Any] | None = None,
    ) -> TrajectoryEvent:
        """Додає подію до траєкторії з номером кроку та часовою міткою."""
        clean_agent = (
            agent_name.strip() if isinstance(agent_name, str) else ""
        ) or "system"
        clean_type = (
            event_type.strip() if isinstance(event_type, str) else ""
        ) or "info"
        sanitized_details = _sanitize(details or {})
        if not isinstance(sanitized_details, dict):
            sanitized_details = {"value": sanitized_details}
        event = TrajectoryEvent(
            step=len(self.events) + 1,
            timestamp=_utc_now_iso(),
            elapsed_s=round(max(0.0, time.monotonic() - self._t0), 4),
            agent_name=clean_agent,
            event_type=clean_type,
            details=sanitized_details,
        )
        self.events.append(event)
        return event

    def log_route(
        self,
        agent_name: str,
        target: str,
        reason: str = "",
        mode: str = "llm",
    ) -> TrajectoryEvent:
        """Логує рішення маршрутизатора (Supervisor)."""
        return self.log_event(
            agent_name=agent_name,
            event_type="route",
            details={"target": target, "reason": reason, "mode": mode},
        )

    def log_tool_call(
        self,
        agent_name: str,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        cache_hit: bool = False,
    ) -> TrajectoryEvent:
        """Логує виклик інструмента конкретним агентом."""
        return self.log_event(
            agent_name=agent_name,
            event_type="tool_call",
            details={
                "tool": tool_name,
                "args": dict(args or {}),
                "cache_hit": cache_hit,
            },
        )

    def log_tool_result(
        self,
        agent_name: str,
        tool_name: str,
        status: str,
        summary: Any = None,
        error: str | None = None,
    ) -> TrajectoryEvent:
        """Логує результат виконання інструмента."""
        payload: dict[str, Any] = {"tool": tool_name, "status": status}
        if summary is not None:
            payload["summary"] = summary
        if error:
            payload["error"] = error
        return self.log_event(
            agent_name=agent_name,
            event_type="tool_result",
            details=payload,
        )

    def log_guardrail(
        self,
        agent_name: str,
        stage: str,
        allowed: bool,
        reason: str = "",
    ) -> TrajectoryEvent:
        """Логує спрацювання перевірки безпеки (input / tool / output)."""
        return self.log_event(
            agent_name=agent_name,
            event_type="guardrail",
            details={"stage": stage, "allowed": allowed, "reason": reason},
        )

    def log_hitl(
        self,
        agent_name: str,
        action: str,
        decision: str,
        action_fingerprint: str = "",
    ) -> TrajectoryEvent:
        """Логує запит або рішення Human-in-the-Loop."""
        return self.log_event(
            agent_name=agent_name,
            event_type="hitl",
            details={
                "action": action,
                "decision": decision,
                "fingerprint": action_fingerprint,
            },
        )

    def finish(
        self,
        status: str = "completed",
        final_answer: str | None = None,
        budget: Mapping[str, Any] | None = None,
    ) -> None:
        """Фіксує завершення запуску, фінальний статус та підсумок бюджету."""
        self.status = status
        self.finished_at = _utc_now_iso()
        self._duration_s = round(max(0.0, time.monotonic() - self._t0), 4)
        if final_answer is not None:
            self.final_answer = final_answer
        if budget is not None:
            sanitized_budget = _sanitize(budget)
            self.budget = (
                sanitized_budget
                if isinstance(sanitized_budget, dict)
                else {"value": sanitized_budget}
            )

    def summary(self) -> dict[str, Any]:
        """Повертає компактну статистику по агентах і типах подій."""
        by_agent = dict(Counter(e.agent_name for e in self.events))
        by_event = dict(Counter(e.event_type for e in self.events))
        return {
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "status": self.status,
            "total_steps": len(self.events),
            "duration_s": self.duration_s,
            "agents_invoked": list(by_agent.keys()),
            "steps_by_agent": by_agent,
            "steps_by_event": by_event,
        }

    def to_dict(self) -> dict[str, Any]:
        """Серіалізує повну траєкторію в словник із безпечним обмеженням тексту."""
        return {
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "user_query": _sanitize(self.user_query, max_str_len=MAX_STR_LEN * 2),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "duration_s": self.duration_s,
            "budget": _sanitize(self.budget),
            "summary": self.summary(),
            "final_answer": (
                None
                if self.final_answer is None
                else _sanitize(self.final_answer, max_str_len=MAX_STR_LEN * 4)
            ),
            "events": [e.to_dict() for e in self.events],
        }

    def save_json(self, path: str | Path) -> Path:
        """Зберігає повну траєкторію у відформатований JSON-файл."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return target

    def append_jsonl(self, path: str | Path) -> Path:
        """Дописує траєкторію одним рядком у JSONL-журнал."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(self.to_dict(), ensure_ascii=False, default=str)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return target

