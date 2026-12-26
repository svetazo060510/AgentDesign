"""Спостережуваність і метрики: LangSmith-трасування, експорт дерева спанів і зведення запусків."""

from __future__ import annotations

from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Literal
import uuid

import config
from trajectory_logger import TrajectoryLogger

logger = logging.getLogger(__name__)

SpanRunType = Literal["chain", "llm", "tool", "retriever", "prompt"]
DEFAULT_PROJECT_NAME = "hw3-mas-admissions"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return num


def _safe_finite_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _project_name(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_val = (os.getenv("LANGSMITH_PROJECT") or "").strip()
    return env_val or DEFAULT_PROJECT_NAME


def new_run_id() -> str:
    """Генерує стандартний UUIDv4, сумісний і з LangSmith, і з TrajectoryLogger."""
    return str(uuid.uuid4())


def ensure_uuid(value: str | uuid.UUID | None) -> uuid.UUID:
    """Конвертує рядок або UUID у валідний uuid.UUID (або генерує новий)."""
    if isinstance(value, uuid.UUID):
        return value
    if isinstance(value, str) and value.strip():
        return uuid.UUID(value.strip())
    return uuid.uuid4()


def is_langsmith_enabled() -> bool:
    """Повертає True, якщо задано ключ LangSmith і не вимкнено трасування вручну."""
    key = (
        os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or ""
    ).strip()
    if not key:
        return False
    tracing_flag = (
        os.getenv("LANGSMITH_TRACING")
        or os.getenv("LANGCHAIN_TRACING_V2")
        or "true"
    ).strip().lower()
    return tracing_flag not in ("false", "0", "no", "off")


def _install_langsmith_anonymizer() -> bool:
    """Підключає анонімізацію PII до глобального клієнта LangSmith (до першого трасування).

    `get_cached_client(anonymizer=...)` створює спільний клієнт, який далі бере
    langchain-core; усі inputs/outputs traces проходять через `langsmith_replacer`.
    Вимкнути: LANGSMITH_ANONYMIZE_PII=false (не рекомендується).
    """
    if (
        os.getenv("LANGSMITH_ANONYMIZE_PII", "true").strip().lower()
        in ("false", "0", "no", "off")
    ):
        return False
    try:
        from langsmith import run_trees
        from langsmith.anonymizer import create_anonymizer

        import guardrails as gr

        run_trees.get_cached_client(anonymizer=create_anonymizer(gr.langsmith_replacer))
        return True
    except Exception as exc:  # трасування не має ламати роботу застосунку
        logger.warning("Anonymizer LangSmith не підключено: %s", exc)
        return False


def setup_observability(project_name: str | None = None) -> dict[str, Any]:
    """Ініціалізує змінні середовища LangSmith і повертає поточний статус конфігурації."""
    enabled = config.configure_langsmith_env(project_name=project_name)
    anonymizer_on = enabled and _install_langsmith_anonymizer()
    return {
        "langsmith_pii_anonymizer": anonymizer_on,
        "langsmith_enabled": enabled and is_langsmith_enabled(),
        "project": _project_name(project_name),
        "provider": config.get_llm_provider(),
        "model": config.get_active_model_name(),
    }


def build_run_config(
    *,
    thread_id: str,
    run_id: str | uuid.UUID | None = None,
    run_name: str = "fp_mas_run",
    tags: Sequence[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Формує RunnableConfig для LangGraph із єдиним run_id."""
    uid = ensure_uuid(run_id)
    run_id_str = str(uid)
    clean_thread = (thread_id or "default").strip() or "default"

    merged_tags = list(dict.fromkeys(["fp-mas", *(tags or [])]))
    merged_meta: dict[str, Any] = {
        "thread_id": clean_thread,
        "run_id": run_id_str,
        "llm_provider": config.get_llm_provider(),
        "primary_model": config.get_active_model_name(),
    }
    if metadata:
        merged_meta.update(metadata)

    run_config: dict[str, Any] = {
        "configurable": {"thread_id": clean_thread},
        "run_id": uid,
        "run_name": run_name,
        "tags": merged_tags,
        "metadata": merged_meta,
    }
    return run_config, run_id_str


@contextmanager
def trace_span(
    name: str,
    *,
    run_type: SpanRunType = "chain",
    inputs: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
    enabled: bool | None = None,
) -> Generator[Any, None, None]:
    """Обгортає блок коду у спан LangSmith; у разі офлайн-режиму працює як no-op."""
    active = is_langsmith_enabled() if enabled is None else bool(enabled)
    if not active:
        yield None
        return

    from langsmith import trace as ls_trace

    with ls_trace(
        name=name,
        run_type=run_type,
        inputs=dict(inputs or {}),
        metadata=dict(metadata or {}),
        tags=list(tags or []),
    ) as run_tree:
        yield run_tree


# --- Експорт повного дерева спанів із LangSmith ---
def _serialize_dt(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _compute_latency_s(start_time: Any, end_time: Any) -> float | None:
    if isinstance(start_time, datetime) and isinstance(end_time, datetime):
        return round(max(0.0, (end_time - start_time).total_seconds()), 4)
    return None


def _run_to_span_dict(run: Any) -> dict[str, Any]:
    """Нормалізує об'єкт langsmith.schemas.Run у компактний словник спану."""

    def _get(attr: str, default: Any = None) -> Any:
        if isinstance(run, Mapping):
            return run.get(attr, default)
        return getattr(run, attr, default)

    start_raw = _get("start_time")
    end_raw = _get("end_time")
    prompt_tokens = _safe_int(_get("prompt_tokens"), 0)
    completion_tokens = _safe_int(_get("completion_tokens"), 0)
    raw_total = _get("total_tokens")
    total_tokens = (
        _safe_int(raw_total, prompt_tokens + completion_tokens)
        if raw_total is not None
        else (prompt_tokens + completion_tokens)
    )

    run_id = _get("id")
    parent_id = _get("parent_run_id")
    trace_id = _get("trace_id")

    return {
        "run_id": str(run_id) if run_id is not None else "",
        "parent_run_id": str(parent_id) if parent_id is not None else None,
        "trace_id": str(trace_id) if trace_id is not None else None,
        "name": str(_get("name") or ""),
        "run_type": str(_get("run_type") or ""),
        "status": str(_get("status") or "unknown"),
        "start_time": _serialize_dt(start_raw),
        "end_time": _serialize_dt(end_raw),
        "latency_s": _compute_latency_s(start_raw, end_raw),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tags": list(_get("tags") or []),
        "error": _get("error"),
    }


def build_span_tree(spans: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Будує вкладене дерево спанів за parent_run_id без зміни вхідного списку."""
    nodes: dict[str, dict[str, Any]] = {
        str(s["run_id"]): {**s, "children": []} for s in spans if s.get("run_id")
    }
    roots: list[dict[str, Any]] = []
    for s in spans:
        rid = str(s.get("run_id") or "")
        if not rid or rid not in nodes:
            continue
        node = nodes[rid]
        parent_id = s.get("parent_run_id")
        parent_key = str(parent_id) if parent_id is not None else ""
        if parent_key and parent_key in nodes and parent_key != rid:
            nodes[parent_key]["children"].append(node)
        else:
            roots.append(node)
    return roots


def export_langsmith_trace(
    trace_id: str | uuid.UUID,
    *,
    project_name: str | None = None,
    output_path: str | Path | None = None,
    wait_seconds: float = 0.0,
    client: Any | None = None,
) -> dict[str, Any]:
    """Вивантажує всі спани дерева трасування з LangSmith за trace_id/run_id."""
    trace_id_str = str(ensure_uuid(trace_id))
    project = _project_name(project_name)

    if client is None and not is_langsmith_enabled():
        return {
            "status": "disabled",
            "trace_id": trace_id_str,
            "project": project,
            "span_count": 0,
            "spans": [],
            "tree": [],
            "error": (
                "LangSmith трасування вимкнено або відсутній LANGSMITH_API_KEY."
            ),
        }

    if wait_seconds > 0:
        time.sleep(wait_seconds)

    try:
        ls_client = client
        if ls_client is None:
            from langsmith import Client

            ls_client = Client()

        raw_runs = list(
            ls_client.list_runs(trace_id=trace_id_str, project_name=project)
        )
    except Exception as exc:
        logger.warning(
            "Не вдалося вивантажити трейс LangSmith %s: %s", trace_id_str, exc
        )
        return {
            "status": "error",
            "trace_id": trace_id_str,
            "project": project,
            "span_count": 0,
            "spans": [],
            "tree": [],
            "error": f"{type(exc).__name__}: {exc}",
        }

    spans = [_run_to_span_dict(r) for r in raw_runs]
    spans.sort(key=lambda item: (item["start_time"] or "", item["run_id"]))
    tree = build_span_tree(spans)

    total_prompt = sum(s["prompt_tokens"] for s in spans)
    total_completion = sum(s["completion_tokens"] for s in spans)
    by_type = dict(Counter(s["run_type"] for s in spans if s["run_type"]))

    result: dict[str, Any] = {
        "status": "ok" if spans else "not_found",
        "exported_at": _utc_now_iso(),
        "project": project,
        "trace_id": trace_id_str,
        "span_count": len(spans),
        "spans_by_type": by_type,
        "tokens_from_spans": {
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
        },
        "spans": spans,
        "tree": tree,
        "error": (
            None
            if spans
            else "Спани для цього trace_id ще не з'явилися в LangSmith."
        ),
    }

    if output_path is not None:
        save_json_report(result, output_path)
    return result


# --- Зведення метрик запуску та агрегація серії прогонів ---
def build_run_report(
    state: Mapping[str, Any],
    *,
    trajectory: TrajectoryLogger | None = None,
    run_id: str | None = None,
    thread_id: str | None = None,
    status: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Збирає єдиний звіт запуску: run_id, бюджет, агенти, HITL і guardrails."""
    traj_summary = trajectory.summary() if trajectory is not None else {}
    resolved_run_id = run_id or traj_summary.get("run_id") or new_run_id()
    resolved_thread = (
        thread_id
        or traj_summary.get("thread_id")
        or str(state.get("thread_id") or "default")
    )
    resolved_status = (
        status
        or traj_summary.get("status")
        or str(state.get("status") or "completed")
    )
    budget = config.budget_summary(dict(state))

    tool_outputs = list(state.get("run_tool_outputs") or [])
    tool_calls_count = len(tool_outputs)
    cache_hits = sum(1 for item in tool_outputs if item.get("cache_hit"))
    tool_errors = sum(1 for item in tool_outputs if item.get("status") == "error")

    report: dict[str, Any] = {
        "timestamp": _utc_now_iso(),
        "run_id": resolved_run_id,
        "thread_id": resolved_thread,
        "status": resolved_status,
        "provider": config.get_llm_provider(),
        "primary_model": config.get_active_model_name(),
        "langsmith_enabled": is_langsmith_enabled(),
        "langsmith_project": _project_name(),
        "budget": budget,
        "tools": {
            "calls": tool_calls_count,
            "cache_hits": cache_hits,
            "errors": tool_errors,
            "names": [str(item.get("tool", "")) for item in tool_outputs],
        },
        "hitl_status": state.get("hitl_status"),
        "guardrail_flags": list(state.get("guardrail_flags") or []),
        "trajectory": traj_summary,
    }
    if extra:
        report["extra"] = dict(extra)
    return report


def aggregate_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Агрегує серію звітів запусків у зведену статистику."""
    if not reports:
        return {
            "total_runs": 0,
            "status_counts": {},
            "hitl_counts": {},
            "agents_invoked_counts": {},
            "tokens": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tokens_used": 0,
                "usage_missing_count": 0,
            },
            "llm_calls_total": 0,
            "total_cost_usd": 0.0,
            "cost_is_estimate": True,
            "pricing_as_of": config.PRICING_AS_OF,
            "latency_active_s": {"avg": 0.0, "p95": 0.0, "max": 0.0},
        }

    status_counts: Counter[str] = Counter()
    hitl_counts: Counter[str] = Counter()
    agent_counts: Counter[str] = Counter()

    prompt_sum = 0
    completion_sum = 0
    missing_sum = 0
    llm_calls_sum = 0
    cost_sum = 0.0
    durations: list[float] = []

    for rep in reports:
        status_counts[str(rep.get("status") or "unknown")] += 1
        hitl_st = rep.get("hitl_status")
        if hitl_st:
            hitl_counts[str(hitl_st)] += 1

        budget = rep.get("budget") or {}
        prompt_sum += _safe_int(budget.get("prompt_tokens"), 0)
        completion_sum += _safe_int(budget.get("completion_tokens"), 0)
        missing_sum += _safe_int(budget.get("usage_missing_count"), 0)
        llm_calls_sum += _safe_int(budget.get("llm_calls"), 0)
        cost_sum += _safe_finite_float(budget.get("cost_usd"), 0.0)
        durations.append(
            max(0.0, _safe_finite_float(budget.get("elapsed_active_s"), 0.0))
        )

        traj = rep.get("trajectory") or {}
        for agent in traj.get("agents_invoked") or []:
            agent_counts[str(agent)] += 1

    durations.sort()
    p95_idx = min(
        len(durations) - 1, max(0, math.ceil(0.95 * len(durations)) - 1)
    )

    return {
        "total_runs": len(reports),
        "status_counts": dict(status_counts),
        "hitl_counts": dict(hitl_counts),
        "agents_invoked_counts": dict(agent_counts),
        "tokens": {
            "prompt_tokens": prompt_sum,
            "completion_tokens": completion_sum,
            "tokens_used": prompt_sum + completion_sum,
            "usage_missing_count": missing_sum,
        },
        "llm_calls_total": llm_calls_sum,
        "total_cost_usd": round(cost_sum, 6),
        "cost_is_estimate": True,
        "pricing_as_of": config.PRICING_AS_OF,
        "latency_active_s": {
            "avg": round(sum(durations) / len(durations), 4),
            "p95": round(durations[p95_idx], 4),
            "max": round(durations[-1], 4),
        },
    }


def save_json_report(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Зберігає звіт або експорт трейсу у відформатований UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return target


def append_metrics_jsonl(report: Mapping[str, Any], path: str | Path) -> Path:
    """Дописує звіт одного запуску у JSONL-журнал метрик."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(report, ensure_ascii=False, default=str) + "\n")
    return target

