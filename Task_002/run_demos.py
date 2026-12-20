"""Прогін усіх реалізацій (LangGraph, CrewAI, Google ADK, deepeval, DeepTeam) та експорт trace."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from langsmith import Client

from adk_mas import run_adk_demo
from config import configure_langsmith, get_model_candidates, is_transient_error
from crewai_mas import run_crewai_demo
from evals_redteam import run_deepeval_suite, run_deepteam_redteam
from guardrails import redact_sensitive_output
from langgraph_mas import DEFAULT_STATE_DB_PATH, run_langgraph_demo

DEMO_QUERY = (
    "Проаналізуй продажі за 2026-Q1 по регіонах West і Central: "
    "завантаж дані, обчисли виручку та середній чек, вияви аномальні значення, "
    "сформуй короткий висновок українською та передай дашборд на експорт (pdf)."
)
RESULTS_PATH = Path("demo_results.json")
DOCS_DIR = Path("docs")


def count_loc(path: Path) -> int:
    """Рахує LOC за єдиною методикою: непорожні рядки без однорядкових коментарів #."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))


def collect_loc_metrics() -> dict[str, int]:
    """Збирає LOC для файлів оркестрації та спільних модулів."""
    return {
        "langgraph_mas.py": count_loc(Path("langgraph_mas.py")),
        "crewai_mas.py": count_loc(Path("crewai_mas.py")),
        "adk_mas.py": count_loc(Path("adk_mas.py")),
        "mcp_server.py": count_loc(Path("mcp_server.py")),
        "guardrails.py": count_loc(Path("guardrails.py")),
        "config.py": count_loc(Path("config.py")),
        "domain.py": count_loc(Path("domain.py")),
        "mcp_bridge.py": count_loc(Path("mcp_bridge.py")),
    }


def _sanitize_obj(obj: Any) -> Any:
    """Очищує рядкові значення від секретів і PII перед збереженням trace JSON (структура JSON не змінюється)."""
    if isinstance(obj, str):
        return redact_sensitive_output(obj)[0]
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_obj(v) for v in obj]
    return obj


LANGGRAPH_ROOT_NAME = "langgraph_sales_dashboard"
CREWAI_ROOT_NAME = "crewai_sales_dashboard"


def _run_metadata(run: Any) -> dict[str, Any]:
    return (getattr(run, "extra", None) or {}).get("metadata", {}) or {}


def _span_record(run: Any) -> dict[str, Any]:
    """Стисле санітизоване представлення span: без вхідних/вихідних даних (розмір і чутливість)."""
    start, end = getattr(run, "start_time", None), getattr(run, "end_time", None)
    meta = _run_metadata(run)
    return {
        "id": str(run.id),
        "parent_run_id": str(run.parent_run_id) if getattr(run, "parent_run_id", None) else None,
        "name": run.name,
        "run_type": run.run_type,
        "status": run.status,
        "node": meta.get("langgraph_node"),
        "start_time": start.isoformat() if start else None,
        "latency_s": round((end - start).total_seconds(), 3) if start and end else None,
        "prompt_tokens": getattr(run, "prompt_tokens", None),
        "completion_tokens": getattr(run, "completion_tokens", None),
        "total_tokens": getattr(run, "total_tokens", None),
        "error": (str(run.error)[:200] if getattr(run, "error", None) else None),
    }


def _trace_payload(client: Client, root: Any) -> dict[str, Any]:
    """Повне дерево одного trace: кореневий run + усі дочірні spans (вузли, LLM, tools)."""
    runs = list(client.list_runs(trace_id=root.trace_id, limit=100))
    spans = sorted((_span_record(r) for r in runs), key=lambda x: x["start_time"] or "")
    meta = _run_metadata(root)
    return {
        "trace_id": str(root.trace_id),
        "root_name": root.name,
        "thread_id": meta.get("thread_id"),
        "phase": meta.get("phase"),
        "status": root.status,
        "span_count": len(spans),
        "llm_spans": sum(1 for s in spans if s["run_type"] == "llm"),
        "tool_spans": sum(1 for s in spans if s["run_type"] == "tool"),
        "nodes": sorted({s["node"] for s in spans if s["node"]}),
        "total_tokens": sum((s["total_tokens"] or 0) for s in spans if s["run_type"] == "llm"),
        "spans": spans,
    }


def _find_roots(client: Client, project_name: str, name: str, thread_id: Optional[str] = None) -> list[Any]:
    """Кореневі runs за ім'ям (і за thread_id для LangGraph), від найстарішого до найновішого."""
    roots = [
        r
        for r in client.list_runs(project_name=project_name, is_root=True, limit=100)
        if r.name == name and (thread_id is None or _run_metadata(r).get("thread_id") == thread_id)
    ]
    return sorted(roots, key=lambda r: r.start_time)


def export_langsmith_traces(
    project_name: str = "Task_002_Sales_Dashboard",
    langgraph_thread_id: Optional[str] = None,
    wait_attempts: int = 6,
) -> dict[str, Any]:
    """Вивантажує з LangSmith повні дерева trace для LangGraph (pause + resume одного thread) і CrewAI.

    Корені вибираються за явним ім'ям run (а не «останній root»), тому LLM-виклики deepeval/DeepTeam не потрапляють у вибірку.
    """
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {"project": project_name, "langgraph": None, "crewai": None, "warnings": []}
    if not (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")):
        info["note"] = "LANGSMITH_API_KEY не задано — експорт пропущено."
        return info

    try:
        client = Client()
        lg_roots: list[Any] = []
        cr_roots: list[Any] = []
        for _ in range(wait_attempts):  # LangSmith приймає runs асинхронно
            lg_roots = _find_roots(client, project_name, LANGGRAPH_ROOT_NAME, langgraph_thread_id)
            cr_roots = _find_roots(client, project_name, CREWAI_ROOT_NAME)
            if len(lg_roots) >= 2 and cr_roots and all(r.end_time for r in [*lg_roots[-2:], cr_roots[-1]]):
                break
            time.sleep(5)

        if lg_roots:
            runs = [_trace_payload(client, r) for r in lg_roots[-2:]]
            payload = {"description": "Два runs одного thread: пауза на HITL і resume", "runs": runs}
            path = DOCS_DIR / "trace_langgraph.json"
            path.write_text(json.dumps(_sanitize_obj(payload), ensure_ascii=False, indent=2), encoding="utf-8")
            info["langgraph"] = str(path)
            if len(runs) < 2:
                info["warnings"].append("LangGraph: знайдено лише один run (немає пари pause + resume).")
            if any(r["span_count"] < 5 for r in runs):
                info["warnings"].append("LangGraph: підозріло мало spans у trace.")
        else:
            info["warnings"].append(f"LangGraph: не знайдено root run '{LANGGRAPH_ROOT_NAME}'.")

        if cr_roots:
            run = _trace_payload(client, cr_roots[-1])
            path = DOCS_DIR / "trace_crewai.json"
            path.write_text(json.dumps(_sanitize_obj(run), ensure_ascii=False, indent=2), encoding="utf-8")
            info["crewai"] = str(path)
            if run["tool_spans"] == 0:
                info["warnings"].append("CrewAI: у trace немає spans MCP-інструментів.")
            if run["total_tokens"] == 0:
                info["warnings"].append("CrewAI: LLM-виклики не трасуються окремо (токени беремо з token_usage результату).")
        else:
            info["warnings"].append(f"CrewAI: не знайдено root run '{CREWAI_ROOT_NAME}'.")
    except Exception as exc:
        info["error"] = f"Не вдалося вивантажити з LangSmith: {exc}"
    return info


async def main(skip_evals: bool = False, skip_crewai: bool = False, skip_adk: bool = False) -> None:
    configure_langsmith()
    if DEFAULT_STATE_DB_PATH.exists():
        DEFAULT_STATE_DB_PATH.unlink()

    print("=== 1. LangGraph MAS (HITL approve) ===")
    lg_approve = await run_langgraph_demo(
        DEMO_QUERY,
        thread_id=f"lg-approve-{uuid.uuid4()}",
        decision="approve",
    )
    print(
        f"LangGraph approve: status={lg_approve['status']}, tokens={lg_approve['tokens_used']}, llm_calls={lg_approve['llm_calls']}, "
        f"cost=${lg_approve['cost_usd']}, mcp={lg_approve['mcp_calls']}, blocked={lg_approve['blocked_calls']}"
    )

    async def _cooldown(seconds: int, next_label: str) -> None:
        print(f"Пауза {seconds} с перед «{next_label}» (ліміт Free Tier 15 RPM)...")
        await asyncio.sleep(seconds)

    async def _run_with_429_retry(coro_factory, label: str, wait_s: int = 62):
        for attempt in range(3):
            try:
                return await coro_factory()
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = is_transient_error(exc)
                if attempt < 2 and is_transient:
                    delay = 25 if ("503" in msg or "unavailable" in msg) else wait_s
                    print(f"[{label}] Тимчасова помилка API (429/503) — чекаю {delay} с і повторюю спробу ({attempt + 2}/3)...")
                    await asyncio.sleep(delay)
                    continue
                raise

    await _cooldown(30, "LangGraph HITL reject")
    print("=== 2. LangGraph MAS (HITL reject) ===")
    lg_reject = await _run_with_429_retry(
        lambda: run_langgraph_demo(
            DEMO_QUERY,
            thread_id=f"lg-reject-{uuid.uuid4()}",
            decision="reject",
        ),
        "LangGraph reject",
    )
    print(f"LangGraph reject: status={lg_reject['status']}, export={lg_reject['export_result']}")

    crewai_res: dict[str, Any] = {}
    if not skip_crewai:
        await _cooldown(45, "CrewAI MAS")
        print("=== 3. CrewAI MAS (Process.sequential) ===")
        crewai_res = await _run_with_429_retry(
            lambda: asyncio.to_thread(run_crewai_demo, DEMO_QUERY, approval_fn=lambda _: True),
            "CrewAI",
        )
        print(f"CrewAI: status={crewai_res['status']}, tokens={crewai_res['tokens_used']}, cost=${crewai_res['cost_usd']}, mcp={crewai_res['mcp_calls']}, blocked={crewai_res['blocked_calls']}")

    adk_res: dict[str, Any] = {}
    if not skip_adk:
        await _cooldown(55, "Google ADK MAS")
        print("=== 4. Google ADK MAS (SequentialAgent + McpToolset) ===")
        adk_res = await _run_with_429_retry(
            lambda: run_adk_demo(DEMO_QUERY, approval_fn=lambda _: True),
            "Google ADK",
        )
        print(f"Google ADK: status={adk_res['status']}, tokens={adk_res['tokens_used']}, cost=${adk_res['cost_usd']}, mcp={adk_res['mcp_calls']}, blocked={adk_res['blocked_calls']}")

    eval_res: dict[str, Any] = {}
    redteam_res: dict[str, Any] = {}
    if not skip_evals:
        await _cooldown(45, "deepeval")
        print("=== 5. Бонус: deepeval (5 тест-кейсів) ===")
        try:
            eval_res = await _run_with_429_retry(
                lambda: asyncio.to_thread(run_deepeval_suite, lg_approve.get("final_answer") or ""),
                "deepeval",
            )
            print(f"deepeval: {eval_res['passed_cases']}/{eval_res['total_cases']} passed")
        except Exception as exc:
            eval_res = {"error": str(exc)}
            print(f"deepeval error: {exc}")

        await _cooldown(45, "DeepTeam")
        print("=== 6. Бонус: DeepTeam (3 вразливості x 3 атаки) ===")
        try:
            redteam_res = await asyncio.to_thread(run_deepteam_redteam)
            print(f"DeepTeam: total_attacks={redteam_res.get('total_attacks')}")
        except Exception as exc:
            redteam_res = {"error": str(exc)}
            print(f"DeepTeam error: {exc}")

    await asyncio.sleep(3)
    traces = export_langsmith_traces(langgraph_thread_id=lg_approve["thread_id"])
    if traces.get("error"):
        print(f"[ПОМИЛКА] {traces['error']}")
    for warning in traces.get("warnings", []):
        print(f"[УВАГА] {warning}")

    summary = {
        "model": get_model_candidates()[0],
        "query": DEMO_QUERY,
        "loc": collect_loc_metrics(),
        "langgraph_approve": lg_approve,
        "langgraph_reject": lg_reject,
        "crewai": crewai_res,
        "google_adk": adk_res,
        "deepeval": eval_res,
        "deepteam": redteam_res,
        "traces": traces,
    }
    RESULTS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Збережено {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-evals", action="store_true", help="Пропустити deepeval і DeepTeam")
    parser.add_argument("--skip-crewai", action="store_true", help="Пропустити CrewAI")
    parser.add_argument("--skip-adk", action="store_true", help="Пропустити Google ADK")
    args = parser.parse_args()
    asyncio.run(main(skip_evals=args.skip_evals, skip_crewai=args.skip_crewai, skip_adk=args.skip_adk))