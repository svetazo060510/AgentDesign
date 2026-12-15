"""Прогін усіх реалізацій (LangGraph, CrewAI, Google ADK, deepeval, DeepTeam) та експорт trace."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

from langsmith import Client

from adk_mas import run_adk_demo
from config import configure_langsmith, get_model_candidates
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
    }


def _sanitize_obj(obj: Any) -> Any:
    """Очищує словники/рядки від потенційних секретів перед збереженням trace JSON."""
    text = json.dumps(obj, ensure_ascii=False, default=str)
    redacted, _ = redact_sensitive_output(text)
    return json.loads(redacted)


def export_langsmith_traces(project_name: str = "Task_002_Sales_Dashboard") -> dict[str, Any]:
    """Витягує останні root-трейси LangGraph і CrewAI з LangSmith у docs/trace_*.json."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {"project": project_name, "langgraph": None, "crewai": None}
    if not (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")):
        info["note"] = "LANGSMITH_API_KEY не задано — експорт пропущено."
        return info

    try:
        client = Client()
        runs = list(client.list_runs(project_name=project_name, is_root=True, limit=10))
        lg_run = next((r for r in runs if "crewai" not in (r.name or "").lower()), None)
        cr_run = next((r for r in runs if "crewai" in (r.name or "").lower()), None)

        for label, run, fname in (
            ("langgraph", lg_run, "trace_langgraph.json"),
            ("crewai", cr_run, "trace_crewai.json"),
        ):
            if run is None:
                continue
            children = list(client.list_runs(trace_id=run.trace_id))
            payload = {
                "trace_id": str(run.trace_id),
                "run_name": run.name,
                "status": run.status,
                "total_tokens": getattr(run, "total_tokens", None),
                "spans": [
                    {
                        "name": c.name,
                        "run_type": c.run_type,
                        "status": c.status,
                        "total_tokens": getattr(c, "total_tokens", None),
                    }
                    for c in children[:25]
                ],
            }
            out_path = DOCS_DIR / fname
            out_path.write_text(json.dumps(_sanitize_obj(payload), ensure_ascii=False, indent=2), encoding="utf-8")
            info[label] = str(out_path)
    except Exception as exc:
        info["error"] = f"Не вдалося вивантажити з LangSmith: {exc}"
    return info


async def main(skip_evals: bool = False) -> None:
    configure_langsmith()
    if DEFAULT_STATE_DB_PATH.exists():
        DEFAULT_STATE_DB_PATH.unlink()

    print("=== 1. LangGraph MAS (HITL approve) ===")
    lg_approve = await run_langgraph_demo(
        DEMO_QUERY,
        thread_id=f"lg-approve-{uuid.uuid4()}",
        decision="approve",
    )
    print(f"LangGraph approve: status={lg_approve['status']}, tokens={lg_approve['tokens_used']}, cost=${lg_approve['cost_usd']}, mcp={lg_approve['mcp_calls']}")

    await asyncio.sleep(3)
    print("=== 2. LangGraph MAS (HITL reject) ===")
    lg_reject = await run_langgraph_demo(
        DEMO_QUERY,
        thread_id=f"lg-reject-{uuid.uuid4()}",
        decision="reject",
    )
    print(f"LangGraph reject: status={lg_reject['status']}, export={lg_reject['export_result']}")

    await asyncio.sleep(5)
    print("=== 3. CrewAI MAS (Process.sequential) ===")
    crewai_res = await asyncio.to_thread(run_crewai_demo, DEMO_QUERY, approval_fn=lambda _: True)
    print(f"CrewAI: status={crewai_res['status']}, tokens={crewai_res['tokens_used']}, cost=${crewai_res['cost_usd']}, mcp={crewai_res['mcp_calls']}")

    await asyncio.sleep(5)
    print("=== 4. Google ADK MAS (SequentialAgent + McpToolset) ===")
    adk_res = await run_adk_demo(DEMO_QUERY, approval_fn=lambda _: True)
    print(f"Google ADK: status={adk_res['status']}, tokens={adk_res['tokens_used']}, cost=${adk_res['cost_usd']}, mcp={adk_res['mcp_calls']}")

    eval_res: dict[str, Any] = {}
    redteam_res: dict[str, Any] = {}
    if not skip_evals:
        await asyncio.sleep(5)
        print("=== 5. Бонус: deepeval (5 тест-кейсів) ===")
        try:
            eval_res = await asyncio.to_thread(run_deepeval_suite, lg_approve.get("final_answer") or "")
            print(f"deepeval: {eval_res['passed_cases']}/{eval_res['total_cases']} passed")
        except Exception as exc:
            eval_res = {"error": str(exc)}
            print(f"deepeval error: {exc}")

        await asyncio.sleep(5)
        print("=== 6. Бонус: DeepTeam (3 вразливості x 3 атаки) ===")
        try:
            redteam_res = await asyncio.to_thread(run_deepteam_redteam)
            print(f"DeepTeam: total_attacks={redteam_res.get('total_attacks')}")
        except Exception as exc:
            redteam_res = {"error": str(exc)}
            print(f"DeepTeam error: {exc}")

    await asyncio.sleep(3)
    traces = export_langsmith_traces()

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
    args = parser.parse_args()
    asyncio.run(main(skip_evals=args.skip_evals))
