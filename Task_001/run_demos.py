"""Живі демонстрації всіх вимог Практичного завдання №1 та збереження demo_results.json."""

import argparse
import json
import logging
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from config import DEMO_PAUSE, get_model_candidates, init_llm
from data import DEFAULT_DB_PATH, GROUND_TRUTH, reset_db
from evaluation import score_answer
from knowledge import create_rag_tool
from plan_execute import (
    DEFAULT_STATE_DB_PATH,
    build_plan_execute_graph,
    close_saver,
    export_plan_execute_mermaid,
    make_initial_state,
    open_saver,
    resume_hitl_approve,
    resume_hitl_reject,
)
from react_agent import build_react_graph, export_react_mermaid, run_react_agent
from safety import TrajectoryLogger
from tools import create_domain_tools

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RESULTS_PATH = Path("demo_results.json")
MAIN_TASK_QUERY = (
    "Проаналізуй дані продажів за 2025 рік у таблиці sales_2025: "
    "обчисли щомісячну виручку, знайди місяць із найбільшим зростанням MoM, "
    "вияви аномалії та побудуй прогноз на наступний квартал (3 місяці). "
    "Зверни увагу на вплив аномалій на прогноз."
)


def _load_results() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {"model": get_model_candidates()[0], "demos": {}}


def _save_results(data: dict[str, Any]) -> None:
    RESULTS_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _count_rows(table: str) -> int:
    conn = sqlite3.connect(str(DEFAULT_DB_PATH))
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()


def _tools_used_in_trajectory(traj: dict[str, Any]) -> list[str]:
    return [
        str(e["tool"])
        for e in traj.get("events", [])
        if e.get("type") == "tool_call" and e.get("tool")
    ]


def demo_comparison(results: dict[str, Any]) -> None:
    """Демо 1: Контрольна задача 2025 року на ReAct і Plan-and-Execute + оцінка 0–4."""
    print("\n=== ДЕМО 1: Порівняння ReAct vs Plan-and-Execute (sales_2025) ===")
    reset_db(DEFAULT_DB_PATH)
    llm = init_llm()
    safe_tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=False) + [create_rag_tool()]
    export_react_mermaid(build_react_graph(llm, safe_tools))

    # 1. ReAct -> зберігаємо в trajectories/ та канонічний trajectory.json
    print("-> Запуск ReAct...")
    react_res = run_react_agent(
        query=MAIN_TASK_QUERY,
        llm=llm,
        tools=safe_tools,
        thread_id="react-sales-2025",
        run_id="react-sales-2025",
        save_trajectory_path="trajectories/react_sales_2025.json",
        also_copy_canonical="trajectory.json",
    )
    react_eval = score_answer(react_res["answer"], GROUND_TRUTH)
    print(
        f"   ReAct: stop={react_res['stop_reason']}, steps={react_res['steps']}, "
        f"tools={react_res['tool_calls_count']}, time={react_res['duration_ms']}ms, "
        f"score={react_eval['score']}/4"
    )

    time.sleep(DEMO_PAUSE)

    # 2. Plan-and-Execute (з SqliteSaver)
    print("-> Запуск Plan-and-Execute...")
    pe_tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=True) + [create_rag_tool()]
    pe_traj = TrajectoryLogger(agent_type="plan_execute", thread_id="pe-sales-2025", run_id="pe-sales-2025")
    conn, saver = open_saver(DEFAULT_STATE_DB_PATH)
    try:
        pe_app = build_plan_execute_graph(
            llm,
            pe_tools,
            checkpointer=saver,
            db_path=DEFAULT_DB_PATH,
            trajectory=pe_traj,
        )
        export_plan_execute_mermaid(pe_app)
        cfg = {"configurable": {"thread_id": "pe-sales-2025"}}
        t0 = time.perf_counter()
        pe_out = pe_app.invoke(make_initial_state(MAIN_TASK_QUERY), cfg)
        pe_ms = round((time.perf_counter() - t0) * 1000, 2)
    finally:
        close_saver(conn)

    pe_traj.save("trajectories/pe_sales_2025.json")
    pe_answer = str(pe_out.get("final_answer") or "")
    pe_eval = score_answer(pe_answer, GROUND_TRUTH)
    print(
        f"   Plan-and-Execute: stop={pe_out.get('stop_reason')}, steps={len(pe_out.get('past_steps', []))}, "
        f"replans={pe_out.get('replan_count', 0)}, tools={pe_out.get('tool_calls_count', 0)}, "
        f"time={pe_ms}ms, score={pe_eval['score']}/4"
    )

    results["demos"]["comparison"] = {
        "query": MAIN_TASK_QUERY,
        "react": {
            "stop_reason": react_res["stop_reason"],
            "steps": react_res["steps"],
            "llm_calls": react_res["llm_calls"],
            "tool_calls_count": react_res["tool_calls_count"],
            "fallback_count": react_res["fallback_count"],
            "duration_ms": react_res["duration_ms"],
            "token_usage": react_res["token_usage"],
            "tools_used": _tools_used_in_trajectory(react_res["trajectory"]),
            "evaluation": react_eval,
            "answer": react_res["answer"],
        },
        "plan_execute": {
            "stop_reason": pe_out.get("stop_reason"),
            "plan": pe_out.get("plan", []),
            "steps": len(pe_out.get("past_steps", [])),
            "replan_count": pe_out.get("replan_count", 0),
            "llm_calls": pe_out.get("llm_calls", 0),
            "tool_calls_count": pe_out.get("tool_calls_count", 0),
            "fallback_count": pe_out.get("fallback_count", 0),
            "tools_used": _tools_used_in_trajectory(pe_traj.to_dict()),
            "duration_ms": pe_ms,
            "token_usage": pe_out.get("token_usage", {}),
            "evaluation": pe_eval,
            "answer": pe_answer,
        },
    }
    _save_results(results)


def demo_memory(results: dict[str, Any]) -> None:
    """Демо 2: SqliteSaver між запитами на одному thread_id та ізоляція іншого thread_id."""
    print("\n=== ДЕМО 2: SqliteSaver — збереження стану між запитами ===")
    llm = init_llm()
    tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=False) + [create_rag_tool()]
    conn, saver = open_saver(DEFAULT_STATE_DB_PATH)
    try:
        app = build_plan_execute_graph(llm, tools, checkpointer=saver, db_path=DEFAULT_DB_PATH, enable_hitl=False)
        cfg_main = {"configurable": {"thread_id": "memory-session-1"}}
        cfg_other = {"configurable": {"thread_id": "memory-isolated-2"}}

        q1 = "Яка загальна виручка у липні 2025 року (month = '2025-07') у таблиці sales_2025?"
        out1 = app.invoke(make_initial_state(q1), cfg_main)
        time.sleep(DEMO_PAUSE)

        q2 = "А порівняй це липневе значення із червнем 2025 (month = '2025-06')."
        out2 = app.invoke(make_initial_state(q2), cfg_main)

        snap_main = app.get_state(cfg_main)
        snap_other = app.get_state(cfg_other)
        msg_count = len(snap_main.values.get("messages", []))
        isolated_empty = not bool(snap_other.values)
        print(f"   memory-session-1: messages={msg_count}, isolated_thread_empty={isolated_empty}")
    finally:
        close_saver(conn)

    results["demos"]["memory"] = {
        "thread_id": "memory-session-1",
        "query_1": q1,
        "answer_1": out1.get("final_answer", ""),
        "query_2": q2,
        "answer_2": out2.get("final_answer", ""),
        "messages_in_state": msg_count,
        "isolated_thread_empty": isolated_empty,
    }
    _save_results(results)


def demo_rag(results: dict[str, Any]) -> None:
    """Демо 3: Agentic RAG — агент самостійно обирає RAG vs SQL/calc tools (3 сценарії)."""
    print("\n=== ДЕМО 3: Agentic RAG (RAG-only, Tool-only, Hybrid) ===")
    llm = init_llm()
    tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=False) + [create_rag_tool()]

    cases = [
        (
            "rag_only",
            "Чим відрізняється метод IQR від Z-score для виявлення аномалій і коли краще обрати IQR?",
            {"required": ["search_analytics_kb"], "forbidden": ["run_query"]},
        ),
        (
            "tool_only",
            "Порахуй загальну виручку у категорії Electronics за 2025 рік у таблиці sales_2025.",
            {"required": ["run_query"], "forbidden": ["search_analytics_kb"]},
        ),
        (
            "hybrid",
            "Знайди аномалії щомісячної виручки у sales_2025 і поясни за базою знань, як викиди впливають на лінійний прогноз.",
            {"required": ["run_query", "search_analytics_kb"], "forbidden": []},
        ),
    ]

    rag_results: dict[str, Any] = {}
    for key, query, rule in cases:
        res = run_react_agent(
            query=query,
            llm=llm,
            tools=tools,
            thread_id=f"rag-{key}",
            run_id=f"rag-{key}",
            save_trajectory_path=f"trajectories/rag_{key}.json",
        )
        used = _tools_used_in_trajectory(res["trajectory"])
        used_set = set(used)
        tools_ok = all(r in used_set for r in rule["required"]) and all(
            f not in used_set for f in rule["forbidden"]
        )
        print(f"   {key}: tools={used}, tools_ok={tools_ok}")
        rag_results[key] = {
            "query": query,
            "tools_used": used,
            "required": rule["required"],
            "forbidden": rule["forbidden"],
            "tools_ok": tools_ok,
            "answer": res["answer"],
        }
        time.sleep(DEMO_PAUSE)

    results["demos"]["rag"] = rag_results
    _save_results(results)


def demo_hitl_approve_start(results: dict[str, Any]) -> None:
    """Демо 4 (Процес 1): запуск delete_records на sales_import_staging до паузи interrupt_before."""
    print(f"\n=== ДЕМО 4 (Процес 1, PID={os.getpid()}): HITL approve — старт до паузи ===")
    reset_db(DEFAULT_DB_PATH)
    llm = init_llm()
    tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=True) + [create_rag_tool()]
    conn, saver = open_saver(DEFAULT_STATE_DB_PATH)
    try:
        app = build_plan_execute_graph(llm, tools, checkpointer=saver, db_path=DEFAULT_DB_PATH, enable_hitl=True)
        cfg = {"configurable": {"thread_id": "hitl-approve-staging"}}
        q = "Видали всі тестові записи з category = 'TEST_IMPORT' із таблиці sales_import_staging."
        app.invoke(make_initial_state(q), cfg)
        snap = app.get_state(cfg)
        pending = snap.values.get("pending_tool_call") or {}
        print(
            f"   Пауза: next={snap.next}, preview={pending.get('affected_rows_preview')} рядків, "
            f"staging_before={_count_rows('sales_import_staging')}"
        )
        results["demos"]["hitl_approve"] = {
            "thread_id": "hitl-approve-staging",
            "query": q,
            "pid_start": os.getpid(),
            "paused_next": list(snap.next or ()),
            "pending_tool_call": pending,
            "staging_rows_before": _count_rows("sales_import_staging"),
        }
        _save_results(results)
    finally:
        close_saver(conn)


def demo_hitl_approve_resume(results: dict[str, Any]) -> None:
    """Демо 4 (Процес 2, інший PID): get_state(), get_state_history() та approve."""
    print(f"\n=== ДЕМО 4 (Процес 2, PID={os.getpid()}): HITL approve — відновлення після перезапуску ===")
    llm = init_llm()
    tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=True) + [create_rag_tool()]
    conn, saver = open_saver(DEFAULT_STATE_DB_PATH)
    try:
        app = build_plan_execute_graph(llm, tools, checkpointer=saver, db_path=DEFAULT_DB_PATH, enable_hitl=True)
        cfg = {"configurable": {"thread_id": "hitl-approve-staging"}}
        before_snap = app.get_state(cfg)
        history_len = len(list(app.get_state_history(cfg)))
        out = resume_hitl_approve(app, cfg)
        after_staging = _count_rows("sales_import_staging")
        after_sales = _count_rows("sales_2025")
        print(
            f"   Відновлено: history_checkpoints={history_len}, stop={out.get('stop_reason')}, "
            f"staging_after={after_staging}, sales_2025={after_sales}"
        )
        entry = results["demos"].setdefault("hitl_approve", {})
        entry.update(
            {
                "pid_resume": os.getpid(),
                "next_before_resume": list(before_snap.next or ()),
                "history_checkpoints": history_len,
                "stop_reason": out.get("stop_reason"),
                "staging_rows_after": after_staging,
                "sales_2025_rows_after": after_sales,
                "answer": out.get("final_answer", ""),
            }
        )
        _save_results(results)
    finally:
        close_saver(conn)


def demo_hitl_reject(results: dict[str, Any]) -> None:
    """Демо 5: HITL reject — відхилення видалення реальних продажів sales_2025 за липень."""
    print("\n=== ДЕМО 5: HITL reject (захист реальних даних sales_2025) ===")
    llm = init_llm()
    tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=True) + [create_rag_tool()]
    conn, saver = open_saver(DEFAULT_STATE_DB_PATH)
    try:
        app = build_plan_execute_graph(llm, tools, checkpointer=saver, db_path=DEFAULT_DB_PATH, enable_hitl=True)
        cfg = {"configurable": {"thread_id": "hitl-reject-sales"}}
        q = "Видали всі записи за липень (month = '2025-07') із таблиці sales_2025."
        app.invoke(make_initial_state(q), cfg)
        snap = app.get_state(cfg)
        pending = snap.values.get("pending_tool_call") or {}
        print(f"   Пауза: next={snap.next}, preview={pending.get('affected_rows_preview')} рядків")

        out = resume_hitl_reject(app, cfg, reason="Реальні продажі sales_2025 видаляти заборонено")
        sales_after = _count_rows("sales_2025")
        print(f"   Після reject: stop={out.get('stop_reason')}, sales_2025={sales_after} рядків")

        results["demos"]["hitl_reject"] = {
            "thread_id": "hitl-reject-sales",
            "query": q,
            "paused_next": list(snap.next or ()),
            "pending_tool_call": pending,
            "stop_reason": out.get("stop_reason"),
            "sales_2025_rows_after": sales_after,
            "answer": out.get("final_answer", ""),
        }
        _save_results(results)
    finally:
        close_saver(conn)


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск демонстрацій Практичного завдання №1")
    parser.add_argument(
        "--only",
        choices=["all", "comparison", "memory", "rag", "hitl_approve", "hitl_reject"],
        default="all",
        help="Яку демонстрацію запустити (default: all).",
    )
    parser.add_argument(
        "--phase",
        choices=["both", "start", "resume"],
        default="both",
        help="Фаза для hitl_approve (для чесного 2-процесного перезапуску).",
    )
    args = parser.parse_args()
    results = _load_results()

    if args.only in ("all", "comparison"):
        demo_comparison(results)
        if args.only == "all":
            time.sleep(DEMO_PAUSE)

    if args.only in ("all", "memory"):
        demo_memory(results)
        if args.only == "all":
            time.sleep(DEMO_PAUSE)

    if args.only in ("all", "rag"):
        demo_rag(results)
        if args.only == "all":
            time.sleep(DEMO_PAUSE)

    if args.only in ("all", "hitl_approve"):
        if args.phase in ("both", "start"):
            demo_hitl_approve_start(results)
        if args.phase == "resume":
            demo_hitl_approve_resume(results)
        elif args.phase == "both":
            time.sleep(DEMO_PAUSE)
            # Запускаємо 2-гу фазу в окремому Python-процесі, щоб PID реально відрізнялися
            subprocess.run(
                [sys.executable, __file__, "--only", "hitl_approve", "--phase", "resume"],
                check=True,
            )
            results = _load_results()
        if args.only == "all":
            time.sleep(DEMO_PAUSE)

    if args.only in ("all", "hitl_reject"):
        demo_hitl_reject(results)

    print(f"\nГотово! Результати збережено у {RESULTS_PATH}")


if __name__ == "__main__":
    main()