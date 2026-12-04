"""CLI-скрипт для запуску всіх ntcnsd та збереження agent_state.db."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from config import DEMO_PAUSE, init_llm
from plan_execute import ALL_TOOLS, build_plan_execute_graph, make_initial_state
from safety import recursion_limit_for
from tools import DEFAULT_DB_PATH, list_submitted_applications

RESULTS_PATH = Path("demo_results.json")
GRAPH_MMD_PATH = Path("docs/graph.mmd")


def load_results() -> dict[str, Any]:
    """Читає вже збережені результати демонстрацій (для --resume та --phase)."""
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {"model": "", "demos": {}}


def save_results(data: dict[str, Any]) -> None:
    """Зберігає demo_results.json інкрементально після кожної демонстрації."""
    RESULTS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def reset_database(db_path: str = DEFAULT_DB_PATH) -> None:
    """Видаляє стару БД SQLite (+ файли WAL/SHM) перед чистим повним прогоном."""
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()


def flush_sqlite_wal(db_path: str = DEFAULT_DB_PATH) -> None:
    """Скидає WAL-буфер у головний файл agent_state.db перед пакуванням."""
    if not Path(db_path).exists():
        return
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.commit()
    finally:
        conn.close()


def export_mermaid(llm: Any) -> None:
    """Зберігає Mermaid-діаграму скомпільованого графа у docs/graph.mmd."""
    GRAPH_MMD_PATH.parent.mkdir(parents=True, exist_ok=True)
    app = build_plan_execute_graph(llm, tools=ALL_TOOLS)
    GRAPH_MMD_PATH.write_text(app.get_graph().draw_mermaid(), encoding="utf-8")
    print(f"[graph] Збережено схему графа у {GRAPH_MMD_PATH}")


def _record_demo(
    store: dict[str, Any],
    key: str,
    payload: dict[str, Any],
    pause: bool = True,
) -> None:
    store["demos"][key] = payload
    save_results(store)
    if pause:
        time.sleep(DEMO_PAUSE)


# Завдання 1: Plan-and-Execute (always)
def run_task1(llm: Any, store: dict[str, Any], resume: bool) -> None:
    print("\n=== ЗАВДАННЯ 1: Plan-and-Execute (replan_mode='always') ===")
    app = build_plan_execute_graph(llm, tools=ALL_TOOLS, replan_mode="always")
    cfg = {"recursion_limit": recursion_limit_for()}

    cases = [
        (
            "T1_simple",
            "simple",
            "Які вимоги до вступу (GPA, IELTS, дедлайн, proof of funds) у TUM?",
        ),
        (
            "T1_complex",
            "complex",
            (
                "Підбери магістратуру з медицини у Чехії (CZ) до 7000 EUR. "
                "Для знайденого вишу покажи дедлайн і proof of funds, перевір мої шанси з GPA 3.2, "
                "IELTS 6.5 і бюджетом 16000 EUR, а також порахуй вартість за 1 рік у USD зі стипендією 20%."
            ),
        ),
        (
            "T1_replan",
            "replan",
            (
                "Знайди магістратуру з AI у Нідерландах (NL) з вартістю навчання до 5000 EUR на рік. "
                "Якщо в Нідерландах таких немає, зміни план і знайди альтернативу з AI у Німеччині (DE) до 5000 EUR."
            ),
        ),
    ]

    for key, kind, query in cases:
        if resume and key in store["demos"]:
            print(f"  [skip] {key} вже виконано.")
            continue
        print(f"  -> Запуск {key} ({kind})...")
        t0 = time.monotonic()
        res = app.invoke(make_initial_state(query), config=cfg)
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        used_tools = [t["name"] for t in res.get("tool_calls_log", [])]
        print(
            f"     done: steps={res['total_steps']}, replans={res['replan_count']}, "
            f"stop={res['stop_reason']}, tools={used_tools}, time={elapsed_ms}ms"
        )
        _record_demo(
            store,
            key,
            {
                "task": "task1",
                "kind": kind,
                "query": query,
                "goal": res.get("goal", ""),
                "final_plan": res.get("plan", []),
                "total_steps": res.get("total_steps", 0),
                "replan_count": res.get("replan_count", 0),
                "tools_used": used_tools,
                "tool_calls_log": res.get("tool_calls_log", []),
                "stop_reason": res.get("stop_reason", ""),
                "elapsed_ms": elapsed_ms,
                "final_answer": res.get("final_answer", ""),
            },
        )


# Завдання 2: SqliteSaver (дві фази в окремих процесах + ізоляція thread_id)
PERSIST_QUERY = (
    "Підбери магістратуру з медицини у Словаччині (SK) до 6000 EUR, "
    "потім дізнайся її вимоги до вступу та порахуй вартість за 1 рік у EUR без стипендії."
)


def run_task2_phase1() -> None:
    """Фаза 1 (окремий процес): зупинка після 1-го кроку та збереження в agent_state.db."""
    pid = os.getpid()
    print(f"\n  [Task 2 · Phase 1] PID={pid}: запуск із interrupt_after=['executor']...")
    llm, model_name = init_llm()
    store = load_results()
    store["model"] = model_name

    conn = sqlite3.connect(DEFAULT_DB_PATH, check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        app = build_plan_execute_graph(
            llm,
            tools=ALL_TOOLS,
            checkpointer=saver,
            replan_mode="smart",
            interrupt_after=["executor"],
        )
        cfg = {
            "configurable": {"thread_id": "session-resume-001"},
            "recursion_limit": recursion_limit_for(),
        }
        app.invoke(make_initial_state(PERSIST_QUERY), config=cfg)
        snap = app.get_state(cfg).values
        print(
            f"  [Task 2 · Phase 1] PID={pid}: зупинено! "
            f"current_step={snap['current_step']}/{len(snap['plan'])}, results={len(snap['results'])}"
        )
        store["demos"]["T2_restart_phase1"] = {
            "task": "task2",
            "thread_id": "session-resume-001",
            "pid": pid,
            "plan": snap["plan"],
            "current_step": snap["current_step"],
            "results_count": len(snap["results"]),
            "results_preview": [r[:200] for r in snap["results"]],
        }
        save_results(store)
    finally:
        conn.close()


def run_task2_phase2() -> None:
    """Фаза 2 (новий процес): відновлення стану з agent_state.db і завершення плану."""
    pid = os.getpid()
    print(f"  [Task 2 · Phase 2] PID={pid}: відновлення з agent_state.db...")
    llm, model_name = init_llm()
    store = load_results()
    store["model"] = model_name

    conn = sqlite3.connect(DEFAULT_DB_PATH, check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        app = build_plan_execute_graph(
            llm,
            tools=ALL_TOOLS,
            checkpointer=saver,
            replan_mode="smart",
        )
        cfg = {
            "configurable": {"thread_id": "session-resume-001"},
            "recursion_limit": recursion_limit_for(),
        }
        before = app.get_state(cfg).values
        assert before["current_step"] >= 1 and len(before["results"]) >= 1, "Стан не відновився!"

        t0 = time.monotonic()
        done = app.invoke(None, config=cfg)
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        print(
            f"  [Task 2 · Phase 2] PID={pid}: відновлено з кроку {before['current_step']} "
            f"і завершено! total_steps={done['total_steps']}, stop={done['stop_reason']}"
        )
        store["demos"]["T2_restart_phase2"] = {
            "task": "task2",
            "thread_id": "session-resume-001",
            "pid": pid,
            "restored_from_step": before["current_step"],
            "total_steps": done["total_steps"],
            "stop_reason": done["stop_reason"],
            "elapsed_ms": elapsed_ms,
            "final_answer": done["final_answer"],
        }

        # Незалежна сесія session-isolated-002
        time.sleep(DEMO_PAUSE)
        cfg2 = {
            "configurable": {"thread_id": "session-isolated-002"},
            "recursion_limit": recursion_limit_for(),
        }
        iso_query = "Які вимоги до вступу в University of Warsaw (UW)?"
        done2 = app.invoke(make_initial_state(iso_query), config=cfg2)
        assert all("UNIBA" not in r for r in done2["results"]), "Витік стану між thread_id!"
        print(
            f"  [Task 2 · Isolation] thread_id=session-isolated-002: "
            f"total_steps={done2['total_steps']}, stop={done2['stop_reason']}"
        )
        store["demos"]["T2_thread_isolation"] = {
            "task": "task2",
            "thread_id": "session-isolated-002",
            "query": iso_query,
            "total_steps": done2["total_steps"],
            "stop_reason": done2["stop_reason"],
            "isolated_ok": True,
            "final_answer": done2["final_answer"],
        }
        save_results(store)
    finally:
        conn.close()


def run_task2_orchestrator(store: dict[str, Any], resume: bool) -> None:
    print("\n=== ЗАВДАННЯ 2: SqliteSaver (перезапуск 2 процесами + ізоляція thread_id) ===")
    if resume and "T2_restart_phase2" in store["demos"] and "T2_thread_isolation" in store["demos"]:
        print("  [skip] Task 2 вже виконано.")
        return

    subprocess.run([sys.executable, __file__, "--phase", "1"], check=True)
    time.sleep(DEMO_PAUSE)
    subprocess.run([sys.executable, __file__, "--phase", "2"], check=True)

    refreshed = load_results()
    pid1 = refreshed["demos"]["T2_restart_phase1"]["pid"]
    pid2 = refreshed["demos"]["T2_restart_phase2"]["pid"]
    assert pid1 != pid2, f"Очікувались різні PID, отримано {pid1} == {pid2}"
    print(f"  [OK] Підтверджено справжній перезапуск процесу: PID {pid1} -> PID {pid2}")
    store.update(refreshed)
    time.sleep(DEMO_PAUSE)


# Завдання 3: Agentic RAG vs Structured Tools
def run_task3(llm: Any, store: dict[str, Any], resume: bool) -> None:
    print("\n=== ЗАВДАННЯ 3: Agentic RAG (самостійний вибір RAG vs Tools) ===")
    app = build_plan_execute_graph(llm, tools=ALL_TOOLS, replan_mode="smart")
    cfg = {"recursion_limit": recursion_limit_for()}

    # Критерій вибору: required — tools, які агент ОБОВ'ЯЗКОВО має викликати; forbidden — які не повинні
    # з'явитися. Допоміжні виклики поза цими списками (наприклад, search_universities для розв'язання
    # назви вишу) допускаються й фіксуються в extra_tools.
    other_than_rag = [t.name for t in ALL_TOOLS if t.name != "search_knowledge"]
    cases = [
        (
            "T3_rag_only",
            "Як відкрити блокований рахунок Sperrkonto для німецької візи і чи потрібен апостиль для Чехії?",
            {"required": ["search_knowledge"], "forbidden": other_than_rag},
        ),
        (
            "T3_tool_only",
            "Порахуй повну вартість 2 років навчання в TUM зі стипендією 50% у USD.",
            {"required": ["estimate_total_cost"], "forbidden": ["search_knowledge"]},
        ),
        (
            "T3_hybrid",
            "Підбери магістратуру з медицини в Чехії (CZ) до 7000 EUR і поясни, чи потрібна нострифікація диплома.",
            {"required": ["search_universities", "search_knowledge"], "forbidden": []},
        ),
    ]

    for key, query, rule in cases:
        if resume and key in store["demos"]:
            print(f"  [skip] {key} вже виконано.")
            continue
        print(f"  -> Запуск {key}...")
        t0 = time.monotonic()
        res = app.invoke(make_initial_state(query), config=cfg)
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        used_tools = [t["name"] for t in res.get("tool_calls_log", [])]
        used_set = set(used_tools)
        missing = [t for t in rule["required"] if t not in used_set]
        violated = [t for t in rule["forbidden"] if t in used_set]
        extra_tools = sorted(used_set - set(rule["required"]))
        tools_ok = not missing and not violated
        print(f"     done: tools={used_tools}, tools_ok={tools_ok}, time={elapsed_ms}ms")
        _record_demo(
            store,
            key,
            {
                "task": "task3",
                "query": query,
                "required_tools": rule["required"],
                "forbidden_tools": rule["forbidden"],
                "tools_used": used_tools,
                "extra_tools": extra_tools,
                "tools_ok": tools_ok,
                "total_steps": res.get("total_steps", 0),
                "elapsed_ms": elapsed_ms,
                "final_answer": res.get("final_answer", ""),
            },
        )


# Завдання 4: HITL (approve / reject / edit)
def run_task4(llm: Any, store: dict[str, Any], resume: bool, interactive: bool = False) -> None:
    print("\n=== ЗАВДАННЯ 4: Human-in-the-Loop (approve / reject / edit) ===")
    conn = sqlite3.connect(DEFAULT_DB_PATH, check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        app = build_plan_execute_graph(
            llm,
            tools=ALL_TOOLS,
            checkpointer=saver,
            replan_mode="smart",
            db_path=DEFAULT_DB_PATH,
        )

        # Використовуємо вигадані тестові дані заявника
        base_query = (
            "Подай офіційну заявку на магістратуру (master) в TUM на спеціальність AI "
            "від імені Test Student, email test.student@example.com, реєстраційний збір 75 EUR."
        )

        scenarios = [
            ("T4_hitl_approve", "hitl-approve", {"decision": "approve"}),
            ("T4_hitl_reject", "hitl-reject", {"decision": "reject", "reason": "Хочу спершу уточнити стипендію"}),
            (
                "T4_hitl_edit",
                "hitl-edit",
                {"decision": "edit", "updated_args": {"specialty": "Data Science", "application_fee_eur": 90.0}},
            ),
        ]

        for key, thread_id, scripted_resume in scenarios:
            if resume and key in store["demos"]:
                print(f"  [skip] {key} вже виконано.")
                continue

            print(f"  -> Запуск {key} (thread_id={thread_id})...")
            before_count = len(list_submitted_applications(DEFAULT_DB_PATH))
            cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit_for()}

            paused = app.invoke(make_initial_state(base_query), config=cfg)
            assert "__interrupt__" in paused, f"{key}: граф мав зупинитись на interrupt()!"
            interrupt_payload = paused["__interrupt__"][0].value
            print(f"     [INTERRUPT] {interrupt_payload['action']} args={interrupt_payload['args']}")

            if interactive:
                choice = input("     Введіть рішення (approve / reject / edit): ").strip().lower()
                if choice == "edit":
                    new_spec = input("     Нова спеціальність (напр. Data Science): ").strip() or "Data Science"
                    resume_cmd = {"decision": "edit", "updated_args": {"specialty": new_spec}}
                elif choice == "reject":
                    reason = input("     Причина відмови: ").strip() or "Скасовано оператором"
                    resume_cmd = {"decision": "reject", "reason": reason}
                else:
                    resume_cmd = {"decision": "approve"}
            else:
                resume_cmd = scripted_resume

            done = app.invoke(Command(resume=resume_cmd), config=cfg)
            after_rows = list_submitted_applications(DEFAULT_DB_PATH)
            after_count = len(after_rows)

            if resume_cmd["decision"] in ("approve", "edit"):
                assert after_count == before_count + 1, f"{key}: очікувався +1 запис у submitted_applications!"
            else:
                assert after_count == before_count, f"{key}: при reject заявка не повинна створюватись!"

            print(
                f"     [RESUMED] decision={resume_cmd['decision']}, "
                f"stop={done['stop_reason']}, submitted_rows: {before_count} -> {after_count}"
            )
            _record_demo(
                store,
                key,
                {
                    "task": "task4",
                    "thread_id": thread_id,
                    "decision": resume_cmd["decision"],
                    "interrupt_args": interrupt_payload["args"],
                    "resume_payload": resume_cmd,
                    "stop_reason": done["stop_reason"],
                    "rows_before": before_count,
                    "rows_after": after_count,
                    "last_row": after_rows[-1] if after_count > before_count else None,
                    "final_answer": done["final_answer"],
                },
            )
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Демонстрації ДЗ №2: Plan-and-Execute + Memory + RAG + HITL")
    parser.add_argument("--phase", choices=["1", "2"], help="Внутрішній запуск фази 1 або 2 для Завдання 2")
    parser.add_argument("--only", choices=["task1", "task2", "task3", "task4"], help="Запустити лише одне завдання")
    parser.add_argument("--resume", action="store_true", help="Пропустити вже збережені у demo_results.json демо")
    parser.add_argument("--keep-db", action="store_true", help="Не видаляти існуючий agent_state.db")
    parser.add_argument("--interactive-hitl", action="store_true", help="Вводити HITL-рішення вручну в терміналі")
    args = parser.parse_args()

    if args.phase == "1":
        run_task2_phase1()
        return
    if args.phase == "2":
        run_task2_phase2()
        return

    # Чистий повний прогін починається з видалення старої БД та результатів
    if not args.only and not args.resume and not args.keep_db:
        reset_database(DEFAULT_DB_PATH)
        if RESULTS_PATH.exists():
            RESULTS_PATH.unlink()

    llm, model_name = init_llm()
    export_mermaid(llm)

    store = load_results()
    store["model"] = model_name
    save_results(store)

    if not args.only or args.only == "task1":
        run_task1(llm, store, resume=args.resume)
    if not args.only or args.only == "task2":
        run_task2_orchestrator(store, resume=args.resume)
    if not args.only or args.only == "task3":
        run_task3(llm, store, resume=args.resume)
    if not args.only or args.only == "task4":
        run_task4(llm, store, resume=args.resume, interactive=args.interactive_hitl)

    flush_sqlite_wal(DEFAULT_DB_PATH)
    print("\nУсі обрані демонстрації завершено! WAL-буфер скинуто в agent_state.db.")


if __name__ == "__main__":
    main()