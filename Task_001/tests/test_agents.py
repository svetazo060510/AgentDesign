"""Офлайн-тести агентів: OscillationDetector, ReAct-цикл, SqliteSaver та HITL (interrupt_before)."""

import json
import sqlite3
from pathlib import Path

from langchain_core.messages import AIMessage

from plan_execute import (
    Plan,
    ReplanDecision,
    build_plan_execute_graph,
    close_saver,
    make_initial_state,
    open_saver,
    resume_hitl_approve,
    resume_hitl_reject,
)
from react_agent import run_react_agent
from safety import OscillationDetector, TrajectoryLogger
from data import GROUND_TRUTH
from tests.fakes import FakeClock, FakeToolCallingModel
from tools import create_domain_tools


def test_oscillation_detector_repeats_and_alternation() -> None:
    d1 = OscillationDetector(window_size=6, max_repeats=3)
    assert [d1.record_and_check("run_query", {"table": "sales_2025"}) for _ in range(3)] == [
        False,
        False,
        True,
    ]

    d2 = OscillationDetector(window_size=6, max_repeats=3)
    seq = [("A", {"x": 1}), ("B", {"x": 2}), ("A", {"x": 1}), ("B", {"x": 2})]
    assert [d2.record_and_check(name, args) for name, args in seq] == [
        False,
        False,
        False,
        True,
    ]


def test_react_cycle_and_trajectory_json(tmp_db: Path, tmp_path: Path) -> None:
    fake_llm = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "run_query",
                        "args": {
                            "table": "sales_2025",
                            "columns": ["revenue"],
                            "aggregation": "sum",
                        },
                    }
                ],
            ),
            AIMessage(content="Загальна виручка за 2025 рік становить 1 444 000 грн."),
        ]
    )
    tools = create_domain_tools(db_path=tmp_db, include_risky=False)
    traj_file = tmp_path / "run_001.json"
    canon_file = tmp_path / "trajectory.json"

    res = run_react_agent(
        query="Яка загальна виручка за 2025 рік?",
        llm=fake_llm,
        tools=tools,
        save_trajectory_path=traj_file,
        also_copy_canonical=canon_file,
    )

    assert res["stop_reason"] == "completed"
    assert res["steps"] == 1
    assert res["tool_calls_count"] == 1
    assert "1 444 000" in res["answer"]
    assert traj_file.exists() and canon_file.exists()

    saved = json.loads(canon_file.read_text(encoding="utf-8"))
    assert saved["stop_reason"] == "completed"
    assert saved["total_events"] >= 3
    tool_events = [e for e in saved["events"] if e["type"] == "tool_call"]
    assert len(tool_events) == 1
    assert tool_events[0]["tool"] == "run_query"
    assert tool_events[0]["status"] == "ok"


def test_react_max_steps_and_loop_detected(tmp_db: Path) -> None:
    tools = create_domain_tools(db_path=tmp_db, include_risky=False)

    # 1. Перевірка max_steps=2 (різні запити, щоб не спрацював loop_detected)
    llm_steps = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"c_{i}",
                        "name": "run_query",
                        "args": {
                            "table": "sales_2025",
                            "where_clause": f"month = '2025-0{i}'",
                            "aggregation": "sum",
                        },
                    }
                ],
            )
            for i in range(1, 5)
        ]
    )
    res_steps = run_react_agent("Тест max_steps", llm_steps, tools, max_steps=2)
    assert res_steps["stop_reason"] == "max_steps"
    assert res_steps["steps"] == 2

    # 2. Перевірка loop_detected (4 окремі AIMessage з однаковими tool_calls)
    llm_loop = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"same_call_{i}",
                        "name": "run_query",
                        "args": {"table": "sales_2025", "aggregation": "count"},
                    }
                ],
            )
            for i in range(4)
        ]
    )
    res_loop = run_react_agent("Тест зациклення", llm_loop, tools, max_steps=10)
    assert res_loop["stop_reason"] == "loop_detected"


def test_react_timeout_with_fake_clock(tmp_db: Path) -> None:
    class AdvancingClock:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self) -> float:
            # Перший виклик (__init__ Deadline) = 0.0, усі наступні = 125.0
            self.calls += 1
            return 0.0 if self.calls == 1 else 125.0

    tools = create_domain_tools(db_path=tmp_db, include_risky=False)
    res = run_react_agent(
        query="Довгий запит",
        llm=FakeToolCallingModel(),
        tools=tools,
        timeout_sec=120.0,
        clock=AdvancingClock(),
    )
    assert res["stop_reason"] == "timeout"


def test_sqlite_saver_persistence_and_thread_isolation(tmp_db: Path, tmp_path: Path) -> None:
    state_db = tmp_path / "test_state.db"
    tools = create_domain_tools(db_path=tmp_db, include_risky=False)

    llm_1 = FakeToolCallingModel(
        responses=[AIMessage(content="Крок виконано: виручка 1 444 000.")],
        structured_responses=[
            Plan(steps=["Порахувати виручку за 2025 рік"]),
            ReplanDecision(
                action="finish",
                reason="Усі дані зібрано.",
                final_answer="Загальна виручка за 2025 рік — 1 444 000 грн.",
            ),
        ],
    )

    conn1, saver1 = open_saver(state_db)
    app1 = build_plan_execute_graph(llm_1, tools, checkpointer=saver1, db_path=tmp_db)
    cfg1 = {"configurable": {"thread_id": "thread-alpha"}}
    out1 = app1.invoke(make_initial_state("Порахуй виручку"), cfg1)
    assert out1["stop_reason"] == "completed"
    close_saver(conn1)

    # Перевідкриваємо БД (імітація перезапуску процесу) і перевіряємо get_state + ізоляцію
    conn2, saver2 = open_saver(state_db)
    app2 = build_plan_execute_graph(FakeToolCallingModel(), tools, checkpointer=saver2, db_path=tmp_db)
    snap_alpha = app2.get_state(cfg1)
    snap_beta = app2.get_state({"configurable": {"thread_id": "thread-beta"}})
    assert snap_alpha.values["final_answer"] == "Загальна виручка за 2025 рік — 1 444 000 грн."
    assert not snap_beta.values
    close_saver(conn2)


def test_hitl_approve_deletes_staging_and_reject_preserves_sales(
    tmp_db: Path,
    tmp_path: Path,
) -> None:
    state_db = tmp_path / "hitl_state.db"
    tools = create_domain_tools(db_path=tmp_db, include_risky=True)
    conn, saver = open_saver(state_db)

    # --- 1. Сценарій APPROVE на sales_import_staging (3 рядки TEST_IMPORT) ---
    llm_approve = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "del_1",
                        "name": "delete_records",
                        "args": {
                            "table": "sales_import_staging",
                            "where_clause": "category = 'TEST_IMPORT'",
                        },
                    }
                ],
            )
        ],
        structured_responses=[
            Plan(steps=["Видалити тестові записи TEST_IMPORT із sales_import_staging"]),
            ReplanDecision(
                action="finish",
                reason="Тестові рядки видалено після approve.",
                final_answer="Успішно видалено 3 тестові рядки із sales_import_staging.",
            ),
        ],
    )
    app_approve = build_plan_execute_graph(llm_approve, tools, checkpointer=saver, db_path=tmp_db)
    cfg_approve = {"configurable": {"thread_id": "hitl-approve-1"}}

    app_approve.invoke(make_initial_state("Очисти тестовий імпорт"), cfg_approve)
    paused = app_approve.get_state(cfg_approve)
    assert paused.next == ("risky_tool_node",)
    assert paused.values["pending_tool_call"]["affected_rows_preview"] == 3

    res_approve = resume_hitl_approve(app_approve, cfg_approve)
    assert res_approve["stop_reason"] == "completed"

    # --- 2. Сценарій REJECT на sales_2025 (8 рядків липня — мають лишитися недоторканими) ---
    llm_reject = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "del_2",
                        "name": "delete_records",
                        "args": {
                            "table": "sales_2025",
                            "where_clause": "month = '2025-07'",
                        },
                    }
                ],
            )
        ],
        structured_responses=[
            Plan(steps=["Видалити продажі за липень 2025 року із sales_2025"]),
            # Цей ReplanDecision НЕ має бути викликаний при reject!
        ],
    )
    app_reject = build_plan_execute_graph(llm_reject, tools, checkpointer=saver, db_path=tmp_db)
    cfg_reject = {"configurable": {"thread_id": "hitl-reject-1"}}

    app_reject.invoke(make_initial_state("Видали дані за липень 2025"), cfg_reject)
    paused_rej = app_reject.get_state(cfg_reject)
    assert paused_rej.next == ("risky_tool_node",)
    assert paused_rej.values["pending_tool_call"]["affected_rows_preview"] == 8

    calls_before_reject = llm_reject.structured_invocations
    res_reject = resume_hitl_reject(app_reject, cfg_reject, reason="Реальні продажі видаляти заборонено")
    assert res_reject["stop_reason"] == "hitl_rejected"
    # Перевіряємо, що при reject replanner не робив зайвого виклику LLM
    assert llm_reject.structured_invocations == calls_before_reject

    close_saver(conn)

    # Перевіряємо БД: staging = 0, sales_2025 = 96, audit_log = 1 (лише approve)
    db_conn = sqlite3.connect(str(tmp_db))
    try:
        assert db_conn.execute("SELECT COUNT(*) FROM sales_import_staging").fetchone()[0] == 0
        assert db_conn.execute("SELECT COUNT(*) FROM sales_2025").fetchone()[0] == 96
        assert db_conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == 1
    finally:
        db_conn.close()

def _tc(call_id: str, name: str, **args) -> AIMessage:
    """Допоміжна фабрика: AIMessage з одним tool_call."""
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": name, "args": args}])


def test_react_stop_reasons_return_partial_summary(tmp_db: Path) -> None:
    tools = create_domain_tools(db_path=tmp_db, include_risky=False)

    # max_steps: зупинка запобіжником не залишає користувача без відповіді
    llm = FakeToolCallingModel(
        responses=[
            _tc(f"c_{i}", "run_query", table="sales_2025", where_clause=f"month = '2025-0{i}'", aggregation="sum")
            for i in range(1, 5)
        ]
    )
    res = run_react_agent("Тест max_steps", llm, tools, max_steps=2)
    assert res["stop_reason"] == "max_steps"
    assert "Останні успішні результати інструментів" in res["answer"]
    assert "run_query" in res["answer"]

    # loop_detected: відповідь також містить зібрані результати
    llm_loop = FakeToolCallingModel(
        responses=[_tc(f"s_{i}", "run_query", table="sales_2025", aggregation="count") for i in range(4)]
    )
    res_loop = run_react_agent("Тест зациклення", llm_loop, tools)
    assert res_loop["stop_reason"] == "loop_detected"
    assert "Останні успішні результати інструментів" in res_loop["answer"]


def test_react_fallback_and_validation_error_recovery(tmp_db: Path) -> None:
    tools = create_domain_tools(db_path=tmp_db, include_risky=False)
    llm = FakeToolCallingModel(
        responses=[
            # 1) std = 0 -> zscore не працює -> автоматичний fallback на iqr
            _tc("a1", "detect_anomalies", values=[100.0, 100.0, 100.0, 100.0], method="zscore"),
            # 2) помилкова таблиця -> JSON error із hint, цикл не падає
            _tc("a2", "run_query", table="users_secret"),
            AIMessage(content="Готово: fallback спрацював, помилку вводу оброблено."),
        ]
    )
    res = run_react_agent("Тест fallback", llm, tools)
    assert res["stop_reason"] == "completed"
    assert res["fallback_count"] == 1

    events = res["trajectory"]["events"]
    fb = [e for e in events if e["type"] == "tool_call" and e["fallback_used"]]
    assert len(fb) == 1 and fb[0]["tool"] == "detect_anomalies"
    bad = [e for e in events if e["type"] == "tool_call" and e["tool"] == "run_query"]
    assert bad and bad[0]["status"] == "error"


def test_react_passes_per_call_llm_timeout(tmp_db: Path) -> None:
    llm = FakeToolCallingModel(responses=[AIMessage(content="Готово.")])
    run_react_agent("Тест timeout", llm, create_domain_tools(db_path=tmp_db), timeout_sec=120.0)
    # Клієнт отримує timeout = min(залишок дедлайну, 60 с)
    assert llm.invoke_kwargs and 1.0 <= llm.invoke_kwargs[0]["timeout"] <= 60.0


def test_plan_execute_replan_changes_strategy_and_merges_trajectory(tmp_db: Path) -> None:
    vals = list(GROUND_TRUTH["monthly_revenue"].values())
    llm = FakeToolCallingModel(
        responses=[
            # Крок 1 початкового плану (вкладений ReAct)
            _tc("r1", "run_query", table="sales_2025", aggregation="group_by_month_mom"),
            AIMessage(content="Щомісячну виручку отримано."),
            # Крок 1 нового плану після replan
            _tc("r2", "detect_anomalies", values=vals, method="iqr"),
            AIMessage(content="Аномалії: липень і листопад."),
            # Крок 2 нового плану
            _tc("r3", "linear_forecast", values=vals, periods_ahead=3, ignore_indices=[6, 10]),
            AIMessage(content="Прогноз без аномалій побудовано."),
        ],
        structured_responses=[
            Plan(steps=["Отримати щомісячну виручку", "Побудувати прогноз на сирих даних"]),
            ReplanDecision(
                action="replan",
                reason="Після першого кроку видно різкі стрибки — потрібна перевірка аномалій.",
                new_steps=["Виявити аномалії", "Побудувати прогноз без аномалій"],
            ),
            ReplanDecision(action="continue", reason="Іду далі за новим планом."),
            ReplanDecision(action="finish", reason="Усе виконано.", final_answer="Підсумковий звіт."),
        ],
    )
    traj = TrajectoryLogger(agent_type="plan_execute", run_id="pe-test")
    tools = create_domain_tools(db_path=tmp_db, include_risky=False)
    app = build_plan_execute_graph(llm, tools, db_path=tmp_db, trajectory=traj, enable_hitl=False)
    out = app.invoke(make_initial_state("Проаналізуй продажі"))

    assert out["stop_reason"] == "completed"
    assert out["replan_count"] == 1
    assert out["plan"] == ["Виявити аномалії", "Побудувати прогноз без аномалій"]
    assert len(out["past_steps"]) == 3
    assert llm.structured_invocations == 4

    types = [e["type"] for e in traj.events]
    assert "replan" in types and "finish" in types
    # Виклики tools із вкладених ReAct-прогонів потрапили у зведену траєкторію Plan-and-Execute
    tool_events = [e for e in traj.events if e["type"] == "tool_call"]
    assert [e["tool"] for e in tool_events] == ["run_query", "detect_anomalies", "linear_forecast"]
    assert all(e["run_id"] == "pe-test" and e["parent_node"] == "executor" for e in tool_events)
    assert tool_events[-1]["args"]["ignore_indices"] == [6, 10]
    # Structured-виклики теж отримують per-call timeout
    assert all(1.0 <= kw["timeout"] <= 60.0 for kw in llm.structured_kwargs)


def test_plan_execute_respects_max_replans(tmp_db: Path) -> None:
    llm = FakeToolCallingModel(
        structured_responses=[
            Plan(steps=["Перший крок"]),
            ReplanDecision(action="replan", reason="Перша зміна.", new_steps=["Другий крок"]),
            ReplanDecision(action="replan", reason="Друга зміна.", new_steps=["Третій крок"]),
        ]
    )
    tools = create_domain_tools(db_path=tmp_db, include_risky=False)
    app = build_plan_execute_graph(llm, tools, db_path=tmp_db, max_replans=1, enable_hitl=False)
    out = app.invoke(make_initial_state("Тест ліміту перепланувань"))

    assert out["replan_count"] == 1
    assert out["stop_reason"] == "max_replans"
    assert out["final_answer"]


def test_plan_execute_deadline_is_reset_for_each_request(tmp_db: Path) -> None:
    clock = FakeClock(start=0.0)
    llm = FakeToolCallingModel(
        structured_responses=[
            Plan(steps=["Крок A"]),
            ReplanDecision(action="finish", reason="Готово.", final_answer="Відповідь 1."),
            Plan(steps=["Крок B"]),
            ReplanDecision(action="finish", reason="Готово.", final_answer="Відповідь 2."),
        ]
    )
    tools = create_domain_tools(db_path=tmp_db, include_risky=False)
    app = build_plan_execute_graph(
        llm, tools, db_path=tmp_db, total_timeout_sec=300.0, enable_hitl=False, clock=clock
    )
    first = app.invoke(make_initial_state("Запит 1"))
    assert first["stop_reason"] == "completed"

    # Між запитами минуло більше за загальний бюджет — другий запит усе одно має повний бюджет часу
    clock.advance(1000.0)
    second = app.invoke(make_initial_state("Запит 2"))
    assert second["stop_reason"] == "completed"
    assert second["final_answer"] == "Відповідь 2."
