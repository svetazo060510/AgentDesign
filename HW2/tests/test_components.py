"""unit- та інтеграційні тести для всіх компонентів без викликів Gemini API."""

import json
import sqlite3

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import ValidationError

from knowledge import MAX_DISTANCE, query_knowledge, search_knowledge
from plan_execute import Plan, ReplanDecision, build_plan_execute_graph, make_initial_state
from safety import is_oscillating, make_call_hash, recursion_limit_for
from tests.fakes import ScriptedLLM
from tools import (
    CheckEligibilityInput,
    SubmitApplicationInput,
    check_eligibility,
    estimate_total_cost,
    get_admission_requirements,
    list_submitted_applications,
    search_universities,
    submit_application_idempotent,
)


def _tc(call_id: str, name: str, args: dict) -> dict:
    """Допоміжна функція для створення словника tool_call."""
    return {"id": call_id, "name": name, "args": args}


# 1. Тести tools та Pydantic v2
def test_tools_positive_and_ambiguous():
    res = json.loads(search_universities.invoke({"country": "cz", "degree": "master", "specialty": "Medicine"}))
    assert res["count"] == 1 and res["universities"][0]["id"] == "CUNI"

    req = json.loads(get_admission_requirements.invoke({"university": "tum"}))
    assert req["id"] == "TUM" and req["min_gpa"] == 3.2

    elig = json.loads(
        check_eligibility.invoke({"university": "TUM", "gpa": 3.5, "ielts": 7.0, "annual_budget_eur": 18000})
    )
    assert elig["eligible"] is True

    cost = json.loads(
        estimate_total_cost.invoke({"university": "TUM", "scholarship_percent": 50, "target_currency": "USD", "years": 2})
    )
    assert cost["total_for_all_years"] == 30240.0

    # Неоднозначна та неіснуюча назви
    amb = get_admission_requirements.invoke({"university": "University of"})
    assert "неоднозначна" in amb and "TUM" in amb
    missing = get_admission_requirements.invoke({"university": "Хогвартс"})
    assert "не знайдено" in missing


def test_tools_validation_errors():
    with pytest.raises(ValidationError):
        CheckEligibilityInput(university="TUM", gpa=5.0, ielts=7.0, annual_budget_eur=15000)
    with pytest.raises(ValidationError):
        CheckEligibilityInput(university="TUM", gpa=3.5, ielts=10.5, annual_budget_eur=15000)
    with pytest.raises(ValidationError):
        SubmitApplicationInput(
            university="TUM",
            degree="master",
            specialty="AI",
            applicant_name="Test Student",
            applicant_email="invalid-email",
            application_fee_eur=75.0,
        )


# 2. Тести OscillationDetector
def test_oscillation_detector_and_recursion_limit():
    a = make_call_hash("get_admission_requirements", {"university": "TUM"})
    b = make_call_hash("get_admission_requirements", {"university": "RWTH"})
    c = make_call_hash("get_admission_requirements", {"university": "CUNI"})

    # A -> A -> A => True
    assert is_oscillating([a, a], a) is True
    # A -> B -> A -> B -> A => True (осциляція у вікні 6)
    assert is_oscillating([a, b, a, b], a) is True
    # A -> B -> C -> A -> B -> C => False (кожен по 2 рази < 3)
    assert is_oscillating([a, b, c, a, b], c) is False
    # Однаковий tool із різними args => False
    assert is_oscillating([a, b], c) is False
    # Формула recursion_limit
    assert recursion_limit_for(8) == 38


# 3. Тести ChromaDB
def test_rag_recall_and_negative_threshold():
    cases = [
        ("Sperrkonto віза Німеччина", "doc_01_de_visa"),
        ("апостиль нострифікація Чехія", "doc_07_apostille"),
        ("стипендія DAAD Erasmus", "doc_08_scholarships"),
        ("віза prechodný pobyt Словаччина Чехія", "doc_11_cz_sk_study"),
    ]
    for q, expected_doc in cases:
        hits = query_knowledge(q, top_k=3, max_distance=MAX_DISTANCE)
        hit_ids = [h["doc_id"] for h in hits]
        assert expected_doc in hit_ids, f"Очікували {expected_doc} для '{q}', отримано {hit_ids}"

    # Негативний запит має відфільтруватися порогом MAX_DISTANCE
    irrelevant = search_knowledge.invoke({"query": "рецепт українського борщу", "top_k": 3})
    assert "не знайдено" in irrelevant


# 4. Тести HITL (approve, edit, invalid edit, reject, unknown, mixed, idempotency)
def _sample_submit_args() -> dict:
    return {
        "university": "TUM",
        "degree": "master",
        "specialty": "AI",
        "applicant_name": "Test Student",
        "applicant_email": "test.student@example.com",
        "application_fee_eur": 75.0,
    }


def test_hitl_approve_no_duplicate_llm_call(tmp_path):
    db_path = str(tmp_path / "hitl_approve.db")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    fake_llm = ScriptedLLM(
        plan_responses=[Plan(goal="Подати заявку в TUM", steps=["Подати заявку [tool: submit_application]"])],
        executor_responses=[AIMessage(content="", tool_calls=[_tc("c1", "submit_application", _sample_submit_args())])],
        replan_responses=[ReplanDecision(action="finish", reasoning="Подано", final_answer="Заявку успішно подано.")],
    )
    app = build_plan_execute_graph(fake_llm, checkpointer=saver, db_path=db_path)
    cfg = {"configurable": {"thread_id": "t-approve"}, "recursion_limit": recursion_limit_for()}

    paused = app.invoke(make_initial_state("Подай заявку в TUM"), config=cfg)
    assert "__interrupt__" in paused
    assert fake_llm.executor_calls == 1
    assert len(list_submitted_applications(db_path)) == 0  # До підтвердження запису ще немає

    done = app.invoke(Command(resume={"decision": "approve"}), config=cfg)
    conn.close()

    assert done["completed"] is True
    assert done["stop_reason"] == "completed"
    assert fake_llm.executor_calls == 1  # Executor і LLM повторно НЕ викликалися!
    rows = list_submitted_applications(db_path)
    assert len(rows) == 1 and rows[0]["university_id"] == "TUM" and rows[0]["specialty"] == "AI"


def test_hitl_reject_is_deterministic_without_replanner_llm(tmp_path):
    db_path = str(tmp_path / "hitl_reject.db")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    fake_llm = ScriptedLLM(
        plan_responses=[Plan(goal="Подати заявку в TUM", steps=["Подати заявку [tool: submit_application]"])],
        executor_responses=[AIMessage(content="", tool_calls=[_tc("c1", "submit_application", _sample_submit_args())])],
        replan_responses=[],
    )
    app = build_plan_execute_graph(fake_llm, checkpointer=saver, db_path=db_path)
    cfg = {"configurable": {"thread_id": "t-reject"}, "recursion_limit": recursion_limit_for()}

    app.invoke(make_initial_state("Подай заявку в TUM"), config=cfg)
    done = app.invoke(Command(resume={"decision": "reject", "reason": "Хочу уточнити стипендію"}), config=cfg)
    conn.close()

    assert done["completed"] is True
    assert done["user_rejected"] is True
    assert done["stop_reason"] == "user_rejected"
    assert fake_llm.replan_calls == 0  # Replanner завершив детерміновано БЕЗ LLM!
    assert len(list_submitted_applications(db_path)) == 0


def test_hitl_edit_and_invalid_edit_retry(tmp_path):
    db_path = str(tmp_path / "hitl_edit.db")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    fake_llm = ScriptedLLM(
        plan_responses=[Plan(goal="Подати заявку в TUM", steps=["Подати заявку [tool: submit_application]"])],
        executor_responses=[AIMessage(content="", tool_calls=[_tc("c1", "submit_application", _sample_submit_args())])],
        replan_responses=[ReplanDecision(action="finish", reasoning="Ок", final_answer="Подано з новими даними.")],
    )
    app = build_plan_execute_graph(fake_llm, checkpointer=saver, db_path=db_path)
    cfg = {"configurable": {"thread_id": "t-edit"}, "recursion_limit": recursion_limit_for()}

    # 1-й interrupt
    app.invoke(make_initial_state("Подай заявку в TUM"), config=cfg)
    # Невалідний edit (поганий email) -> повторний interrupt із validation_error
    paused_retry = app.invoke(
        Command(resume={"decision": "edit", "updated_args": {"applicant_email": "bad-email"}}),
        config=cfg,
    )
    assert "__interrupt__" in paused_retry
    assert "validation_error" in paused_retry["__interrupt__"][0].value

    # Валідний edit -> виконується з новими параметрами
    done = app.invoke(
        Command(resume={"decision": "edit", "updated_args": {"specialty": "Data Science", "application_fee_eur": 90.0}}),
        config=cfg,
    )
    conn.close()

    assert done["completed"] is True
    rows = list_submitted_applications(db_path)
    assert len(rows) == 1
    assert rows[0]["specialty"] == "Data Science" and rows[0]["application_fee_eur"] == 90.0


def test_hitl_three_invalid_edits_fail_safe_to_reject(tmp_path):
    """Три невалідні edit поспіль (початковий interrupt + 2 повтори) -> fail-safe reject без запису в БД.

    Також перевіряє порядкове зіставлення resume-значень: кожна наступна відповідь потрапляє
    у наступний interrupt() цього ж вузла (поле attempt у payload зростає 1, 2).
    """
    db_path = str(tmp_path / "hitl_three_invalid.db")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    fake_llm = ScriptedLLM(
        plan_responses=[Plan(goal="Подати заявку в TUM", steps=["Подати заявку [tool: submit_application]"])],
        executor_responses=[AIMessage(content="", tool_calls=[_tc("c1", "submit_application", _sample_submit_args())])],
        replan_responses=[ReplanDecision(action="finish", reasoning="Ок", final_answer="Не повинно викликатись.")],
    )
    app = build_plan_execute_graph(fake_llm, checkpointer=saver, db_path=db_path)
    cfg = {"configurable": {"thread_id": "t-three-invalid"}, "recursion_limit": recursion_limit_for()}
    bad_edit = {"decision": "edit", "updated_args": {"applicant_email": "bad-email"}}

    paused = app.invoke(make_initial_state("Подай заявку в TUM"), config=cfg)
    assert "__interrupt__" in paused

    for expected_attempt in (1, 2):
        paused = app.invoke(Command(resume=bad_edit), config=cfg)
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["attempt"] == expected_attempt

    done = app.invoke(Command(resume=bad_edit), config=cfg)
    conn.close()

    assert "__interrupt__" not in done
    assert done["user_rejected"] is True and done["stop_reason"] == "user_rejected"
    assert fake_llm.replan_calls == 0  # детермінований вихід без LLM
    assert len(list_submitted_applications(db_path)) == 0


def test_hitl_idempotency_key_uses_thread_id_from_config(tmp_path):
    """thread_id для ключа береться з config (у стані його немає): різні треди -> різні ключі."""
    db_path = str(tmp_path / "hitl_keys.db")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    for thread_id in ("thread-A", "thread-B"):
        fake_llm = ScriptedLLM(
            plan_responses=[Plan(goal="Подати заявку в TUM", steps=["Подати заявку [tool: submit_application]"])],
            executor_responses=[AIMessage(content="", tool_calls=[_tc("c1", "submit_application", _sample_submit_args())])],
            replan_responses=[ReplanDecision(action="finish", reasoning="Ок", final_answer="Подано.")],
        )
        app = build_plan_execute_graph(fake_llm, checkpointer=saver, db_path=db_path)
        cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit_for()}
        state = make_initial_state("Подай заявку в TUM")
        assert "thread_id" not in state  # поля thread_id у стані немає свідомо
        app.invoke(state, config=cfg)
        app.invoke(Command(resume={"decision": "approve"}), config=cfg)
    conn.close()

    keys = sorted(row["idempotency_key"] for row in list_submitted_applications(db_path))
    assert keys == ["thread-A:1", "thread-B:1"]


def test_hitl_unknown_decision_fails_safe_to_reject(tmp_path):
    db_path = str(tmp_path / "hitl_unknown.db")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    fake_llm = ScriptedLLM(
        plan_responses=[Plan(goal="Подати заявку", steps=["Подати [tool: submit_application]"])],
        executor_responses=[AIMessage(content="", tool_calls=[_tc("c1", "submit_application", _sample_submit_args())])],
    )
    app = build_plan_execute_graph(fake_llm, checkpointer=saver, db_path=db_path)
    cfg = {"configurable": {"thread_id": "t-unknown"}, "recursion_limit": recursion_limit_for()}

    app.invoke(make_initial_state("Подай заявку"), config=cfg)
    done = app.invoke(Command(resume={"decision": "maybe_later"}), config=cfg)
    conn.close()

    assert done["user_rejected"] is True
    assert len(list_submitted_applications(db_path)) == 0


def test_hitl_mixed_safe_and_risky_calls_and_idempotency(tmp_path):
    db_path = str(tmp_path / "hitl_mixed.db")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    # Одночасно безпечний tool + ризиковий tool в одному AIMessage
    fake_llm = ScriptedLLM(
        plan_responses=[Plan(goal="Вимоги + заявка", steps=["Перевірити й подати"])],
        executor_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _tc("c_safe", "get_admission_requirements", {"university": "TUM"}),
                    _tc("c_risk", "submit_application", _sample_submit_args()),
                ],
            )
        ],
        replan_responses=[ReplanDecision(action="finish", reasoning="Ок", final_answer="Готово.")],
    )
    app = build_plan_execute_graph(fake_llm, checkpointer=saver, db_path=db_path)
    cfg = {"configurable": {"thread_id": "t-mixed"}, "recursion_limit": recursion_limit_for()}

    paused = app.invoke(make_initial_state("Вимоги TUM і заявка"), config=cfg)
    assert "__interrupt__" in paused
    # Безпечний tool уже виконався до зупинки на HITL
    assert any("get_admission_requirements" in r for r in app.get_state(cfg).values["results"])

    app.invoke(Command(resume={"decision": "approve"}), config=cfg)
    conn.close()
    assert len(list_submitted_applications(db_path)) == 1

    # Ідемпотентність: повторний виклик із тим самим ключем не додає дубль
    first_key = list_submitted_applications(db_path)[0]["idempotency_key"]
    replay = json.loads(submit_application_idempotent(_sample_submit_args(), first_key, db_path=db_path))
    assert replay["idempotent_replay"] is True
    assert len(list_submitted_applications(db_path)) == 1


# 5. Тести персистентності SqliteSaver та ізоляції thread_id
def test_sqlite_persistence_and_thread_isolation(tmp_path):
    db_path = str(tmp_path / "persist.db")

    # Фаза 1: зупиняємося після 1-го кроку
    conn1 = sqlite3.connect(db_path, check_same_thread=False)
    saver1 = SqliteSaver(conn1)
    llm1 = ScriptedLLM(
        plan_responses=[
            Plan(
                goal="Дізнатись вимоги TUM і вартість",
                steps=["Вимоги TUM [tool: get_admission_requirements]", "Вартість TUM [tool: estimate_total_cost]"],
            )
        ],
        executor_responses=[
            AIMessage(content="", tool_calls=[_tc("p1", "get_admission_requirements", {"university": "TUM"})]),
        ],
    )
    app1 = build_plan_execute_graph(llm1, checkpointer=saver1, interrupt_after=["executor"], db_path=db_path)
    cfg1 = {"configurable": {"thread_id": "session-1"}, "recursion_limit": recursion_limit_for()}
    app1.invoke(make_initial_state("Вимоги і вартість TUM"), config=cfg1)
    assert len(app1.get_state(cfg1).values["results"]) == 1
    conn1.close()

    # Фаза 2: нове з'єднання та новий граф відновлюють стан і завершують 2-й крок
    conn2 = sqlite3.connect(db_path, check_same_thread=False)
    saver2 = SqliteSaver(conn2)
    llm2 = ScriptedLLM(
        executor_responses=[
            AIMessage(content="", tool_calls=[_tc("p2", "estimate_total_cost", {"university": "TUM"})]),
        ],
        replan_responses=[ReplanDecision(action="finish", reasoning="Готово", final_answer="TUM: 16000 EUR/рік")],
    )
    app2 = build_plan_execute_graph(llm2, checkpointer=saver2, db_path=db_path)
    restored = app2.get_state(cfg1).values
    assert restored["current_step"] == 1 and len(restored["results"]) == 1

    done1 = app2.invoke(None, config=cfg1)
    assert done1["completed"] is True and len(done1["results"]) == 2

    # Незалежна сесія session-2 не бачить даних session-1
    cfg2 = {"configurable": {"thread_id": "session-2"}, "recursion_limit": recursion_limit_for()}
    llm3 = ScriptedLLM(
        plan_responses=[Plan(goal="Вимоги CUNI", steps=["Вимоги CUNI [tool: get_admission_requirements]"])],
        executor_responses=[
            AIMessage(content="", tool_calls=[_tc("p3", "get_admission_requirements", {"university": "CUNI"})])
        ],
        replan_responses=[ReplanDecision(action="finish", reasoning="Ок", final_answer="CUNI: GPA 3.0")],
    )
    app3 = build_plan_execute_graph(llm3, checkpointer=saver2, db_path=db_path)
    done2 = app3.invoke(make_initial_state("Вимоги CUNI"), config=cfg2)
    conn2.close()

    assert done2["completed"] is True
    assert all("TUM" not in r for r in done2["results"])
    assert any("CUNI" in r for r in done2["results"])