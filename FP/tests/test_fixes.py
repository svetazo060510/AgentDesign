"""Регресійні тести: HITL-превʼю, обґрунтованість email, зведення перевірок, аліаси."""
from __future__ import annotations

import hitl
import mas_langgraph as mas
import tools_legacy as tl


def test_hitl_preview_shows_exactly_what_will_be_saved() -> None:
    args = {"applicant_email": "olena@example.com", "university": "tum"}
    assert hitl._preview_args(args) == args


def test_hallucinated_email_is_rejected() -> None:
    args = {"applicant_email": "olena@example.com"}
    assert mas._submit_grounding_error(args, "Склади план вступу в TUM")
    assert not mas._submit_grounding_error(args, "Подай заявку, email: Olena@example.com")


def test_findings_use_tool_total_not_model_arithmetic() -> None:
    result = tl.estimate_total_cost(university="tum", years=2)
    text = mas._plan_findings(
        [{"tool": "estimate_total_cost", "status": "ok", "data": result["data"]}]
    )
    assert "31883" in text


def test_university_aliases_used_by_llm() -> None:
    for name in ("TU Munchen", "TU München", "TU Munich", "TUM"):
        uni = tl.find_university(name)
        assert uni is not None and uni["id"] == "tum", name


def test_polite_submit_forms_route_to_planner() -> None:
    for query in ("Подайте мою заявку в TUM", "Хочу, щоб ви надіслали: відправте заявку в TUM"):
        assert mas.route_by_rules(query, [])[0] == "application_planner"
    assert mas.route_by_rules("Не подавай заявку, тільки порахуй бюджет", [])[0] is None
