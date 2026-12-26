"""Таблиця детермінованої маршрутизації (без LLM): очікуваний маршрут для типових запитів.

`None` означає «правила не впевнені, рішення за LLM-supervisor». Таблиця робить
крихкість regex-маршрутизації виміряною: нова помилка маршруту = новий рядок тут.
"""
from __future__ import annotations

import pytest

import mas_langgraph as mas

PLANNER, RAG, FINISH = "application_planner", "rag_researcher", "finish"

FIRST_HOP = [
    # --- явний намір подати заявку / скласти план -> planner
    ("Подай мою заявку в TUM на MSc AI, Olena Koval, olena@example.com", PLANNER),
    ("Склади покроковий план вступу в Delft", PLANNER),
    ("Please submit my application to RWTH", PLANNER),
    ("Оформи заявку в Tartu", PLANNER),
    # --- заперечення НЕ є наміром подачі
    ("Не подавай заявку, просто розкажи про TUM", None),
    ("Do not submit my application yet, just compare options", None),
    # --- суто довідкові запити -> rag_researcher
    ("Що таке Sperrkonto і скільки на ньому тримати?", RAG),
    ("Як отримати апостиль на диплом?", RAG),
    ("Яка віза потрібна для навчання в Нідерландах?", RAG),
    ("How do I open a blocked account?", RAG),
    ("What is uni-assist and VPD?", RAG),
    ("Чи потрібні ECTS для вступу до магістратури?", RAG),
    ("I need a student visa checklist", RAG),
    # --- каталог/розрахунки або змішані запити -> LLM
    ("Підбери університети в Німеччині на AI до 5000 EUR", None),
    ("Скільки коштує навчання в TUM?", None),
    ("Яка віза потрібна для вступу в TUM і скільки це коштує?", None),
    ("Мій GPA 3.5, IELTS 6.5, чи проходжу в Tartu?", None),
    ("Порівняй Delft і RWTH за вартістю", None),
    ("Compare tuition fees in Germany and Netherlands", None),
    ("Find universities in Germany", None),
    # --- без доменних ознак -> LLM (supervisor вирішить finish/уточнення)
    ("Привіт", None),
    ("Який сьогодні курс біткоїна?", None),
    ("Що таке case study?", None),  # «case» не має збігатися з абревіатурою CAS
]

FOLLOW_UP = [
    (["rag_researcher"], "Що таке Sperrkonto?", FINISH),            # довідка закрита RAG
    (["rag_researcher"], "Яка віза потрібна в TUM і скільки це коштує?", None),
    (["admissions_advisor"], "Скільки коштує TUM?", None),
    (["rag_researcher", "admissions_advisor"], "Яка віза і вартість TUM?", FINISH),
    (["application_planner"], "Подай мою заявку в TUM", None),
]


@pytest.mark.parametrize(("query", "expected"), FIRST_HOP)
def test_first_hop_routing_table(query: str, expected: str | None) -> None:
    chosen, _reason = mas.route_by_rules(query, [])
    assert chosen == expected, f"{query!r}: очікувалось {expected}, отримано {chosen}"


@pytest.mark.parametrize(("visited", "query", "expected"), FOLLOW_UP)
def test_follow_up_routing_table(visited: list[str], query: str, expected: str | None) -> None:
    chosen, _reason = mas.route_by_rules(query, visited)
    assert chosen == expected


def test_routing_table_covers_every_deterministic_branch() -> None:
    reached = {mas.route_by_rules(q, [])[0] for q, _ in FIRST_HOP}
    assert {PLANNER, RAG, None} <= reached
