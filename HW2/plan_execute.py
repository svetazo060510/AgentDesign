"""Граф Plan-and-Execute у LangGraph: planner, executor, hitl_gate, hitl_execute, replanner."""

import operator
import re
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, field_validator

from config import call_with_retry, extract_text, normalize_answer_text, safe_structured_invoke
from hitl import RISKY_TOOLS, hitl_gate_node, make_hitl_execute_node
from knowledge import search_knowledge
from safety import (
    MAX_REPLANS,
    MAX_TOTAL_STEPS,
    is_oscillating,
    make_call_hash,
)
from tools import DEFAULT_DB_PATH, DOMAIN_TOOLS, submit_application

# Повний набір інструментів ДЗ №1 + RAG + ризиковий submit_application
ALL_TOOLS = [*DOMAIN_TOOLS, search_knowledge, submit_application]

# Фрази в результаті tool, які сигналізують replanner, що варто переглянути план
ISSUE_MARKERS = ("не знайдено", "помилка", "tool не викликано", "неоднозначна")


# Pydantic-моделі для structured output
class Plan(BaseModel):
    """Структурований покроковий план виконання запиту користувача."""

    goal: str = Field(description="Головна ціль запиту користувача українською мовою")
    steps: list[str] = Field(
        description=(
            "Список із 2-5 конкретних кроків українською. "
            "Кожен крок має вигляд: 'Опис кроку [tool: назва_інструменту]'."
        )
    )

    @field_validator("steps")
    @classmethod
    def validate_steps(cls, v: list[str]) -> list[str]:
        cleaned = [s.strip() for s in v if s and s.strip()]
        if not 1 <= len(cleaned) <= 6:
            raise ValueError("План має містити від 1 до 6 непорожніх кроків.")
        return cleaned


class ReplanDecision(BaseModel):
    """Рішення вузла replanner: продовжити план, змінити його або завершити роботу."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=виконати наступний крок, replan=змінити залишок плану, finish=завершити"
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Оновлений список кроків, що залишилися (лише якщо action='replan').",
    )
    reasoning: str = Field(description="Коротке обґрунтування рішення українською мовою")
    final_answer: Optional[str] = Field(
        default=None,
        description=(
            "Повна фінальна відповідь користувачу українською з усіма числами й фактами з результатів "
            "(обов'язково заповнити, якщо action='finish')."
        ),
    )


# Стан графа (усі поля JSON-сумісні для збереження в SqliteSaver)
class PlanExecuteState(TypedDict):
    """Стан Plan-and-Execute агента, що передається між вузлами графа."""

    messages: Annotated[list, operator.add]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    replan_count: int
    total_steps: int
    tool_history: list[str]
    tool_calls_log: list[dict[str, Any]]
    pending_tool_call: Optional[dict[str, Any]]
    hitl_decision: Optional[dict[str, Any]]
    user_rejected: bool
    completed: bool
    final_answer: str
    stop_reason: str


def make_initial_state(query: str) -> PlanExecuteState:
    """Створює чистий початковий стан для нового запиту користувача."""
    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "replan_count": 0,
        "total_steps": 0,
        "tool_history": [],
        "tool_calls_log": [],
        "pending_tool_call": None,
        "hitl_decision": None,
        "user_rejected": False,
        "completed": False,
        "final_answer": "",
        "stop_reason": "",
    }


def _describe_tools_for_planner(tools: list[Any]) -> str:
    """Формує короткий каталог доступних інструментів для промпту planner."""
    lines = []
    for t in tools:
        first_line = (t.description or "").strip().splitlines()[0]
        lines.append(f"- {t.name}: {first_line}")
    return "\n".join(lines)


def build_plan_execute_graph(
    llm: Any,
    tools: list[Any] = ALL_TOOLS,
    checkpointer: Any = None,
    replan_mode: Literal["always", "smart"] = "smart",
    max_replans: int = MAX_REPLANS,
    max_total_steps: int = MAX_TOTAL_STEPS,
    db_path: str = DEFAULT_DB_PATH,
    interrupt_after: Optional[list[str]] = None,
):
    """Граф Plan-and-Execute з 5 вузлами: planner, executor, hitl_gate, hitl_execute, replanner."""
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)
    tools_catalog = _describe_tools_for_planner(tools)

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол 1: генерує покроковий план через structured output (Plan)."""
        user_query = extract_text(state["messages"][0].content) if state["messages"] else ""
        prompt = [
            SystemMessage(
                content=(
                    "Ти — планувальник асистента зі вступу до закордонних університетів (демонстраційні дані).\n"
                    "Розбий запит користувача на 2-5 конкретних послідовних кроків (для простого запиту можна 1-2).\n"
                    "Кожен крок оформлюй у форматі: 'Короткий опис дії [tool: назва_інструменту]'.\n"
                    "Правила вибору інструментів:\n"
                    "- Для довідкових правил (візи, Sperrkonto, CAS, апостиль, нострифікація, GPA, SoP, DAAD, IELTS) "
                    "використовуй ТІЛЬКИ [tool: search_knowledge].\n"
                    "- Для підбору вишів, порогів вступу, шансів і кошторису — відповідні табличні tools.\n"
                    "- Для подачі заявки — [tool: submit_application] (лише якщо користувач прямо просить подати заявку).\n"
                    "- НЕ додавай окремий крок 'сформувати відповідь', фіналізацію зробить replanner.\n\n"
                    f"Доступні інструменти:\n{tools_catalog}"
                )
            ),
            HumanMessage(content=f"Запит користувача: {user_query}"),
        ]
        plan = safe_structured_invoke(
            llm,
            prompt,
            Plan,
            fallback_fn=lambda: Plan(goal=user_query, steps=[user_query]),
        )
        return {
            "goal": plan.goal,
            "plan": plan.steps,
            "current_step": 0,
            "results": [],
            "replan_count": 0,
            "total_steps": 0,
            "tool_history": [],
            "tool_calls_log": [],
            "pending_tool_call": None,
            "hitl_decision": None,
            "user_rejected": False,
            "completed": False,
            "final_answer": "",
            "stop_reason": "",
            "messages": [AIMessage(content=f"План ({plan.goal}): {plan.steps}")],
        }

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол 2: виконує поточний крок плану, перевіряє ліміти й осциляції, відокремлює ризикові tools."""
        plan = state.get("plan") or []
        step_idx = state.get("current_step", 0)
        total_steps = state.get("total_steps", 0)
        results = list(state.get("results") or [])
        tool_history = list(state.get("tool_history") or [])
        tool_calls_log = list(state.get("tool_calls_log") or [])

        if step_idx >= len(plan):
            return {"completed": True, "stop_reason": "completed"}

        if total_steps >= max_total_steps:
            msg = f"Досягнуто ліміт кроків виконання ({max_total_steps})."
            return {
                "stop_reason": "max_total_steps",
                "messages": [AIMessage(content=msg)],
            }

        current_step_text = plan[step_idx]
        new_total_steps = total_steps + 1
        user_query = extract_text(state["messages"][0].content) if state["messages"] else ""

        prompt = [
            SystemMessage(
                content=(
                    "Ти — виконавець одного кроку плану асистента зі вступу за кордон.\n"
                    "Виконай ЛИШЕ поточний крок, викликавши потрібний інструмент із коректними аргументами.\n"
                    "Спирайся на попередні результати (наприклад, id знайденого університету). "
                    "Нічого не вигадуй; шкала GPA 0.0-4.0."
                )
            ),
            HumanMessage(
                content=(
                    f"Початковий запит: {user_query}\n"
                    f"Поточний крок ({step_idx + 1}/{len(plan)}): {current_step_text}\n"
                    f"Попередні результати:\n{chr(10).join(results) if results else '(немає)'}"
                )
            ),
        ]

        response = call_with_retry(lambda: llm_with_tools.invoke(prompt))
        raw_calls = getattr(response, "tool_calls", None) or []

        safe_calls = [tc for tc in raw_calls if tc["name"] not in RISKY_TOOLS]
        risky_calls = [tc for tc in raw_calls if tc["name"] in RISKY_TOOLS]

        # 1. Перевірка осциляцій у ковзному вікні до виконання інструментів
        for tc in raw_calls:
            call_hash = make_call_hash(tc["name"], tc.get("args"))
            if is_oscillating(tool_history, call_hash):
                msg = (
                    f"Виявлено зациклення/осциляцію: інструмент '{tc['name']}' повторився "
                    "занадто часто в ковзному вікні. Зупиняю виконання."
                )
                return {
                    "total_steps": new_total_steps,
                    "stop_reason": "oscillation",
                    "results": [*results, f"Крок {len(results) + 1} [guard]: {msg}"],
                    "messages": [AIMessage(content=msg)],
                }

        # 2. Виконуємо всі безпечні виклики послідовно; у results пишемо сирий вивід (до 800 символів)
        for tc in safe_calls:
            name = tc["name"]
            args = tc.get("args") or {}
            tool_history.append(make_call_hash(name, args))
            tool_calls_log.append({"name": name, "args": args})

            tool_fn = tools_by_name.get(name)
            if tool_fn is None:
                raw_out = f"Помилка: інструмент '{name}' не знайдено."
            else:
                try:
                    raw_out = str(tool_fn.invoke(args))
                except Exception as exc:
                    raw_out = f"Помилка валідації/виконання {name}: {exc}"

            step_num = len(results) + 1
            results.append(f"Крок {step_num} [{name}]: {raw_out[:800]}")

        # 3. Якщо є ризиковий виклик -> перший іде в pending_tool_call (у hitl_gate), решта відкладаються
        if risky_calls:
            first_risky = risky_calls[0]
            tool_history.append(make_call_hash(first_risky["name"], first_risky.get("args")))
            tool_calls_log.append({"name": first_risky["name"], "args": first_risky.get("args") or {}})

            for extra in risky_calls[1:]:
                step_num = len(results) + 1
                results.append(
                    f"Крок {step_num} [{extra['name']}]: відкладено — подайте окремим кроком."
                )

            return {
                "total_steps": new_total_steps,
                "results": results,
                "tool_history": tool_history,
                "tool_calls_log": tool_calls_log,
                "pending_tool_call": {
                    "name": first_risky["name"],
                    "args": first_risky.get("args") or {},
                },
                "messages": [AIMessage(content=f"Передано на підтвердження HITL: {first_risky['name']}")],
            }

        # 4. Якщо LLM не викликала жодного інструменту
        if not safe_calls:
            step_num = len(results) + 1
            text = extract_text(response.content)
            expected_tool = re.search(r"\[tool:\s*([a-zA-Z0-9_]+)\]", current_step_text)
            if expected_tool:
                entry = (
                    f"Крок {step_num}: tool не викликано (очікувався {expected_tool.group(1)}). "
                    f"Текст LLM: {text[:400]}"
                )
            else:
                entry = f"Крок {step_num} [LLM]: {text[:600]}"
            results.append(entry)

        return {
            "current_step": step_idx + 1,
            "total_steps": new_total_steps,
            "results": results,
            "tool_history": tool_history,
            "tool_calls_log": tool_calls_log,
            "pending_tool_call": None,
            "messages": [AIMessage(content=results[-1])],
        }

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол 5: оцінює прогрес, керує переплануванням і формує фінальну відповідь."""
        plan = state.get("plan") or []
        step_idx = state.get("current_step", 0)
        results = list(state.get("results") or [])
        replan_count = state.get("replan_count", 0)
        stop_reason = state.get("stop_reason", "")
        goal = state.get("goal", "")

        # 1. Детермінований вихід при відмові оператора (без виклику LLM!)
        if state.get("user_rejected"):
            summary = "\n".join(results)
            answer = (
                "Подачу заявки скасовано за рішенням користувача (HITL reject).\n\n"
                f"Історія виконаних кроків:\n{summary}"
            )
            return {
                "completed": True,
                "stop_reason": "user_rejected",
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
            }

        # 2. Детермінований вихід при спрацюванні захисних лімітів
        if stop_reason in ("max_total_steps", "oscillation", "max_replans"):
            summary = "\n".join(results) if results else "(даних не зібрано)"
            answer = (
                f"Виконання зупинено захисним механізмом ({stop_reason}).\n\n"
                f"Зібрані до зупинки результати (демонстраційні дані):\n{summary}"
            )
            return {
                "completed": True,
                "stop_reason": stop_reason,
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
            }

        # 3. Режим smart: якщо є ще кроки й останній результат без помилок -> continue без виклику LLM
        last_result_lower = results[-1].lower() if results else ""
        has_issue = any(marker in last_result_lower for marker in ISSUE_MARKERS)
        if replan_mode == "smart" and step_idx < len(plan) and not has_issue:
            return {}

        # 4. Виклик LLM-replanner через safe_structured_invoke
        remaining = plan[step_idx:]
        prompt = [
            SystemMessage(
                content=(
                    "Ти — replanner асистента зі вступу до закордонних університетів.\n"
                    "Оціни виконані результати відносно цілі:\n"
                    "- Якщо всі потрібні дані зібрано (або залишилось 0 кроків і перепланування не потрібне) — "
                    "обери action='finish' і напиши повну зрозумілу відповідь українською в final_answer "
                    "(зі збереженням усіх точних чисел із результатів; вкажи, що дані демонстраційні).\n"
                    "- Якщо останній крок не дав результату (наприклад, у вибраній країні немає програм у бюджеті) "
                    "і потрібно змінити подальші кроки — обери action='replan' і задай updated_steps у форматі "
                    "'Опис [tool: назва]'.\n"
                    "- Якщо поточний план актуальний і ще є невиконані кроки — обери action='continue'."
                )
            ),
            HumanMessage(
                content=(
                    f"Ціль: {goal}\n"
                    f"Виконано кроків поточного плану: {step_idx}/{len(plan)}\n"
                    f"Залишок плану: {remaining}\n"
                    f"Використано перепланувань: {replan_count}/{max_replans}\n"
                    f"Результати:\n{chr(10).join(results) if results else '(немає)'}"
                )
            ),
        ]

        def _fallback() -> ReplanDecision:
            if step_idx >= len(plan):
                return ReplanDecision(
                    action="finish",
                    reasoning="Fallback: усі кроки плану виконано.",
                    final_answer="Зібрані результати (демонстраційні дані):\n" + "\n".join(results),
                )
            return ReplanDecision(action="continue", reasoning="Fallback: продовжуємо план.")

        decision = safe_structured_invoke(llm, prompt, ReplanDecision, fallback_fn=_fallback)

        if decision.action == "replan" and decision.updated_steps:
            if replan_count >= max_replans:
                answer = (
                    f"Досягнуто ліміт перепланувань ({max_replans}).\n\n"
                    f"Зібрані результати:\n{chr(10).join(results)}"
                )
                return {
                    "completed": True,
                    "stop_reason": "max_replans",
                    "final_answer": answer,
                    "messages": [AIMessage(content=answer)],
                }
            return {
                "plan": decision.updated_steps,
                "current_step": 0,
                "replan_count": replan_count + 1,
                "messages": [
                    AIMessage(content=f"Перепланування ({decision.reasoning}): {decision.updated_steps}")
                ],
            }

        if decision.action == "finish" or step_idx >= len(plan):
            raw_answer = decision.final_answer or (
                "Зібрані результати (демонстраційні дані):\n" + "\n".join(results)
            )
            final_text = normalize_answer_text(raw_answer)
            return {
                "completed": True,
                "stop_reason": "completed",
                "final_answer": final_text,
                "messages": [AIMessage(content=final_text)],
            }

        # continue
        return {"messages": [AIMessage(content=f"Продовжуємо план: {decision.reasoning}")]}

    def after_executor(state: PlanExecuteState) -> Literal["hitl_gate", "replanner"]:
        """Якщо executor виявив ризиковий tool -> hitl_gate, інакше -> replanner."""
        if state.get("pending_tool_call"):
            return "hitl_gate"
        return "replanner"

    def after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        """Якщо задача завершена -> END, інакше -> наступний крок в executor."""
        if state.get("completed"):
            return END
        return "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("hitl_gate", hitl_gate_node)
    graph.add_node("hitl_execute", make_hitl_execute_node(db_path=db_path))
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", after_executor)
    graph.add_edge("hitl_gate", "hitl_execute")
    graph.add_edge("hitl_execute", "replanner")
    graph.add_conditional_edges("replanner", after_replanner)

    return graph.compile(checkpointer=checkpointer, interrupt_after=interrupt_after)