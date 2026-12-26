"""Порівняльна мультиагентна система на CrewAI (Process.hierarchical + MCPServerStdio)."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from crewai import Agent, Crew, LLM, Process, Task
from crewai.mcp import MCPServerStdio
from crewai.mcp.filters import create_static_tool_filter
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

import config
import guardrails as gr
import tools_legacy as tl
import mas_langgraph as mas_lg
import observability as obs

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
MCP_SERVER_SCRIPT = PROJECT_ROOT / "mcp_server.py"
_OTEL_INSTRUMENTED = False

ADVISOR_READ_ONLY_MCP_TOOLS: list[str] = [
    "search_universities",
    "get_admission_requirements",
    "check_eligibility",
    "estimate_total_cost",
]


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, num)


def _setup_crewai_telemetry() -> bool:
    """Вмикає OpenInference-інструментацію CrewAI, якщо активний LangSmith."""
    global _OTEL_INSTRUMENTED
    if _OTEL_INSTRUMENTED or not obs.is_langsmith_enabled():
        return _OTEL_INSTRUMENTED
    try:
        from openinference.instrumentation.crewai import CrewAIInstrumentor

        CrewAIInstrumentor().instrument()
        _OTEL_INSTRUMENTED = True
        logger.info("CrewAI OpenInference інструментацію активовано.")
    except Exception as exc:
        logger.debug("CrewAI інструментацію пропущено: %s", exc)
    return _OTEL_INSTRUMENTED


def build_crewai_llm(
    *,
    model_name: str | None = None,
    temperature: float = 0.0,
) -> LLM:
    """Створює CrewAI LLM, узгоджений із config.py (OpenRouter або Gemini)."""
    provider = config.get_llm_provider()
    active_model = model_name or config.get_active_model_name()

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Відсутній OPENROUTER_API_KEY у .env для CrewAI.")
        or_model = (
            active_model
            if active_model.startswith("openrouter/")
            else f"openrouter/{active_model}"
        )
        return LLM(
            model=or_model,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
        )

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Відсутній GOOGLE_API_KEY у .env для CrewAI.")
    gem_model = (
        active_model
        if active_model.startswith("gemini/")
        else f"gemini/{active_model}"
    )
    return LLM(model=gem_model, api_key=api_key, temperature=temperature)


class KnowledgeSearchTool(BaseTool):
    """Локальний RAG-інструмент CrewAI поверх спільної бази знань ChromaDB."""

    name: str = "search_knowledge"
    description: str = (
        "Шукає інформацію в локальній базі знань про візи, Sperrkonto, "
        "uni-assist/VPD, стипендії DAAD/NAWA/Chevening, Studielink, "
        "DreamApply, НМТ/ЄВІ, апостиль та SOP/CV."
    )
    args_schema: type[BaseModel] = tl.SearchKnowledgeInput
    kb: Any = Field(exclude=True)

    def _run(self, query: str, top_k: int = 3) -> str:
        res = self.kb.search(query, top_k=top_k)
        data = res.get("data") or {}
        if data.get("documents"):
            # Той самий захист від indirect injection, що й у LangGraph.
            data["documents"] = [
                d for d in data["documents"]
                if gr.scan_untrusted_text(d.get("content", ""), source="crewai_rag").allowed
            ]
            data["count"] = len(data["documents"])
        return json.dumps(res, ensure_ascii=False)


def _extract_crew_usage(crew_output: Any, model_name: str) -> dict[str, Any]:
    """Дістає токени з CrewOutput.token_usage та обчислює оціночну вартість."""
    usage = getattr(crew_output, "token_usage", None)
    prompt_tokens = 0
    completion_tokens = 0
    if usage is not None:
        if isinstance(usage, dict):
            prompt_tokens = _safe_int(usage.get("prompt_tokens"), 0)
            completion_tokens = _safe_int(usage.get("completion_tokens"), 0)
        else:
            prompt_tokens = _safe_int(getattr(usage, "prompt_tokens", 0), 0)
            completion_tokens = _safe_int(
                getattr(usage, "completion_tokens", 0), 0
            )

    total_tokens = prompt_tokens + completion_tokens
    raw_cost = config.estimate_cost_usd(
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    cost_usd = raw_cost if math.isfinite(raw_cost) else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_used": total_tokens,
        "usage_missing_count": 1 if total_tokens == 0 else 0,
        "cost_usd": cost_usd,
        "cost_is_estimate": True,
        "pricing_as_of": config.PRICING_AS_OF,
    }


def build_admissions_crew(
    *,
    user_query: str,
    knowledge_base: mas_lg.KnowledgeBase | None = None,
    applications_db_path: Path | None = None,
    verbose: bool = False,
) -> Crew:
    """Збирає ієрархічну команду CrewAI (3 агенти + manager_llm + MCPServerStdio)."""
    if not MCP_SERVER_SCRIPT.is_file():
        raise FileNotFoundError(f"Не знайдено MCP-сервер: {MCP_SERVER_SCRIPT}")

    kb = knowledge_base or mas_lg.KnowledgeBase()
    worker_llm = build_crewai_llm(temperature=0.0)
    manager_llm = build_crewai_llm(temperature=0.0)

    env = dict(os.environ)
    if applications_db_path is not None:
        env["APPLICATIONS_DB_PATH"] = str(applications_db_path)

    # Статичний фільтр: допускаємо лише 4 read-only MCP-інструменти
    advisor_mcp = MCPServerStdio(
        command=sys.executable,
        args=[str(MCP_SERVER_SCRIPT)],
        env=env,
        tool_filter=create_static_tool_filter(
            allowed_tool_names=ADVISOR_READ_ONLY_MCP_TOOLS
        ),
    )

    rag_researcher = Agent(
        role="RAG Admissions Researcher",
        goal=(
            "Знаходити точні правила віз, Sperrkonto, uni-assist/VPD, "
            "стипендій і документів у базі знань."
        ),
        backstory=(
            "Експерт із процедур міжнародного вступу. Спирається виключно на "
            "знайдені документи з search_knowledge та вказує ID джерел."
        ),
        tools=[KnowledgeSearchTool(kb=kb)],
        llm=worker_llm,
        allow_delegation=False,
        max_iter=3,
        verbose=verbose,
    )

    admissions_advisor = Agent(
        role="Admissions Catalog & Cost Advisor",
        goal=(
            "Підбирати університети, перевіряти вимоги GPA/IELTS і рахувати "
            "бюджет через MCP-інструменти."
        ),
        backstory=(
            "Консультант із каталогу вишів. Використовує виключно read-only "
            "MCP-інструменти і ніколи не вигадує цифри."
        ),
        mcps=[advisor_mcp],
        llm=worker_llm,
        allow_delegation=False,
        max_iter=4,
        verbose=verbose,
    )

    application_planner = Agent(
        role="Application Strategy Planner",
        goal=(
            "Формувати структурований покроковий план вступу та готувати "
            "параметри заявки без автономної відправки."
        ),
        backstory=(
            "Стратег із підготовки пакета документів. Готує чернетку "
            "параметрів і явно попереджає про необхідність HITL."
        ),
        mcps=[advisor_mcp],
        llm=worker_llm,
        allow_delegation=False,
        max_iter=3,
        verbose=verbose,
    )

    main_task = Task(
        description=(
            f"Запит абітурієнта: {user_query}\n\n"
            "Координуй роботу спеціалістів: залучай лише тих агентів, які "
            "потрібні для цього запиту. Сформуй чітку відповідь українською "
            "виключно на основі перевірених даних."
        ),
        expected_output=(
            "Структурована відповідь українською мовою з точними фактами, "
            "дедлайнами та сумами без вигаданих даних."
        ),
    )

    return Crew(
        agents=[rag_researcher, admissions_advisor, application_planner],
        tasks=[main_task],
        process=Process.hierarchical,
        manager_llm=manager_llm,
        tracing=False,
        verbose=verbose,
    )


def run_crewai_query(
    user_query: str,
    *,
    session_id: str = "crewai-default",
    rate_limiter: gr.RateLimiter | None = None,
    knowledge_base: mas_lg.KnowledgeBase | None = None,
    applications_db_path: Path | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Запускає запит через CrewAI з guardrails та збором метрик."""
    obs.setup_observability()
    _setup_crewai_telemetry()
    run_id = obs.new_run_id()
    model_name = config.get_active_model_name()

    in_res = gr.check_input_guardrails(
        user_query, session_id=session_id, rate_limiter=rate_limiter
    )
    if not in_res.allowed:
        return {
            "framework": "crewai",
            "run_id": run_id,
            "status": "blocked_input",
            "final_answer": in_res.reason,
            "guardrail_flags": in_res.flags,
            "elapsed_active_s": 0.0,
            "budget": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tokens_used": 0,
                "usage_missing_count": 0,
                "cost_usd": 0.0,
                "cost_is_estimate": True,
                "pricing_as_of": config.PRICING_AS_OF,
            },
        }

    t0 = time.monotonic()
    crew = build_admissions_crew(
        user_query=in_res.sanitized_text,
        knowledge_base=knowledge_base,
        applications_db_path=applications_db_path,
        verbose=verbose,
    )
    try:
        with obs.trace_span(
            "crewai_hierarchical_run",
            run_type="chain",
            inputs={"query": in_res.sanitized_text, "session_id": session_id},
            tags=["mas-admissions", "crewai"],
        ):
            crew_output = crew.kickoff()
    except Exception as exc:
        elapsed_s = round(max(0.0, time.monotonic() - t0), 4)
        logger.exception("Помилка виконання CrewAI (run_id=%s)", run_id)
        return {
            "framework": "crewai",
            "run_id": run_id,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "final_answer": f"Помилка виконання CrewAI: {type(exc).__name__}: {exc}",
            "guardrail_flags": [],
            "elapsed_active_s": elapsed_s,
            "budget": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tokens_used": 0,
                "usage_missing_count": 1,
                "cost_usd": 0.0,
                "cost_is_estimate": True,
                "pricing_as_of": config.PRICING_AS_OF,
            },
        }

    elapsed_s = round(max(0.0, time.monotonic() - t0), 4)
    raw_answer = str(getattr(crew_output, "raw", crew_output) or "")

    out_res = gr.check_output_guardrails(raw_answer, strict_numbers=False)
    usage = _extract_crew_usage(crew_output, model_name=model_name)
    usage["elapsed_active_s"] = elapsed_s

    return {
        "framework": "crewai",
        "run_id": run_id,
        "status": "completed",
        "final_answer": out_res.sanitized_text,
        "guardrail_flags": out_res.flags,
        "elapsed_active_s": elapsed_s,
        "budget": usage,
    }

