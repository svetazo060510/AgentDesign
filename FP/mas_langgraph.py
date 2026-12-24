"""Мультиагентна система вступу до університетів (LangGraph + MCP + Agentic RAG + HITL).

Архітектура:
- input_guardrail -> supervisor -> {rag_researcher, admissions_advisor, application_planner}
- application_planner: підграф Plan-and-Execute (planner -> executor -> replanner)
- export_hitl_node (interrupt + Command + SHA-256) -> output_guardrail -> END
- Персистентність: AsyncSqliteSaver (agent_state.db) окремо від applications.db
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Literal, TypedDict
import uuid

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

import config
import domain_tools as tl
import guardrails as gr
import hitl
import mcp_server
import observability as obs
from trajectory_logger import TrajectoryLogger

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
MCP_SERVER_SCRIPT = PROJECT_ROOT / "mcp_server.py"
KNOWLEDGE_DOCS_PATH = PROJECT_ROOT / "data" / "knowledge_docs.json"
RAG_COLLECTION_NAME = "admissions_knowledge_v1"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
MAX_DISTANCE: float = 0.52

# --- Детерміновані підказки маршрутизації для економії токенів і стабільності ---
SUBMIT_INTENT_RE = re.compile(
    r"(?i)(?:подай|подати|відправ|зареєструй|оформи)\s+(?:мою\s+)?заявк|"
    r"\bsubmit\s+(?:my\s+)?application\b"
)
MULTI_STEP_PLAN_RE = re.compile(
    r"(?i)(?:склади|побудуй|підготуй)\s+(?:покроков\w*\s+)?план\s+вступу|"
    r"\bstep[- ]by[- ]step\s+(?:admission\s+)?plan\b"
)
KNOWLEDGE_ONLY_RE = re.compile(
    r"(?i)\b(?:sperrkonto|blocked\s+account|uni-assist|vpd|studielink|ind|dreamapply|"
    r"trp|tłumacz|nawa|єдебо|нмт|єві|єфвв|cas|ihs|chevening|apostille|апостиль|"
    r"bavarian\s+formula|ects|statement\s+of\s+purpose|мотиваційн\w*\s+лист|"
    r"visa|sevis|f-1|i-20|віз[аиуоюі])\b"
)
CATALOG_OR_CALC_RE = re.compile(
    r"(?i)(?:підбер|знайд|пошук|список\s+університет|дедлайн|вимоги\s+(?:до\s+)?вступу|"
    r"порахуй|розрахуй|вартість|бюджет|чи\s+проходжу|чи\s+підходжу|шанси|"
    r"\bgpa\b|\bielts\b|\btum\b|\bdelft\b|\btartu\b|\brwth\b|\bedinburgh\b|кпі|уку)"
)

# --- Базові документи бази знань (fallback, якщо data/knowledge_docs.json відсутній) ---
KNOWLEDGE_DOCS: list[dict[str, str]] = [
    {
        "id": "doc_01_germany_sperrkonto",
        "title": "Німеччина: блокований рахунок (Sperrkonto) та студентська віза D",
        "topic": "germany_visa_finance",
        "content": (
            "Для отримання національної студентської візи категорії D у Німеччині "
            "абітурієнти з-поза ЄС повинні підтвердити фінансову спроможність через "
            "блокований рахунок Sperrkonto (Blocked Account). Орієнтовна сума становить "
            "11 904 EUR на рік (992 EUR на місяць). Популярні провайдери: Expatrio, "
            "Coracle та Fintiba. Альтернативою Sperrkonto є офіційне підтвердження "
            "стипендії (наприклад, DAAD) або порука Verpflichtungserklärung."
        ),
    },
    {
        "id": "doc_02_germany_uni_assist_vpd",
        "title": "Німеччина: портал uni-assist та документ VPD",
        "topic": "germany_application",
        "content": (
            "Багато німецьких університетів, зокрема TUM, вимагають попередньої "
            "перевірки іноземних дипломів через портал uni-assist для отримання VPD "
            "(Vorprüfungsdokumentation). Обробка VPD триває 4–6 тижнів, тому подавати "
            "документи варто заздалегідь до основного дедлайну вишу. Сервісний збір "
            "uni-assist становить 75 EUR за перший університет і 30 EUR за кожен наступний."
        ),
    },
    {
        "id": "doc_03_daad_scholarships",
        "title": "Стипендії DAAD та Deutschlandstipendium у Німеччині",
        "topic": "scholarships_germany",
        "content": (
            "Німецька служба академічних обмінів DAAD надає стипендії на магістратуру "
            "(зокрема Study Scholarships та EPOS), які зазвичай покривають 934–992 EUR "
            "на місяць, медичне страхування та витрати на дорогу. Дедлайни DAAD часто "
            "припадають на жовтень–листопад за рік до старту навчання. Також студенти "
            "можуть претендувати на Deutschlandstipendium (300 EUR/міс) за високий GPA."
        ),
    },
    {
        "id": "doc_04_netherlands_studielink_ind",
        "title": "Нідерланди: Studielink, міграційна служба IND та житло",
        "topic": "netherlands_admission",
        "content": (
            "Подача заявок до університетів Нідерландів (включно з TU Delft) "
            "відбувається через національний портал Studielink та внутрішній портал вишу. "
            "Для не-ЄС студентів університет виступає спонсором перед міграційною службою "
            "IND (MVV + дозвіл на проживання), вимагаючи підтвердження коштів на навчання "
            "й проживання (~14 400 EUR/рік). Пошук житла у Нідерландах критичний — "
            "реєструватися на житлові платформи потрібно одразу після отримання conditional offer."
        ),
    },
    {
        "id": "doc_05_estonia_dreamapply",
        "title": "Естонія: DreamApply, Tuition-Waiver Scholarship і дозвіл TRP",
        "topic": "estonia_admission",
        "content": (
            "Заявки до University of Tartu подаються через онлайн-платформу DreamApply "
            "зазвичай до 15 березня для іноземних абітурієнтів. Частина найкращих "
            "кандидатів на Computer Science і Data Science автоматично розглядається "
            "на Tuition-Waiver Scholarship (до 100% звільнення від оплати tuition). "
            "Для навчання понад 90 днів оформлюється довгострокова віза D або тимчасова "
            "посвідка на проживання TRP (Temporary Residence Permit)."
        ),
    },
    {
        "id": "doc_06_poland_nawa_translation",
        "title": "Польща: стипендія NAWA Banach, апостиль і присяжний переклад",
        "topic": "poland_admission",
        "content": (
            "Вступ до польських технічних вишів (як-от Warsaw University of Technology) "
            "потребує легалізації атестата або диплома (апостиль) та перекладу польською "
            "чи англійською мовою, часто засвідченого присяжним перекладачем "
            "(tłumacz przysięgły). Для громадян України діє стипендіальна програма "
            "NAWA Stefan Banach Scholarship, яка покриває навчання у державних вишах і "
            "щомісячну стипендію."
        ),
    },
    {
        "id": "doc_07_ukraine_nmt_evi_efvv",
        "title": "Україна: НМТ, ЄВІ/ЄФВВ та електронний кабінет ЄДЕБО",
        "topic": "ukraine_admission",
        "content": (
            "Вступ на бакалаврат в українські університети (КПІ, УКУ тощо) відбувається "
            "за результатами НМТ (Національного мультипредметного тесту), а на магістратуру — "
            "за результатами ЄВІ (єдиний вступний іспит з іноземної мови та ТЗНК) та "
            "ЄФВВ (єдине фахове вступне випробування). Заяви подаються через електронний "
            "кабінет вступника в ЄДЕБО з обов'язковим мотиваційним листом."
        ),
    },
    {
        "id": "doc_08_uk_cas_chevening",
        "title": "Велика Британія: CAS, Student Visa, IHS та стипендія Chevening",
        "topic": "uk_admission",
        "content": (
            "Після виконання всіх умов unconditional offer британський університет "
            "(наприклад, University of Edinburgh) видає номер CAS (Confirmation of "
            "Acceptance for Studies), необхідний для подачі на UK Student Visa. "
            "Окрім візового збору, сплачується медичний збір IHS (Immigration Health "
            "Surcharge). Повне фінансування магістратури можливе через державну стипендію "
            "Chevening Scholarship (потрібен досвід роботи від 2 років)."
        ),
    },
    {
        "id": "doc_09_english_certificates",
        "title": "Мовні сертифікати IELTS Academic, TOEFL iBT і Cambridge C1",
        "topic": "english_tests",
        "content": (
            "Більшість англомовних програм вимагають IELTS Academic (зазвичай 6.0–7.0, "
            "часто з мінімумом 5.5–6.5 по кожній секції) або TOEFL iBT (80–100+). "
            "Результати IELTS і TOEFL чинні рівно 2 роки на момент подачі заявки. "
            "Для окремих вишів сертифікат потрібно надсилати офіційно через тестовий центр "
            "або вказувати TRF-номер для онлайн-верифікації."
        ),
    },
    {
        "id": "doc_10_apostille_gpa_ects",
        "title": "Апостиль МОН, перерахунок GPA, Bavarian Formula та кредити ECTS",
        "topic": "credentials_gpa",
        "content": (
            "Для європейських вишів український диплом та додаток до нього зазвичай "
            "потребують штампа Apostille у МОН України та завіреного перекладу. "
            "Німецькі виші переводять середній бал за Bavarian Formula у шкалу 1.0–5.0 "
            "(де 1.0 — найкращий бал). На технічну магістратуру з Computer Science "
            "комісії перевіряють наявність достатньої кількості кредитів ECTS із "
            "математики, алгоритмів та програмування (Curricular Analysis)."
        ),
    },
    {
        "id": "doc_11_sop_cv_hitl_policy",
        "title": "Мотиваційний лист (SOP), академічне CV та правила HITL-подачі",
        "topic": "application_package_policy",
        "content": (
            "Сильний пакет документів містить Statement of Purpose (SOP, 1–2 сторінки з "
            "акцентом на академічні цілі та проєкти), структуроване академічне CV (формат "
            "Europass або чистий 1–2-сторінковий шаблон) і 1–2 рекомендаційні листи від "
            "викладачів чи техлідів. У нашому асистенті фактична подача заявки через "
            "submit_application завжди зупиняється на HITL-перевірці для підтвердження "
            "або редагування параметрів користувачем перед записом у базу."
        ),
    },
]


def load_knowledge_docs(path: Path = KNOWLEDGE_DOCS_PATH) -> list[dict[str, str]]:
    """Завантажує документи бази знань із JSON або повертає вбудований каталог."""
    if not path.is_file():
        return KNOWLEDGE_DOCS
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Некоректний формат бази знань у {path}")
    return [
        {
            "id": str(doc["id"]),
            "title": str(doc["title"]),
            "topic": str(doc["topic"]),
            "content": str(doc["content"]),
        }
        for doc in raw
    ]


def _tool_ok(data: dict[str, Any], hint: str | None = None) -> dict[str, Any]:
    return {"status": "ok", "data": data, "error": None, "hint": hint}


def _tool_err(error: str, hint: str | None = None) -> dict[str, Any]:
    return {"status": "error", "data": None, "error": error, "hint": hint}


# --- Pydantic v2 схеми для Structured Output ---
class RouteDecision(BaseModel):
    next_agent: Literal[
        "rag_researcher",
        "admissions_advisor",
        "application_planner",
        "finish",
    ] = Field(description="Наступний агент або 'finish'.")
    reason: str = Field(description="Коротке пояснення вибору маршруту українською.")


class RAGQueryRewrite(BaseModel):
    rewritten_query: str = Field(
        description="Переформульований запит із ключовими EN/UKR термінами."
    )
    rationale: str = Field(description="Коротке пояснення уточнення.")


class PlanStepSpec(BaseModel):
    tool_name: Literal[
        "search_universities",
        "get_admission_requirements",
        "check_eligibility",
        "estimate_total_cost",
        "submit_application",
    ] = Field(description="Назва дозволеного MCP-інструмента.")
    goal: str = Field(description="Коротка мета кроку українською.")
    args_json: str = Field(
        default="{}",
        description="JSON-об'єкт з аргументами інструмента.",
    )


class ApplicationPlan(BaseModel):
    steps: list[PlanStepSpec] = Field(
        default_factory=list,
        description="Упорядкований план до 4 кроків виконання.",
    )
    summary: str = Field(description="Резюме стратегії виконання плану.")


class ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue, replan або finish."
    )
    reason: str = Field(description="Причина рішення.")
    new_steps: list[PlanStepSpec] = Field(
        default_factory=list,
        description="Нові кроки (лише для action == 'replan').",
    )
    final_summary: str = Field(
        default="",
        description="Фінальне зведення українською для action == 'finish'.",
    )


# --- Спільний стан MAS ---
class MASState(TypedDict, total=False):
    user_query: str
    sanitized_query: str
    thread_id: str
    session_id: str
    run_id: str

    next_agent: str
    route_reason: str
    route_mode: str
    agents_visited: list[str]

    rag_docs: list[dict[str, Any]]
    rag_answer: str
    advisor_answer: str

    plan_steps: list[dict[str, Any]]
    current_step_idx: int
    plan_results: list[dict[str, Any]]
    replan_count: int
    planner_answer: str

    shared_context: dict[str, Any]
    tool_history: list[str]
    run_tool_outputs: list[dict[str, Any]]

    pending_action: dict[str, Any] | None
    pending_action_fingerprint: str
    hitl_status: str
    hitl_result: dict[str, Any]

    guardrail_blocked: bool
    guardrail_flags: list[str]
    guardrail_reason: str

    prompt_tokens: int
    completion_tokens: int
    llm_calls: int
    usage_missing_count: int
    elapsed_active_s: float
    cost_usd: float

    final_answer: str
    status: str
    error: str | None
    trajectory_events: list[dict[str, Any]]


# --- База знань ChromaDB (Agentic RAG) ---
class KnowledgeBase:
    """Локальна база знань на ChromaDB PersistentClient із порогом 0.52."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        collection_name: str = RAG_COLLECTION_NAME,
        max_distance: float = MAX_DISTANCE,
        embedding_function: Any | None = None,
        docs: list[dict[str, str]] | None = None,
    ) -> None:
        self.persist_dir = persist_dir or config.get_chroma_dir()
        self.collection_name = collection_name
        self.max_distance = float(max_distance)
        self._custom_ef = embedding_function
        self._docs = docs if docs is not None else load_knowledge_docs()
        self._collection: Any = None

    def _ensure_collection(self) -> Any:
        if self._collection is not None:
            return self._collection

        import chromadb
        from chromadb.utils.embedding_functions import (
            SentenceTransformerEmbeddingFunction,
        )

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_dir))
        ef = self._custom_ef or SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL_NAME
        )
        collection = client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

        existing_ids = set(collection.get(include=[]).get("ids") or [])
        missing = [doc for doc in self._docs if doc["id"] not in existing_ids]
        if missing:
            collection.upsert(
                ids=[doc["id"] for doc in missing],
                documents=[f"{doc['title']}\n{doc['content']}" for doc in missing],
                metadatas=[
                    {"title": doc["title"], "topic": doc["topic"]}
                    for doc in missing
                ],
            )
            logger.info(
                "Індексовано %d документів у ChromaDB (%s).",
                len(missing),
                self.persist_dir,
            )

        self._collection = collection
        return collection

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        max_distance: float | None = None,
    ) -> dict[str, Any]:
        """Шукає релевантні документи та фільтрує за порогом cosine distance."""
        clean_query = (query or "").strip()
        if not clean_query:
            return _tool_err("Порожній пошуковий запит до бази знань.")

        threshold = (
            self.max_distance if max_distance is None else float(max_distance)
        )
        collection = self._ensure_collection()
        k = max(1, min(int(top_k), len(self._docs)))
        raw = collection.query(
            query_texts=[clean_query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        accepted: list[dict[str, Any]] = []
        best_distance: float | None = None
        for doc_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            d_val = round(float(dist), 4)
            if best_distance is None or d_val < best_distance:
                best_distance = d_val
            if d_val <= threshold:
                accepted.append(
                    {
                        "id": str(doc_id),
                        "title": str((meta or {}).get("title", "")),
                        "topic": str((meta or {}).get("topic", "")),
                        "distance": d_val,
                        "content": str(doc_text),
                    }
                )

        hint = (
            None
            if accepted
            else (
                f"Жоден документ не пройшов поріг distance <= {threshold} "
                f"(найкращий: {best_distance})."
            )
        )
        return _tool_ok(
            {
                "query": clean_query,
                "max_distance": threshold,
                "best_distance": best_distance,
                "count": len(accepted),
                "documents": accepted,
            },
            hint=hint,
        )


# --- Хелпери ---
def _parse_json_object(raw: str) -> tuple[dict[str, Any], str | None]:
    """Розбирає JSON-рядок аргументів у dict та повертає помилку за наявності."""
    text = (raw or "").strip()
    if not text:
        return {}, None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {}, f"Невалідний JSON у args_json: {exc.msg}"
    if not isinstance(parsed, dict):
        return {}, "args_json має бути JSON-об'єктом."
    return parsed, None


def _record_event(
    state: dict[str, Any],
    tracker: TrajectoryLogger | None,
    agent_name: str,
    event_type: str,
    details: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Фіксує подію і в TrajectoryLogger, і в полі trajectory_events стану."""
    existing = list(state.get("trajectory_events") or [])
    if tracker is not None:
        ev = tracker.log_event(agent_name, event_type, details or {})
        return [*existing, ev.to_dict()]
    entry = {
        "step": len(existing) + 1,
        "agent_name": agent_name,
        "event_type": event_type,
        "details": details or {},
    }
    return [*existing, entry]


def _cache_put_bounded(
    cache: dict[str, Any],
    key: str,
    value: Any,
    max_size: int = config.MCP_CACHE_MAX_SIZE,
) -> dict[str, Any]:
    """Повертає оновлений словник кешу з обмеженням розміру."""
    updated = dict(cache)
    if key in updated:
        updated.pop(key)
    updated[key] = value
    while len(updated) > max_size:
        oldest_key = next(iter(updated))
        updated.pop(oldest_key)
    return updated


def _build_local_tools(
    applications_db_path: Path | None = None,
) -> dict[str, StructuredTool]:
    """Локальні LangChain-обгортки для офлайн-тестів."""

    def _submit(
        university: str,
        program: str,
        applicant_name: str,
        applicant_email: str,
        gpa: float | None = None,
        ielts: float | None = None,
        idempotency_key: str | None = None,
    ) -> str:
        return json.dumps(
            mcp_server.submit_application_record(
                university=university,
                program=program,
                applicant_name=applicant_name,
                applicant_email=applicant_email,
                gpa=gpa,
                ielts=ielts,
                idempotency_key=idempotency_key,
                db_path=applications_db_path,
            ),
            ensure_ascii=False,
        )

    def _wrap_json(fn: Any) -> Any:
        def _inner(**kwargs: Any) -> str:
            return json.dumps(fn(**kwargs), ensure_ascii=False)

        _inner.__name__ = fn.__name__
        _inner.__doc__ = fn.__doc__
        return _inner

    tools_list = [
        StructuredTool.from_function(
            func=_wrap_json(tl.search_universities),
            name="search_universities",
            description="Шукає університети за країною, рівнем, напрямом і tuition.",
            args_schema=tl.SearchUniversitiesInput,
        ),
        StructuredTool.from_function(
            func=_wrap_json(tl.get_admission_requirements),
            name="get_admission_requirements",
            description="Повертає вимоги вступу, дедлайн, документи та GPA/IELTS.",
            args_schema=tl.GetAdmissionRequirementsInput,
        ),
        StructuredTool.from_function(
            func=_wrap_json(tl.check_eligibility),
            name="check_eligibility",
            description="Перевіряє відповідність профілю абітурієнта вимогам вишу.",
            args_schema=tl.CheckEligibilityInput,
        ),
        StructuredTool.from_function(
            func=_wrap_json(tl.estimate_total_cost),
            name="estimate_total_cost",
            description="Розраховує повну вартість навчання з урахуванням стипендій.",
            args_schema=tl.EstimateTotalCostInput,
        ),
        StructuredTool.from_function(
            func=_submit,
            name="submit_application",
            description="Подає заявку на вступ (ризикова дія, вимагає HITL).",
            args_schema=mcp_server.SubmitApplicationInput,
        ),
    ]
    return {t.name: t for t in tools_list}


async def load_mcp_tools(
    applications_db_path: Path | None = None,
) -> dict[str, Any]:
    """Завантажує 5 MCP-інструментів із mcp_server.py через stdio."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    env = dict(os.environ)
    if applications_db_path is not None:
        env["APPLICATIONS_DB_PATH"] = str(applications_db_path)

    client = MultiServerMCPClient(
        {
            "admissions": {
                "command": sys.executable,
                "args": [str(MCP_SERVER_SCRIPT)],
                "transport": "stdio",
                "env": env,
            }
        }
    )
    tools = await client.get_tools()
    by_name = {t.name: t for t in tools}
    logger.info("Завантажено %d MCP-інструментів: %s", len(by_name), sorted(by_name))
    return by_name


async def _execute_guarded_read_tool(
    *,
    agent_name: str,
    tool_name: str,
    args: dict[str, Any],
    tools_by_name: dict[str, Any],
    state: dict[str, Any],
    tracker: TrajectoryLogger | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Безпечно виконує read-only інструмент і повертає (parsed_result, state_patch)."""
    perm = gr.check_tool_permission(agent_name, tool_name, args)
    if not perm.allowed:
        events = _record_event(
            state,
            tracker,
            agent_name,
            "guardrail",
            {
                "stage": "tool",
                "allowed": False,
                "tool": tool_name,
                "reason": perm.reason,
            },
        )
        res = _tool_err(perm.reason, hint="Обери дозволений інструмент.")
        return res, {
            "guardrail_flags": list(
                dict.fromkeys([*(state.get("guardrail_flags") or []), *perm.flags])
            ),
            "trajectory_events": events,
        }

    call_hash = config.make_call_hash(tool_name, args)
    history = list(state.get("tool_history") or [])
    if config.is_oscillating(history, call_hash):
        events = _record_event(
            state,
            tracker,
            agent_name,
            "oscillation_blocked",
            {"tool": tool_name, "args": args, "hash": call_hash},
        )
        res = _tool_err(
            f"Виявлено зациклення виклику '{tool_name}'.",
            hint="Використай уже зібрані дані та сформуй відповідь.",
        )
        return res, {
            "tool_history": [*history, call_hash],
            "trajectory_events": events,
        }

    shared_cache = dict(state.get("shared_context") or {})
    if gr.can_read_cache(agent_name, tool_name) and call_hash in shared_cache:
        cached_res = shared_cache[call_hash]
        events = _record_event(
            state,
            tracker,
            agent_name,
            "tool_call",
            {"tool": tool_name, "args": args, "cache_hit": True},
        )
        outputs = config.append_tool_output(
            state, tool_name, args, cached_res, cache_hit=True
        )
        return cached_res, {
            "tool_history": [*history, call_hash],
            "run_tool_outputs": outputs,
            "trajectory_events": events,
        }

    lc_tool = tools_by_name.get(tool_name)
    if lc_tool is None:
        res = _tool_err(f"Інструмент '{tool_name}' недоступний у поточній сесії.")
        return res, {"tool_history": [*history, call_hash]}

    events = _record_event(
        state,
        tracker,
        agent_name,
        "tool_call",
        {"tool": tool_name, "args": args, "cache_hit": False},
    )
    try:
        with obs.trace_span(
            f"tool:{tool_name}",
            run_type="tool",
            inputs={"agent": agent_name, "args": args},
        ):
            raw_res = await lc_tool.ainvoke(args)
        parsed = hitl._normalize_tool_output(raw_res)
    except Exception as exc:
        logger.warning("Збій інструмента %s: %s", tool_name, exc)
        parsed = _tool_err(
            f"Помилка виконання '{tool_name}': {type(exc).__name__}: {exc}"
        )

    events = _record_event(
        {"trajectory_events": events},
        tracker,
        agent_name,
        "tool_result",
        {
            "tool": tool_name,
            "status": parsed.get("status", "ok"),
            "error": parsed.get("error"),
        },
    )
    outputs = config.append_tool_output(
        state, tool_name, args, parsed, cache_hit=False
    )

    new_cache = shared_cache
    if parsed.get("status") == "ok" and gr.can_read_cache(agent_name, tool_name):
        new_cache = _cache_put_bounded(shared_cache, call_hash, parsed)

    return parsed, {
        "shared_context": new_cache,
        "tool_history": [*history, call_hash],
        "run_tool_outputs": outputs,
        "trajectory_events": events,
    }


def _merge_state_patch(
    state: dict[str, Any], patch: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(state)
    merged.update(patch)
    return merged


def _build_application_planner_subgraph(
    *,
    tools_by_name: dict[str, Any],
    tracker_ref: dict[str, TrajectoryLogger | None],
) -> Any:
    """Компілює підграф application_planner: planner -> executor -> replanner."""

    def _entry_router(state: MASState) -> str:
        steps = list(state.get("plan_steps") or [])
        idx = int(state.get("current_step_idx") or 0)
        return "executor" if steps and idx < len(steps) else "planner"

    async def planner_node(state: MASState) -> dict[str, Any]:
        tracker = tracker_ref.get("logger")
        query = state.get("sanitized_query") or state.get("user_query") or ""
        ok_budget, budget_reason = config.check_budget(state)
        if not ok_budget:
            return {
                "planner_answer": (
                    f"Планування зупинено через ліміт бюджету: {budget_reason}."
                ),
                "status": "budget_exceeded",
            }

        system_prompt = (
            "Ти — Application Planner у системі вступу до університетів.\n"
            "Склади компактний план (1–4 кроки) з дозволених інструментів і ТОЧНИХ ключів у args_json:\n"
            "- search_universities: {\"country\", \"degree_level\", \"field\", \"max_tuition_eur\", \"max_results\"}\n"
            "- get_admission_requirements: {\"university\"}\n"
            "- check_eligibility: {\"university\", \"gpa\", \"ielts\", \"annual_budget_eur\"}\n"
            "- estimate_total_cost: {\"university\", \"years\", \"scholarship_eur_per_year\", \"scholarship_tuition_pct\", \"currency\"}\n"
            "- submit_application: {\"university\", \"program\", \"applicant_name\", \"applicant_email\", \"gpa\", \"ielts\"}\n"
            "Правила:\n"
            "1. Додавай submit_application лише якщо користувач явно просить подати "
            "заявку й вказав університет, програму, ім'я та email.\n"
            "2. Використовуй лише вказані вище точні назви ключів у валідному JSON-рядку args_json."
        )
        t0 = time.monotonic()
        resp, used_model = await config.acall_with_fallback(
            lambda llm, _m: llm.with_structured_output(
                ApplicationPlan, include_raw=True
            ).ainvoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=query)]
            ),
            remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
        )
        budget_patch = config.record_usage(state, resp, t0, model_name=used_model)
        parsed = resp.get("parsed") if isinstance(resp, dict) else resp

        raw_steps: list[dict[str, Any]] = []
        plan_summary = ""
        parse_errors: list[str] = []
        if isinstance(parsed, ApplicationPlan):
            plan_summary = parsed.summary
            for spec in parsed.steps[: config.PLANNER_MAX_TOTAL_STEPS]:
                args_dict, parse_err = _parse_json_object(spec.args_json)
                if parse_err:
                    parse_errors.append(f"{spec.tool_name}: {parse_err}")
                raw_steps.append(
                    {
                        "tool_name": spec.tool_name,
                        "goal": spec.goal,
                        "args": args_dict,
                    }
                )

        events = _record_event(
            state,
            tracker,
            "application_planner",
            "plan_created",
            {
                "steps_count": len(raw_steps),
                "summary": plan_summary,
                "parse_errors": parse_errors,
            },
        )
        patch: dict[str, Any] = {
            **budget_patch,
            "plan_steps": raw_steps,
            "current_step_idx": 0,
            "plan_results": list(state.get("plan_results") or []),
            "replan_count": int(state.get("replan_count") or 0),
            "trajectory_events": events,
        }
        if not raw_steps:
            patch["planner_answer"] = (
                plan_summary
                or "Для подачі заявки вкажи університет, програму, ім'я та email."
            )
        return patch

    async def executor_node(state: MASState) -> dict[str, Any]:
        tracker = tracker_ref.get("logger")
        steps = list(state.get("plan_steps") or [])
        idx = int(state.get("current_step_idx") or 0)
        results = list(state.get("plan_results") or [])

        if idx >= len(steps):
            return {"current_step_idx": idx}

        step = steps[idx]
        tool_name = str(step.get("tool_name") or "")
        args = dict(step.get("args") or {})
        goal = str(step.get("goal") or "")

        if tool_name == "submit_application":
            if "name" in args:
                args.setdefault("applicant_name", args.pop("name"))
            if "email" in args:
                args.setdefault("applicant_email", args.pop("email"))

        if gr.is_risky_tool(tool_name):
            perm = gr.check_tool_permission("application_planner", tool_name, args)
            if not perm.allowed:
                events = _record_event(
                    state,
                    tracker,
                    "application_planner",
                    "guardrail",
                    {
                        "stage": "tool",
                        "allowed": False,
                        "tool": tool_name,
                        "reason": perm.reason,
                    },
                )
                return {
                    "plan_results": [
                        *results,
                        {
                            "step": idx,
                            "tool": tool_name,
                            "status": "blocked",
                            "error": perm.reason,
                        },
                    ],
                    "current_step_idx": idx + 1,
                    "planner_answer": f"Виклик '{tool_name}' заблоковано: {perm.reason}",
                    "trajectory_events": events,
                }

            pending_action, action_fp = hitl.build_pending_action(
                agent_name="application_planner",
                tool_name=tool_name,
                args=args,
                thread_id=str(state.get("thread_id") or "default"),
                tool_call_id=f"plan_step_{idx}_{uuid.uuid4().hex[:8]}",
                context_text=state.get("sanitized_query")
                or state.get("user_query")
                or "",
            )
            events = _record_event(
                state,
                tracker,
                "application_planner",
                "hitl_requested",
                {"tool": tool_name, "step": idx, "fingerprint": action_fp},
            )
            return {
                "pending_action": pending_action,
                "pending_action_fingerprint": action_fp,
                "current_step_idx": idx + 1,
                "plan_results": [
                    *results,
                    {
                        "step": idx,
                        "tool": tool_name,
                        "goal": goal,
                        "status": "awaiting_hitl",
                    },
                ],
                "trajectory_events": events,
            }

        parsed_res, tool_patch = await _execute_guarded_read_tool(
            agent_name="application_planner",
            tool_name=tool_name,
            args=args,
            tools_by_name=tools_by_name,
            state=state,
            tracker=tracker,
        )
        return {
            **tool_patch,
            "current_step_idx": idx + 1,
            "plan_results": [
                *results,
                {
                    "step": idx,
                    "tool": tool_name,
                    "goal": goal,
                    "status": parsed_res.get("status", "ok"),
                    "data": parsed_res.get("data"),
                    "error": parsed_res.get("error"),
                },
            ],
        }

    async def replanner_node(state: MASState) -> dict[str, Any]:
        tracker = tracker_ref.get("logger")
        steps = list(state.get("plan_steps") or [])
        idx = int(state.get("current_step_idx") or 0)
        results = list(state.get("plan_results") or [])
        replan_count = int(state.get("replan_count") or 0)

        last_ok = bool(results) and results[-1].get("status") == "ok"
        if idx < len(steps) and last_ok and idx < config.PLANNER_MAX_TOTAL_STEPS:
            return {}

        ok_budget, budget_reason = config.check_budget(state)
        if not ok_budget:
            return {
                "planner_answer": (
                    f"План частково виконано, ліміт бюджету: {budget_reason}."
                ),
                "current_step_idx": len(steps),
            }

        query = state.get("sanitized_query") or state.get("user_query") or ""
        prompt = (
            f"Запит: {query}\n"
            f"Кроків: {idx}/{len(steps)} (replan: {replan_count}/{config.PLANNER_MAX_REPLANS}).\n"
            f"Результати: {json.dumps(results, ensure_ascii=False, default=str)}\n"
            "Обери 'finish', 'replan' або 'continue'."
        )
        t0 = time.monotonic()
        resp, used_model = await config.acall_with_fallback(
            lambda llm, _m: llm.with_structured_output(
                ReplanDecision, include_raw=True
            ).ainvoke(
                [
                    SystemMessage(
                        content=(
                            "Ти — Replanner. Не вигадуй чисел. Якщо обираєш 'replan', "
                            "використовуй лише точні ключі інструментів:\n"
                            "- search_universities: country, degree_level, field, max_tuition_eur, max_results\n"
                            "- get_admission_requirements: university\n"
                            "- check_eligibility: university, gpa, ielts, annual_budget_eur\n"
                            "- estimate_total_cost: university, years, scholarship_eur_per_year, scholarship_tuition_pct, currency\n"
                            "- submit_application: university, program, applicant_name, applicant_email, gpa, ielts"
                        )
                    ),
                    HumanMessage(content=prompt),
                ]
            ),
            remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
        )
        budget_patch = config.record_usage(state, resp, t0, model_name=used_model)
        parsed = resp.get("parsed") if isinstance(resp, dict) else resp

        if (
            isinstance(parsed, ReplanDecision)
            and parsed.action == "replan"
            and replan_count < config.PLANNER_MAX_REPLANS
            and parsed.new_steps
            and idx < config.PLANNER_MAX_TOTAL_STEPS
        ):
            new_steps = [
                {
                    "tool_name": s.tool_name,
                    "goal": s.goal,
                    "args": _parse_json_object(s.args_json)[0],
                }
                for s in parsed.new_steps[: config.PLANNER_MAX_TOTAL_STEPS - idx]
            ]
            events = _record_event(
                state,
                tracker,
                "application_planner",
                "replan",
                {"replan_count": replan_count + 1, "reason": parsed.reason},
            )
            return {
                **budget_patch,
                "plan_steps": [*steps[:idx], *new_steps],
                "replan_count": replan_count + 1,
                "trajectory_events": events,
            }

        if (
            isinstance(parsed, ReplanDecision)
            and parsed.action == "continue"
            and idx < len(steps)
        ):
            return {**budget_patch}

        summary = (
            parsed.final_summary.strip()
            if isinstance(parsed, ReplanDecision)
            and parsed.final_summary.strip()
            else "План обробки заявки завершено."
        )
        events = _record_event(
            state,
            tracker,
            "application_planner",
            "plan_finished",
            {"steps_executed": len(results)},
        )
        return {
            **budget_patch,
            "current_step_idx": len(steps),
            "planner_answer": summary,
            "trajectory_events": events,
        }

    def _after_planner(state: MASState) -> str:
        return "executor" if state.get("plan_steps") else END

    def _after_executor(state: MASState) -> str:
        return END if state.get("pending_action") else "replanner"

    def _after_replanner(state: MASState) -> str:
        if state.get("planner_answer"):
            return END
        steps = list(state.get("plan_steps") or [])
        idx = int(state.get("current_step_idx") or 0)
        return (
            "executor"
            if idx < len(steps) and idx < config.PLANNER_MAX_TOTAL_STEPS
            else END
        )

    sub = StateGraph(MASState)
    sub.add_node("planner", planner_node)
    sub.add_node("executor", executor_node)
    sub.add_node("replanner", replanner_node)

    sub.add_conditional_edges(
        START, _entry_router, {"planner": "planner", "executor": "executor"}
    )
    sub.add_conditional_edges(
        "planner", _after_planner, {"executor": "executor", END: END}
    )
    sub.add_conditional_edges(
        "executor", _after_executor, {"replanner": "replanner", END: END}
    )
    sub.add_conditional_edges(
        "replanner", _after_replanner, {"executor": "executor", END: END}
    )
    return sub.compile()


def build_mas_graph(
    *,
    tools_by_name: dict[str, Any],
    knowledge_base: KnowledgeBase,
    risky_registry: hitl.RiskyToolRegistry,
    rate_limiter: gr.RateLimiter | None = None,
    checkpointer: Any | None = None,
    tracker_ref: dict[str, TrajectoryLogger | None] | None = None,
) -> Any:
    """Збирає і компілює головний граф мультиагентної системи."""
    active_tracker_ref = (
        tracker_ref if tracker_ref is not None else {"logger": None}
    )
    active_limiter = rate_limiter or gr.RateLimiter()

    advisor_tools = [
        tools_by_name[name]
        for name in sorted(gr.TOOL_PERMISSIONS["admissions_advisor"])
        if name in tools_by_name
    ]

    application_planner_subgraph = _build_application_planner_subgraph(
        tools_by_name=tools_by_name,
        tracker_ref=active_tracker_ref,
    )

    def _hitl_event_cb(action: str, decision: str, fp: str) -> None:
        tr = active_tracker_ref.get("logger")
        if tr is not None:
            tr.log_hitl(
                "export_hitl_node",
                action=action,
                decision=decision,
                action_fingerprint=fp,
            )

    export_hitl_node = hitl.make_hitl_gate_node(
        risky_registry, on_event=_hitl_event_cb
    )

    async def input_guardrail_node(state: MASState) -> dict[str, Any]:
        tracker = active_tracker_ref.get("logger")
        raw_query = state.get("user_query") or ""
        session_id = str(
            state.get("session_id") or state.get("thread_id") or "default"
        )

        res = gr.check_input_guardrails(
            raw_query, session_id=session_id, rate_limiter=active_limiter
        )
        events = _record_event(
            state,
            tracker,
            "input_guardrail",
            "guardrail",
            {
                "stage": "input",
                "allowed": res.allowed,
                "flags": res.flags,
                "reason": res.reason,
            },
        )
        if not res.allowed:
            return {
                "sanitized_query": res.sanitized_text,
                "guardrail_blocked": True,
                "guardrail_flags": res.flags,
                "guardrail_reason": res.reason,
                "final_answer": res.reason,
                "status": "blocked_input",
                "trajectory_events": events,
            }
        return {
            "sanitized_query": res.sanitized_text,
            "guardrail_blocked": False,
            "guardrail_flags": [],
            "guardrail_reason": "",
            "status": "running",
            "trajectory_events": events,
        }

    async def supervisor_node(state: MASState) -> dict[str, Any]:
        tracker = active_tracker_ref.get("logger")
        query = state.get("sanitized_query") or state.get("user_query") or ""
        visited = list(state.get("agents_visited") or [])

        ok_budget, budget_reason = config.check_budget(state)
        if not ok_budget:
            events = _record_event(
                state,
                tracker,
                "supervisor",
                "budget_stop",
                {"reason": budget_reason},
            )
            return {
                "next_agent": "finish",
                "route_reason": budget_reason,
                "route_mode": "deterministic",
                "final_answer": (
                    state.get("planner_answer")
                    or state.get("advisor_answer")
                    or state.get("rag_answer")
                    or f"Ліміт бюджету: {budget_reason}."
                ),
                "status": "budget_exceeded",
                "trajectory_events": events,
            }

        if "application_planner" in visited and state.get("planner_answer"):
            events = _record_event(
                state,
                tracker,
                "supervisor",
                "route",
                {
                    "target": "finish",
                    "reason": "application_planner завершив план",
                    "mode": "deterministic",
                },
            )
            return {
                "next_agent": "finish",
                "route_reason": "План заявок завершено",
                "route_mode": "deterministic",
                "final_answer": state["planner_answer"],
                "trajectory_events": events,
            }

        chosen: str | None = None
        reason = ""
        mode = "deterministic"
        budget_patch: dict[str, Any] = {}

        if not visited:
            if SUBMIT_INTENT_RE.search(query) or MULTI_STEP_PLAN_RE.search(query):
                chosen = "application_planner"
                reason = "Запит на подачу заявки або покроковий план вступу"
            elif KNOWLEDGE_ONLY_RE.search(query) and not CATALOG_OR_CALC_RE.search(
                query
            ):
                chosen = "rag_researcher"
                reason = "Довідковий запит про процедури, візи або документи"

        if chosen is None and len(visited) >= 2:
            chosen = "finish"
            reason = "Зібрано дані від спеціалізованих агентів"

        if chosen is None:
            mode = "llm"
            available = [
                a
                for a in (
                    "rag_researcher",
                    "admissions_advisor",
                    "application_planner",
                )
                if a not in visited
            ]
            context_brief = {
                "agents_visited": visited,
                "available_agents": available,
                "has_rag_answer": bool(state.get("rag_answer")),
                "has_advisor_answer": bool(state.get("advisor_answer")),
                "has_planner_answer": bool(state.get("planner_answer")),
            }
            sup_prompt = (
                "Ти — Supervisor MAS вступу. Обери наступного агента:\n"
                "- rag_researcher: візи, Sperrkonto, uni-assist/VPD, DAAD, НМТ/ЄВІ.\n"
                "- admissions_advisor: каталоги, GPA/IELTS, дедлайни, вартість.\n"
                "- application_planner: план вступу або подача заявки (HITL).\n"
                "- finish: достатньо даних для відповіді.\n"
                f"Стан: {json.dumps(context_brief, ensure_ascii=False)}"
            )
            t0 = time.monotonic()
            resp, used_model = await config.acall_with_fallback(
                lambda llm, _m: llm.with_structured_output(
                    RouteDecision, include_raw=True
                ).ainvoke(
                    [SystemMessage(content=sup_prompt), HumanMessage(content=query)]
                ),
                remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
            )
            budget_patch = config.record_usage(
                state, resp, t0, model_name=used_model
            )
            parsed = resp.get("parsed") if isinstance(resp, dict) else resp
            if isinstance(parsed, RouteDecision):
                chosen = parsed.next_agent
                reason = parsed.reason
            else:
                chosen = (
                    "admissions_advisor"
                    if "admissions_advisor" not in visited
                    else "finish"
                )
                reason = "Fallback маршрутизація"

            if chosen != "finish" and chosen in visited:
                chosen = "finish"
                reason = f"Агент {chosen} уже відпрацював"

        assert chosen is not None
        events = _record_event(
            state,
            tracker,
            "supervisor",
            "route",
            {"target": chosen, "reason": reason, "mode": mode},
        )

        final_answer = state.get("final_answer") or ""
        if chosen == "finish":
            parts = [
                (name, text.strip())
                for name, text in (
                    ("База знань (RAG)", state.get("rag_answer") or ""),
                    ("Консультант", state.get("advisor_answer") or ""),
                    ("Планувальник", state.get("planner_answer") or ""),
                )
                if text.strip()
            ]
            if len(parts) == 1:
                final_answer = parts[0][1]
            elif len(parts) > 1:
                merged_state = _merge_state_patch(state, budget_patch)
                synth_input = "\n\n".join(f"[{n}]\n{t}" for n, t in parts)
                t1 = time.monotonic()
                synth_resp, synth_model = await config.acall_with_fallback(
                    lambda llm, _m: llm.ainvoke(
                        [
                            SystemMessage(
                                content=(
                                    "Об'єднай відповіді агентів українською мовою "
                                    "без вигадування нових фактів."
                                )
                            ),
                            HumanMessage(
                                content=f"Запит: {query}\n\n{synth_input}"
                            ),
                        ]
                    ),
                    remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
                )
                budget_patch = config.record_usage(
                    merged_state, synth_resp, t1, model_name=synth_model
                )
                final_answer = config.message_text(synth_resp)
            elif not final_answer:
                final_answer = "Уточни країну, університет або питання вступу."

        return {
            **budget_patch,
            "next_agent": chosen,
            "route_reason": reason,
            "route_mode": mode,
            "final_answer": final_answer,
            "trajectory_events": events,
        }

    async def rag_researcher_node(state: MASState) -> dict[str, Any]:
        tracker = active_tracker_ref.get("logger")
        query = state.get("sanitized_query") or state.get("user_query") or ""
        visited = list(
            dict.fromkeys([*(state.get("agents_visited") or []), "rag_researcher"])
        )

        perm = gr.check_tool_permission(
            "rag_researcher", "search_knowledge", {"query": query}
        )
        if not perm.allowed:
            return {
                "agents_visited": visited,
                "rag_answer": f"Пошук заблоковано: {perm.reason}",
            }

        with obs.trace_span(
            "rag:search_knowledge", run_type="retriever", inputs={"query": query}
        ):
            search_res = knowledge_base.search(query, top_k=3)

        events = _record_event(
            state,
            tracker,
            "rag_researcher",
            "tool_call",
            {"tool": "search_knowledge", "args": {"query": query}, "attempt": 1},
        )
        outputs = config.append_tool_output(
            state, "search_knowledge", {"query": query}, search_res, cache_hit=False
        )
        docs = list((search_res.get("data") or {}).get("documents") or [])
        cur_state = dict(state)
        budget_patch: dict[str, Any] = {}

        if not docs:
            t_rw = time.monotonic()
            rw_resp, rw_model = await config.acall_with_fallback(
                lambda llm, _m: llm.with_structured_output(
                    RAGQueryRewrite, include_raw=True
                ).ainvoke(
                    [
                        SystemMessage(
                            content=(
                                "Переформулюй запит для пошуку в базі знань, додаючи релевантні EN/UKR синоніми "
                                "лише в межах оригінальної теми запиту (наприклад, якщо запит стосується вступу — "
                                "Sperrkonto, uni-assist, VPD, DAAD, Studielink, НМТ). "
                                "Якщо запит НЕ стосується вступу до університетів або студентських віз, "
                                "НЕ додавай вступних термінів — збережи оригінальну тему без змін."
                            ),
                        ),
                        HumanMessage(content=query),
                    ]
                ),
                remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
            )
            budget_patch = config.record_usage(
                cur_state, rw_resp, t_rw, model_name=rw_model
            )
            cur_state = _merge_state_patch(cur_state, budget_patch)
            rw_parsed = (
                rw_resp.get("parsed") if isinstance(rw_resp, dict) else rw_resp
            )
            rewritten = (
                rw_parsed.rewritten_query.strip()
                if isinstance(rw_parsed, RAGQueryRewrite)
                and rw_parsed.rewritten_query.strip()
                else query
            )
            with obs.trace_span(
                "rag:search_knowledge_retry",
                run_type="retriever",
                inputs={"query": rewritten},
            ):
                retry_res = knowledge_base.search(rewritten, top_k=3)
            docs = list((retry_res.get("data") or {}).get("documents") or [])
            events = _record_event(
                {"trajectory_events": events},
                tracker,
                "rag_researcher",
                "tool_call",
                {
                    "tool": "search_knowledge",
                    "args": {"query": rewritten},
                    "attempt": 2,
                },
            )
            outputs = config.append_tool_output(
                {"run_tool_outputs": outputs},
                "search_knowledge",
                {"query": rewritten},
                retry_res,
                cache_hit=False,
            )

        if not docs:
            return {
                **budget_patch,
                "agents_visited": visited,
                "rag_docs": [],
                "rag_answer": (
                    "У базі знань не знайдено документів із "
                    f"distance <= {knowledge_base.max_distance}."
                ),
                "run_tool_outputs": outputs,
                "trajectory_events": events,
            }

        context_block = "\n\n".join(
            f"[{d['id']}] {d['title']} (distance={d['distance']})\n{d['content']}"
            for d in docs
        )
        t_gen = time.monotonic()
        gen_resp, gen_model = await config.acall_with_fallback(
            lambda llm, _m: llm.ainvoke(
                [
                    SystemMessage(
                        content=(
                            "Відповідай українською виключно на основі фрагментів "
                            "бази знань і цитуй ID джерел у квадратних дужках."
                        )
                    ),
                    HumanMessage(
                        content=f"Запит: {query}\n\nДокументи:\n{context_block}"
                    ),
                ]
            ),
            remaining_time_s=config.LLM_CALL_TIMEOUT_SEC,
        )
        budget_patch = config.record_usage(
            cur_state, gen_resp, t_gen, model_name=gen_model
        )
        events = _record_event(
            {"trajectory_events": events},
            tracker,
            "rag_researcher",
            "agent_answer",
            {"docs_used": [d["id"] for d in docs]},
        )
        return {
            **budget_patch,
            "agents_visited": visited,
            "rag_docs": docs,
            "rag_answer": config.message_text(gen_resp),
            "run_tool_outputs": outputs,
            "trajectory_events": events,
        }

    async def admissions_advisor_node(state: MASState) -> dict[str, Any]:
        tracker = active_tracker_ref.get("logger")
        query = state.get("sanitized_query") or state.get("user_query") or ""
        visited = list(
            dict.fromkeys(
                [*(state.get("agents_visited") or []), "admissions_advisor"]
            )
        )

        system_prompt = (
            "Ти — Admissions Advisor. Використовуй MCP-інструменти для перевірки "
            "даних, не вигадуй дедлайни/GPA/IELTS і зазначай орієнтовність сум."
        )
        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ]

        cur_state: dict[str, Any] = dict(state)
        started_agent = time.monotonic()
        final_text = ""

        for step_num in range(1, config.AGENT_MAX_STEPS + 1):
            remaining = config.AGENT_TIMEOUT_SEC - (
                time.monotonic() - started_agent
            )
            if remaining <= 0.5:
                final_text = "Перевищено часовий ліміт консультанта."
                break

            ok_budget, budget_reason = config.check_budget(cur_state)
            if not ok_budget:
                final_text = f"Ліміт бюджету: {budget_reason}."
                break

            t_call = time.monotonic()
            resp, used_model = await config.acall_with_fallback(
                lambda llm, _m: llm.bind_tools(advisor_tools).ainvoke(messages),
                remaining_time_s=min(remaining, config.LLM_CALL_TIMEOUT_SEC),
            )
            budget_patch = config.record_usage(
                cur_state, resp, t_call, model_name=used_model
            )
            cur_state = _merge_state_patch(cur_state, budget_patch)

            if isinstance(resp, AIMessage):
                messages.append(resp)
            else:
                messages.append(AIMessage(content=config.message_text(resp)))

            tool_calls = getattr(resp, "tool_calls", None) or []
            if not tool_calls:
                final_text = config.message_text(resp)
                break

            for tc in tool_calls:
                tc_name = str(tc.get("name") or "")
                tc_args = dict(tc.get("args") or {})
                tc_id = str(
                    tc.get("id") or f"tc_{step_num}_{uuid.uuid4().hex[:6]}"
                )
                parsed_res, tool_patch = await _execute_guarded_read_tool(
                    agent_name="admissions_advisor",
                    tool_name=tc_name,
                    args=tc_args,
                    tools_by_name=tools_by_name,
                    state=cur_state,
                    tracker=tracker,
                )
                cur_state = _merge_state_patch(cur_state, tool_patch)
                messages.append(
                    ToolMessage(
                        content=json.dumps(parsed_res, ensure_ascii=False),
                        tool_call_id=tc_id,
                    )
                )

        if not final_text:
            remaining = config.AGENT_TIMEOUT_SEC - (
                time.monotonic() - started_agent
            )
            ok_budget, _ = config.check_budget(cur_state)
            if remaining > 0.5 and ok_budget:
                synth_messages = [
                    *messages,
                    HumanMessage(
                        content=(
                            "Підсумуй уже зібрані результати інструментів і дай "
                            "фінальну відповідь користувачу без нових викликів інструментів."
                        )
                    ),
                ]
                t_call = time.monotonic()
                resp, used_model = await config.acall_with_fallback(
                    lambda llm, _m: llm.ainvoke(synth_messages),
                    remaining_time_s=min(remaining, config.LLM_CALL_TIMEOUT_SEC),
                )
                budget_patch = config.record_usage(
                    cur_state, resp, t_call, model_name=used_model
                )
                cur_state = _merge_state_patch(cur_state, budget_patch)
                final_text = config.message_text(resp)

        if not final_text:
            final_text = "Вичерпано ліміт кроків консультанта."

        events = _record_event(
            cur_state,
            tracker,
            "admissions_advisor",
            "agent_answer",
            {"chars": len(final_text)},
        )
        return {
            "agents_visited": visited,
            "advisor_answer": final_text,
            "shared_context": cur_state.get("shared_context") or {},
            "tool_history": cur_state.get("tool_history") or [],
            "run_tool_outputs": cur_state.get("run_tool_outputs") or [],
            "guardrail_flags": cur_state.get("guardrail_flags") or [],
            "prompt_tokens": cur_state.get("prompt_tokens", 0),
            "completion_tokens": cur_state.get("completion_tokens", 0),
            "llm_calls": cur_state.get("llm_calls", 0),
            "usage_missing_count": cur_state.get("usage_missing_count", 0),
            "elapsed_active_s": cur_state.get("elapsed_active_s", 0.0),
            "cost_usd": cur_state.get("cost_usd", 0.0),
            "trajectory_events": events,
        }

    async def application_planner_node(state: MASState) -> dict[str, Any]:
        sub_out = await application_planner_subgraph.ainvoke(state)
        visited = list(
            dict.fromkeys(
                [*(state.get("agents_visited") or []), "application_planner"]
            )
        )
        return {**sub_out, "agents_visited": visited}

    async def output_guardrail_node(state: MASState) -> dict[str, Any]:
        tracker = active_tracker_ref.get("logger")
        raw_answer = state.get("final_answer") or ""
        out_res = gr.check_output_guardrails(
            raw_answer,
            tool_outputs=list(state.get("run_tool_outputs") or []),
            strict_numbers=False,
        )
        merged_flags = list(
            dict.fromkeys(
                [*(state.get("guardrail_flags") or []), *out_res.flags]
            )
        )
        events = _record_event(
            state,
            tracker,
            "output_guardrail",
            "guardrail",
            {
                "stage": "output",
                "allowed": out_res.allowed,
                "flags": out_res.flags,
                "redactions": out_res.redactions,
            },
        )
        final_status = state.get("status") or "completed"
        if final_status == "running":
            final_status = "completed"
        return {
            "final_answer": out_res.sanitized_text,
            "guardrail_flags": merged_flags,
            "status": final_status,
            "trajectory_events": events,
        }

    def _after_input_guardrail(state: MASState) -> str:
        return END if state.get("guardrail_blocked") else "supervisor"

    def _after_supervisor(state: MASState) -> str:
        nxt = state.get("next_agent") or "finish"
        if nxt in ("rag_researcher", "admissions_advisor", "application_planner"):
            return nxt
        return "output_guardrail"

    def _after_planner_agent(state: MASState) -> str:
        return "export_hitl_node" if state.get("pending_action") else "supervisor"

    graph = StateGraph(MASState)
    graph.add_node("input_guardrail", input_guardrail_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("rag_researcher", rag_researcher_node)
    graph.add_node("admissions_advisor", admissions_advisor_node)
    graph.add_node("application_planner", application_planner_node)
    graph.add_node("export_hitl_node", export_hitl_node)
    graph.add_node("output_guardrail", output_guardrail_node)

    graph.add_edge(START, "input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail",
        _after_input_guardrail,
        {"supervisor": "supervisor", END: END},
    )
    graph.add_conditional_edges(
        "supervisor",
        _after_supervisor,
        {
            "rag_researcher": "rag_researcher",
            "admissions_advisor": "admissions_advisor",
            "application_planner": "application_planner",
            "output_guardrail": "output_guardrail",
        },
    )
    graph.add_edge("rag_researcher", "supervisor")
    graph.add_edge("admissions_advisor", "supervisor")
    graph.add_conditional_edges(
        "application_planner",
        _after_planner_agent,
        {"export_hitl_node": "export_hitl_node", "supervisor": "supervisor"},
    )
    graph.add_edge("export_hitl_node", "output_guardrail")
    graph.add_edge("output_guardrail", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())


class AdmissionsMAS:
    """Керує життєвим циклом MAS: AsyncSqliteSaver, MCP, KnowledgeBase та HITL."""

    def __init__(
        self,
        *,
        use_mcp: bool = True,
        use_sqlite_checkpointer: bool = True,
        state_db_path: Path | None = None,
        applications_db_path: Path | None = None,
        chroma_dir: Path | None = None,
        embedding_function: Any | None = None,
        rate_limiter: gr.RateLimiter | None = None,
    ) -> None:
        self.use_mcp = use_mcp
        self.use_sqlite_checkpointer = use_sqlite_checkpointer
        self.state_db_path = state_db_path or config.get_state_db_path()
        self.applications_db_path = (
            applications_db_path or config.get_applications_db_path()
        )
        self.chroma_dir = chroma_dir or config.get_chroma_dir()
        self._embedding_function = embedding_function
        self.rate_limiter = rate_limiter or gr.RateLimiter()

        self._exit_stack: AsyncExitStack | None = None
        self._run_lock = asyncio.Lock()
        self._tracker_ref: dict[str, TrajectoryLogger | None] = {"logger": None}
        self.knowledge_base: KnowledgeBase | None = None
        self.tools_by_name: dict[str, Any] = {}
        self.risky_registry: hitl.RiskyToolRegistry = hitl.RiskyToolRegistry()
        self.app: Any = None

    async def __aenter__(self) -> AdmissionsMAS:
        obs.setup_observability()
        self._exit_stack = AsyncExitStack()

        if self.use_sqlite_checkpointer:
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            self.state_db_path.parent.mkdir(parents=True, exist_ok=True)
            checkpointer = await self._exit_stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(str(self.state_db_path))
            )
        else:
            checkpointer = MemorySaver()

        if self.use_mcp:
            self.tools_by_name = await load_mcp_tools(
                applications_db_path=self.applications_db_path
            )
        else:
            self.tools_by_name = _build_local_tools(
                applications_db_path=self.applications_db_path
            )

        self.risky_registry = hitl.RiskyToolRegistry()
        submit_tool = self.tools_by_name.get("submit_application")
        if submit_tool is not None:
            self.risky_registry.register_langchain_tool(submit_tool)

        self.knowledge_base = KnowledgeBase(
            persist_dir=self.chroma_dir,
            embedding_function=self._embedding_function,
        )
        self.app = build_mas_graph(
            tools_by_name=self.tools_by_name,
            knowledge_base=self.knowledge_base,
            risky_registry=self.risky_registry,
            rate_limiter=self.rate_limiter,
            checkpointer=checkpointer,
            tracker_ref=self._tracker_ref,
        )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None

    def get_mermaid_diagram(self) -> str:
        """Повертає Mermaid-схему скомпільованого графа."""
        if self.app is None:
            raise RuntimeError("Спочатку відкрий AdmissionsMAS через 'async with'.")
        return self.app.get_graph().draw_mermaid()

    async def ainvoke(
        self,
        user_query: str,
        *,
        thread_id: str | None = None,
        session_id: str | None = None,
        run_name: str = "hw3_mas_run",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Запускає новий запит з обліком бюджету, траєкторії та HITL."""
        if self.app is None:
            raise RuntimeError("Спочатку відкрий AdmissionsMAS через 'async with'.")

        tid = thread_id or f"thread-{uuid.uuid4().hex[:8]}"
        sid = session_id or tid
        run_config, run_id = obs.build_run_config(
            thread_id=tid, run_name=run_name, tags=tags
        )
        tracker = TrajectoryLogger(
            thread_id=tid, user_query=user_query, run_id=run_id
        )

        initial_state: MASState = {
            "user_query": user_query,
            "thread_id": tid,
            "session_id": sid,
            "run_id": run_id,
            "agents_visited": [],
            "rag_docs": [],
            "rag_answer": "",
            "advisor_answer": "",
            "plan_steps": [],
            "current_step_idx": 0,
            "plan_results": [],
            "replan_count": 0,
            "planner_answer": "",
            "shared_context": {},
            "tool_history": [],
            "run_tool_outputs": [],
            "pending_action": None,
            "pending_action_fingerprint": "",
            "hitl_status": "",
            "hitl_result": {},
            "guardrail_blocked": False,
            "guardrail_flags": [],
            "guardrail_reason": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "llm_calls": 0,
            "usage_missing_count": 0,
            "elapsed_active_s": 0.0,
            "cost_usd": 0.0,
            "final_answer": "",
            "status": "running",
            "error": None,
            "trajectory_events": [],
        }

        async with self._run_lock:
            self._tracker_ref["logger"] = tracker
            try:
                result = await self.app.ainvoke(initial_state, config=run_config)
            finally:
                self._tracker_ref["logger"] = None

        interrupts = result.get("__interrupt__")
        interrupted = bool(interrupts)
        interrupt_payload = (
            getattr(interrupts[0], "value", interrupts[0])
            if interrupted
            else None
        )

        final_status = (
            "awaiting_hitl"
            if interrupted
            else str(result.get("status") or "completed")
        )
        tracker.finish(
            status=final_status,
            final_answer=result.get("final_answer"),
            budget=config.budget_summary(result),
        )
        report = obs.build_run_report(
            result,
            trajectory=tracker,
            run_id=run_id,
            thread_id=tid,
            status=final_status,
        )
        return {
            "run_id": run_id,
            "thread_id": tid,
            "status": final_status,
            "interrupted": interrupted,
            "interrupt_payload": interrupt_payload,
            "final_answer": result.get("final_answer", ""),
            "state": result,
            "report": report,
            "trajectory": tracker,
        }

    async def aresume(
        self,
        *,
        thread_id: str,
        decision: Command | dict[str, Any] | str,
        run_name: str = "hw3_mas_hitl_resume",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Відновлює призупинений на HITL-паузі потік за thread_id."""
        if self.app is None:
            raise RuntimeError("Спочатку відкрий AdmissionsMAS через 'async with'.")

        cmd = (
            decision if isinstance(decision, Command) else Command(resume=decision)
        )
        run_config, run_id = obs.build_run_config(
            thread_id=thread_id,
            run_name=run_name,
            tags=[*(tags or []), "hitl-resume"],
        )
        tracker = TrajectoryLogger(
            thread_id=thread_id, user_query="[HITL resume]", run_id=run_id
        )

        async with self._run_lock:
            self._tracker_ref["logger"] = tracker
            try:
                result = await self.app.ainvoke(cmd, config=run_config)
            finally:
                self._tracker_ref["logger"] = None

        final_status = str(result.get("status") or "completed")
        tracker.finish(
            status=final_status,
            final_answer=result.get("final_answer"),
            budget=config.budget_summary(result),
        )
        report = obs.build_run_report(
            result,
            trajectory=tracker,
            run_id=run_id,
            thread_id=thread_id,
            status=final_status,
        )
        return {
            "run_id": run_id,
            "thread_id": thread_id,
            "status": final_status,
            "interrupted": bool(result.get("__interrupt__")),
            "final_answer": result.get("final_answer", ""),
            "state": result,
            "report": report,
            "trajectory": tracker,
        }

