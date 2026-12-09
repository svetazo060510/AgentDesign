"""Agentic RAG на ChromaDB: 10 документів з аналітики даних та інструмент search_analytics_kb."""

import json
import logging
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from schemas import SearchKnowledgeInput

logger = logging.getLogger(__name__)

DEFAULT_CHROMA_DIR = Path("chroma_db")
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
MAX_DISTANCE: float = 0.55

# Кеші на рівні модуля, щоб важка модель ембеддингів не завантажувалась повторно
_DEFAULT_EMBEDDING_FN: Optional[Any] = None
_COLLECTION_CACHE: dict[tuple[str, str, str], Any] = {}

KNOWLEDGE_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "doc_01_descriptive_stats",
        "title": "Описова статистика часових рядів",
        "topic": "statistics",
        "content": (
            "Описова статистика дає базовий портрет вибірки: кількість спостережень (count), "
            "суму (sum), середнє арифметичне (mean), медіану (median), стандартне відхилення (std), "
            "мінімум, максимум та квартилі Q1 (25%) і Q3 (75%). Перед побудовою прогнозу аналітик "
            "завжди перевіряє розкид значень і співвідношення між середнім та медіаною."
        ),
    },
    {
        "id": "doc_02_mean_vs_median",
        "title": "Медіана проти середнього арифметичного",
        "topic": "statistics",
        "content": (
            "Середнє арифметичне чутливе до екстремальних викидів: один аномальний пік продажів "
            "або різкий провал суттєво зміщує середнє. Медіана (50-й перцентиль) є робастною "
            "метрикою — вона показує типовий рівень виручки навіть тоді, коли в даних присутні аномалії."
        ),
    },
    {
        "id": "doc_03_zscore_method",
        "title": "Детекція аномалій методом Z-score",
        "topic": "anomalies",
        "content": (
            "Метод Z-score вимірює, на скільки стандартних відхилень значення віддалене від середнього: "
            "z = (x - mean) / std. Типовий поріг для малих вибірок (12 місяців) — |z| > 2.0. "
            "Якщо стандартне відхилення дорівнює 0 (усі значення однакові), Z-score застосувати неможливо — "
            "потрібен fallback на метод IQR."
        ),
    },
    {
        "id": "doc_04_iqr_method",
        "title": "Детекція аномалій методом IQR (міжквартильний розмах)",
        "topic": "anomalies",
        "content": (
            "Міжквартильний розмах IQR = Q3 - Q1 описує центральні 50% даних. Значення вважається "
            "аномалією, якщо воно нижче Q1 - 1.5 * IQR або вище Q3 + 1.5 * IQR. На відміну від Z-score, "
            "метод IQR не потребує нормального розподілу і стійкіший до сильних викидів."
        ),
    },
    {
        "id": "doc_05_linear_regression",
        "title": "Лінійна регресія (OLS) та коефіцієнт детермінації R²",
        "topic": "forecasting",
        "content": (
            "Лінійний прогноз методом найменших квадратів (OLS) будує пряму y = intercept + slope * t, "
            "де slope показує середній приріст виручки за один період. Коефіцієнт R² (від 0 до 1) "
            "показує, яку частку дисперсії пояснює лінійний тренд: значення R² > 0.8 свідчить про "
            "стабільний тренд, а низький R² часто вказує на наявність аномалій або сезонності."
        ),
    },
    {
        "id": "doc_06_visualizations",
        "title": "Вибір типів візуалізацій для бізнес-звітів",
        "topic": "visualization",
        "content": (
            "Для динаміки виручки за місяцями найкраще підходить лінійний графік (line chart). "
            "Для порівняння категорій чи регіонів використовують стовпчикову діаграму (bar chart). "
            "Для наочного показу викидів і квартилів застосовують діаграму розмаху (boxplot), "
            "а для перевірки зв'язку між двома числовими метриками — діаграму розсіювання (scatter plot)."
        ),
    },
    {
        "id": "doc_07_sql_aggregations",
        "title": "SQL-агрегації та безпечні параметризовані запити",
        "topic": "sql",
        "content": (
            "Агрегації SUM, AVG, COUNT, MIN, MAX у поєднанні з GROUP BY дозволяють згортати транзакційні "
            "дані у щомісячні звіти на стороні БД. Для безпеки аналітичних запитів використовують "
            "read-only підключення, whitelist таблиць і колонок та параметризовані умови WHERE з плейсхолдерами '?'."
        ),
    },
    {
        "id": "doc_08_mom_qoq_growth",
        "title": "Показники зростання MoM, QoQ та ефект низької бази",
        "topic": "metrics",
        "content": (
            "MoM (Month-over-Month) показує відсоткову зміну виручки відносно попереднього місяця: "
            "(поточний - попередній) / попередній * 100%. Важлива пастка інтерпретації — ефект низької бази: "
            "після аномального провалу в одному місяці повернення до норми наступного місяця дає величезний "
            "формальний приріст MoM, який є відскоком, а не органічним рекордом."
        ),
    },
    {
        "id": "doc_09_sales_anomalies",
        "title": "Типові причини аномалій у даних продажів",
        "topic": "anomalies",
        "content": (
            "Різкий спад виручки в окремому місяці зазвичай спричинений збоєм постачань, технічним простоєм "
            "сайту або неповним імпортом даних. Різкий сплеск найчастіше пов'язаний із сезонними розпродажами "
            "(наприклад, Black Friday у листопаді), великим корпоративним замовленням або дублюванням записів."
        ),
    },
    {
        "id": "doc_10_data_cleaning_forecast",
        "title": "Очищення даних перед побудовою прогнозу",
        "topic": "forecasting",
        "content": (
            "Неочищені викиди наприкінці року (наприклад, аномальний сплеск у листопаді) штучно завищують "
            "нахил лінійної регресії (slope) та роблять прогноз на наступний квартал надто оптимістичним. "
            "Тому найкраща практика — виключити з підгонки або згладити підтверджені аномалії й порівняти "
            "прогноз на сирих та очищених даних. Важливо не видаляти аномальні місяці з ряду: тоді "
            "вісь часу стискається, а нахил і прогноз спотворюються. Правильно залишити повний ряд і "
            "позначити аномальні точки (параметр ignore_indices у linear_forecast) або замінити їх інтерполяцією сусідів."
        ),
    },
]


def get_default_embedding_function() -> Any:
    """Повертає кешовану багатомовну модель ембеддингів для української мови."""
    global _DEFAULT_EMBEDDING_FN
    if _DEFAULT_EMBEDDING_FN is None:
        logger.info("Завантаження моделі ембеддингів %s...", EMBEDDING_MODEL_NAME)
        _DEFAULT_EMBEDDING_FN = SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL_NAME
        )
    return _DEFAULT_EMBEDDING_FN


def get_knowledge_collection(
    persist_dir: Path | str = DEFAULT_CHROMA_DIR,
    collection_name: str = "analytics_kb",
    embedding_fn: Optional[Any] = None,
) -> Any:
    """Ініціалізує або повертає кешовану колекцію ChromaDB із 10 документами (ідемпотентний upsert)."""
    resolved_dir = str(Path(persist_dir).resolve())
    ef = embedding_fn if embedding_fn is not None else get_default_embedding_function()
    cache_key = (resolved_dir, collection_name, str(id(ef)))

    if cache_key in _COLLECTION_CACHE:
        return _COLLECTION_CACHE[cache_key]

    client = chromadb.PersistentClient(
        path=resolved_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(
        ids=[doc["id"] for doc in KNOWLEDGE_DOCUMENTS],
        documents=[f"{doc['title']}. {doc['content']}" for doc in KNOWLEDGE_DOCUMENTS],
        metadatas=[{"title": doc["title"], "topic": doc["topic"]} for doc in KNOWLEDGE_DOCUMENTS],
    )
    _COLLECTION_CACHE[cache_key] = collection
    logger.info("Колекція ChromaDB '%s' готова (%d документів)", collection_name, collection.count())
    return collection


def execute_search_knowledge(
    query: str,
    top_k: int = 3,
    persist_dir: Path | str = DEFAULT_CHROMA_DIR,
    embedding_fn: Optional[Any] = None,
    max_distance: float = MAX_DISTANCE,
) -> str:
    """Шукає релевантні документи у базі знань і повертає стандартний JSON-контракт."""
    try:
        inp = SearchKnowledgeInput(query=query, top_k=top_k)
    except ValidationError as exc:
        msg = "; ".join(err.get("msg", str(err)) for err in exc.errors())
        return json.dumps(
            {"status": "error", "error": msg, "hint": "Вкажи query (мін. 2 символи) та top_k від 1 до 5."},
            ensure_ascii=False,
        )

    collection = get_knowledge_collection(persist_dir=persist_dir, embedding_fn=embedding_fn)
    res = collection.query(query_texts=[inp.query], n_results=inp.top_k)

    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    matches: list[dict[str, Any]] = []
    for doc_id, text, meta, dist in zip(ids, docs, metas, dists):
        if dist <= max_distance:
            matches.append(
                {
                    "id": doc_id,
                    "title": (meta or {}).get("title", ""),
                    "topic": (meta or {}).get("topic", ""),
                    "distance": round(float(dist), 4),
                    "content": text,
                }
            )

    payload: dict[str, Any] = {
        "query": inp.query,
        "found": len(matches),
        "max_distance": max_distance,
        "matches": matches,
    }
    if not matches:
        payload["note"] = "У базі знань не знайдено релевантних документів за порогом cosine."

    return json.dumps({"status": "ok", "data": payload}, ensure_ascii=False)


def create_rag_tool(
    persist_dir: Path | str = DEFAULT_CHROMA_DIR,
    embedding_fn: Optional[Any] = None,
    max_distance: float = MAX_DISTANCE,
) -> StructuredTool:
    """Створює LangChain StructuredTool для Agentic RAG."""
    return StructuredTool.from_function(
        func=lambda query, top_k=3: execute_search_knowledge(
            query=query,
            top_k=top_k,
            persist_dir=persist_dir,
            embedding_fn=embedding_fn,
            max_distance=max_distance,
        ),
        name="search_analytics_kb",
        description=(
            "Шукає методики та довідкові знання з аналізу даних у базі знань (статистика, "
            "Z-score vs IQR, лінійна регресія R², типи візуалізацій, MoM/QoQ, очищення даних перед прогнозом). "
            "Використовуй для теоретичних та методичних питань, а НЕ для вибірки чисел із таблиці sales_2025."
        ),
        args_schema=SearchKnowledgeInput,
    )