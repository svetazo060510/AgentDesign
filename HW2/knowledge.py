"""Векторна база знань із 10 документів про вступ за кордон та RAG-інструмент search_knowledge."""

import json
from typing import Any, Optional

import chromadb
from chromadb.config import Settings
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

CHROMA_DIR = "./chroma_db"
EMBEDDING_BACKEND = "multilingual"  # Перейшли з default на multilingual після тесту recall українською
MAX_DISTANCE = 0.52                 # Відкалібровано: релевантні <= 0.44, нерелевантні >= 0.55

# Кеш колекцій, щоб не завантажувати модель ембедингів (471 МБ) повторно на кожен запит
_COLLECTION_CACHE: dict[tuple[str, str], Any] = {}

# Документи доменної області з англійськими термінами-якорями
KNOWLEDGE_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "doc_01_de_visa",
        "title": "Німецька студентська віза та блокований рахунок Sperrkonto",
        "content": (
            "Для навчання в Німеччині громадянам країн поза ЄС потрібна національна студентська віза (National Visa D). "
            "Ключова фінансова умова — відкриття блокованого рахунку Sperrkonto (blocked account) через сервіси на кшталт "
            "Expatrio або Coracle із сумою 11 904 EUR на рік (992 EUR на місяць). "
            "Після приїзду до Німеччини щомісячна частина коштів автоматично розблоковується на поточний рахунок студента. "
            "Подавати документи на візу варто за 2-3 місяці до початку семестру, маючи лист про зарахування (Zulassungsbescheid)."
        ),
    },
    {
        "id": "doc_02_uk_visa",
        "title": "Британська студентська віза Student Route, CAS та IHS",
        "content": (
            "Для навчання у Великій Британії оформлюється віза Student Route. "
            "Після безумовного зарахування університет видає електронний номер CAS (Confirmation of Acceptance for Studies), "
            "без якого неможливо подати візову анкету. "
            "Окрім візового збору, студент сплачує обов'язковий медичний збір IHS (Immigration Health Surcharge) за кожен рік навчання, "
            "який дає доступ до британської системи охорони здоров'я NHS."
        ),
    },
    {
        "id": "doc_03_platforms",
        "title": "Платформи подачі документів: uni-assist, Studielink, UCAS",
        "content": (
            "У багатьох європейських країнах заявки подаються через централізовані портали. "
            "У Німеччині більшість університетів перевіряють іноземні дипломи через платформу uni-assist (перша заявка коштує близько 75 EUR, кожна наступна — 30 EUR). "
            "У Нідерландах усі абітурієнти обов'язково реєструються через державний портал Studielink (можна обрати до 4 програм одночасно). "
            "У Великій Британії подача на бакалаврат відбувається через UCAS (до 5 вишів), тоді як на магістратуру — напряму на сайті університету."
        ),
    },
    {
        "id": "doc_04_gpa_conversion",
        "title": "Переведення українських оцінок у шкалу GPA 0.0-4.0",
        "content": (
            "Більшість іноземних університетів оцінюють успішність за шкалою GPA 0.0-4.0 або німецькою шкалою 1.0-5.0 (де 1.0 — найкращий бал). "
            "Орієнтовно український середній бал 90-100 (10-12 за 12-бальною шкалою) відповідає GPA 3.7-4.0, "
            "бал 80-89 відповідає GPA 3.2-3.6, а 70-79 — приблизно GPA 2.7-3.1. "
            "Для німецьких вишів часто застосовують баварську формулу (Modified Bavarian Formula), яка враховує максимальний і мінімальний прохідний бал твоєї системи."
        ),
    },
    {
        "id": "doc_05_sop",
        "title": "Мотиваційний лист (Statement of Purpose / Motivation Letter)",
        "content": (
            "Мотиваційний лист (Statement of Purpose або Motivation Letter) зазвичай має обсяг 1-2 сторінки (500-800 слів). "
            "Сильний лист відповідає на три питання: який твій академічний та проєктний бекграунд, чому саме ця програма й конкретні курси/лабораторії університету, "
            "і які твої кар'єрні плани після випуску. "
            "Типові помилки — загальні фрази без фактів, переказ резюме слово в слово та відсутність адаптації під конкретний виш."
        ),
    },
    {
        "id": "doc_06_lor_cv",
        "title": "Рекомендаційні листи (LoR) та академічне резюме Europass CV",
        "content": (
            "Для магістратури зазвичай вимагають 2 рекомендаційні листи (Letters of Recommendation, LoR) від викладачів або наукового керівника, "
            "іноді один лист може бути від роботодавця. "
            "Просити рекомендації варто щонайменше за 4-6 тижнів до дедлайну, надавши рекомендатору своє CV та список досягнень. "
            "Академічне резюме часто оформлюють у форматі Europass CV (1-2 сторінки): освіта, GPA, дослідження, публікації, проєкти, мови та волонтерство."
        ),
    },
    {
        "id": "doc_07_apostille",
        "title": "Апостиль, нострифікація та присяжний переклад (CZ, SK, PL)",
        "content": (
            "Для легалізації українського диплома та додатка з оцінками за кордоном зазвичай ставлять штамп апостиль (apostille) у Міністерстві освіти України. "
            "У Чехії (CZ) та Словаччині (SK) для зарахування часто потрібна нострифікація (nostrification) — офіційне визнання еквівалентності освіти, "
            "яке займає від 30 до 60 днів. "
            "Переклад документів у Польщі, Чехії та Словаччині має виконувати судовий або присяжний перекладач (sworn translator)."
        ),
    },
    {
        "id": "doc_08_scholarships",
        "title": "Стипендіальні програми: DAAD, Erasmus Mundus, Chevening, Visegrad",
        "content": (
            "Іноземні студенти можуть покрити навчання та проживання за рахунок грантів. "
            "DAAD надає стипендії для магістратури в Німеччині (близько 992 EUR/міс + страхування), дедлайни зазвичай восени за рік до старту. "
            "Erasmus Mundus Joint Masters повністю фінансує навчання у 2-3 європейських університетах, Chevening покриває 1 рік магістратури у Великій Британії, "
            "а Visegrad Scholarship підтримує навчання у Польщі, Чехії, Словаччині та Угорщині."
        ),
    },
    {
        "id": "doc_09_english_tests",
        "title": "Мовні сертифікати: IELTS Academic, TOEFL iBT, Duolingo",
        "content": (
            "Для англомовних програм найчастіше приймають IELTS Academic (типовий мінімум 6.0-7.0, іноді з вимогою не нижче 6.0 за кожну секцію) "
            "або TOEFL iBT (зазвичай 80-100 балів). "
            "Сертифікати IELTS та TOEFL дійсні рівно 2 роки на момент подачі заявки. "
            "Duolingo English Test приймають лише окремі університети, тому перед складанням потрібно перевіряти перелік визнаних тестів конкретної програми."
        ),
    },
    {
        "id": "doc_10_housing_insurance",
        "title": "Студентське житло та медичне страхування (Studentenwerk, TK, AOK)",
        "content": (
            "Подаватися на державний студентський гуртожиток (наприклад, Studentenwerk у Німеччині або студентські кампуси в Нідерландах) "
            "потрібно одразу після отримання листа про зарахування, бо черги тривають 3-6 місяців. "
            "У Німеччині для студентів до 30 років обов'язкове державне медичне страхування (наприклад, TK або AOK), яке коштує близько 125-140 EUR на місяць. "
            "Приватна оренда кімнати (WG) у великих містах Європи зазвичай обходиться у 450-850 EUR/міс залежно від міста."
        ),
    },
    {
        "id": "doc_11_cz_sk_study",
        "title": "Вступ і студентська віза до Чехії (CZ) та Словаччини (SK)",
        "content": (
            "У державних університетах Чехії (CZ) та Словаччини (SK) навчання чеською чи словацькою мовою є безкоштовним для іноземців, "
            "тоді як англомовні програми зазвичай платні (орієнтовно 3 500–7 000 EUR на рік). "
            "Для перебування в Чехії оформлюють довгострокову студентську візу (dlouhodobé vízum / study visa), "
            "а у Словаччині — дозвіл на тимчасове проживання з метою навчання (prechodný pobyt) із підтвердженням житла, довідкою про несудимість із апостилем "
            "та випискою з банку про наявність коштів."
        ),
    },
]


def _build_embedding_function(backend: str) -> Any:
    """Повертає embedding-функцію ChromaDB для обраного бекенда."""
    if backend == "default":
        return None  # Вбудований all-MiniLM-L6-v2
    if backend == "multilingual":
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        return SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
    raise ValueError(f"Невідомий EMBEDDING_BACKEND: '{backend}'. Допустимі: 'default', 'multilingual'.")


def get_knowledge_collection(
    chroma_dir: str = CHROMA_DIR,
    backend: str = EMBEDDING_BACKEND,
):
    """Ініціалізує PersistentClient ChromaDB і завантажує документи (з кешуванням у межах процесу)."""
    cache_key = (chroma_dir, backend)
    if cache_key in _COLLECTION_CACHE:
        return _COLLECTION_CACHE[cache_key]

    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collection_name = f"admission_knowledge_{backend}"
    ef = _build_embedding_function(backend)

    kwargs: dict[str, Any] = {
        "name": collection_name,
        "metadata": {"hnsw:space": "cosine"},
    }
    if ef is not None:
        kwargs["embedding_function"] = ef

    collection = client.get_or_create_collection(**kwargs)

    collection.upsert(
        ids=[d["id"] for d in KNOWLEDGE_DOCUMENTS],
        documents=[f"{d['title']}. {d['content']}" for d in KNOWLEDGE_DOCUMENTS],
        metadatas=[{"title": d["title"]} for d in KNOWLEDGE_DOCUMENTS],
    )
    _COLLECTION_CACHE[cache_key] = collection
    return collection


def query_knowledge(
    query: str,
    top_k: int = 3,
    max_distance: float = MAX_DISTANCE,
    chroma_dir: str = CHROMA_DIR,
    backend: str = EMBEDDING_BACKEND,
) -> list[dict[str, Any]]:
    """Виконує семантичний пошук у ChromaDB та відфільтровує нерелевантні результати за порогом."""
    collection = get_knowledge_collection(chroma_dir=chroma_dir, backend=backend)
    raw = collection.query(query_texts=[query], n_results=top_k)

    ids = raw.get("ids", [[]])[0]
    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    filtered = []
    for doc_id, doc_text, meta, dist in zip(ids, docs, metas, distances):
        if dist <= max_distance:
            filtered.append(
                {
                    "doc_id": doc_id,
                    "title": (meta or {}).get("title", doc_id),
                    "distance": round(float(dist), 4),
                    "content": doc_text,
                }
            )
    return filtered


class SearchKnowledgeInput(BaseModel):
    """Параметри пошуку у векторній базі знань про вступ за кордон."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        description=(
            "Пошуковий запит (бажано включати ключові терміни: Sperrkonto, CAS, uni-assist, "
            "GPA, Statement of Purpose, apostille, nostrification, DAAD, IELTS, Studentenwerk)."
        )
    )
    top_k: int = Field(
        default=3,
        description="Скільки найбільш релевантних документів повернути (від 1 до 5).",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        if not v or len(v) < 3:
            raise ValueError("Пошуковий запит має містити щонайменше 3 символи.")
        return v

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError("Параметр top_k має бути від 1 до 5.")
        return v


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str, top_k: int = 3) -> str:
    """Шукає довідкову інформацію у векторній базі знань ChromaDB про процедури вступу за кордон.

    Коли використовувати: питання про студентські візи (Sperrkonto, CAS, IHS), платформи подачі
    (uni-assist, Studielink, UCAS), переведення оцінок у GPA, мотиваційний лист (SoP), рекомендації (LoR),
    апостиль, нострифікацію, стипендії (DAAD, Erasmus Mundus, Chevening), IELTS/TOEFL, житло та страхування.
    Коли НЕ використовувати:
    - для підбору конкретних університетів зі списку -> search_universities;
    - для порогів GPA/IELTS і дедлайнів конкретного вишу -> get_admission_requirements;
    - для перевірки шансів вступника -> check_eligibility;
    - для точного розрахунку вартості навчання -> estimate_total_cost;
    - для подачі заявки -> submit_application.
    """
    hits = query_knowledge(query=query, top_k=top_k)
    if not hits:
        return "Релевантних документів у базі знань не знайдено."
    return json.dumps(
        {"data_type": "knowledge_base_rag", "count": len(hits), "results": hits},
        ensure_ascii=False,
    )