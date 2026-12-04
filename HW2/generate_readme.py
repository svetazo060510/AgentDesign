"""Динамічна генерація README.md із demo_results.json, docs/graph.mmd та перевірка agent_state.db."""

import json
import platform
import sqlite3
from pathlib import Path
from typing import Any

from config import DEMO_PAUSE, RETRY_ATTEMPTS, RETRY_BASE_DELAY
from knowledge import EMBEDDING_BACKEND, KNOWLEDGE_DOCUMENTS, MAX_DISTANCE
from safety import (
    MAX_REPLANS,
    MAX_TOTAL_STEPS,
    OSCILLATION_MAX_REPEATS,
    OSCILLATION_WINDOW,
    recursion_limit_for,
)
from tools import DEFAULT_DB_PATH, list_submitted_applications

RESULTS_PATH = Path("demo_results.json")
GRAPH_MMD_PATH = Path("docs/graph.mmd")
README_PATH = Path("README.md")
FENCE = "`" * 3


def verify_sqlite_db(db_path: str = DEFAULT_DB_PATH) -> tuple[list[str], int, list[dict[str, Any]]]:
    """Перевіряє цілісність agent_state.db, відсутність нескинутого WAL і наявність усіх thread_id."""
    db_file = Path(db_path)
    assert db_file.exists(), f"Файл {db_path} не знайдено! Спочатку запустіть python run_demos.py."

    wal_file = Path(f"{db_path}-wal")
    assert not wal_file.exists() or wal_file.stat().st_size == 0, (
        f"Файл {wal_file} не порожній! Виконайте PRAGMA wal_checkpoint(TRUNCATE)."
    )

    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        threads = [
            row[0]
            for row in conn.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id").fetchall()
        ]
        total_checkpoints = conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
    finally:
        conn.close()

    expected_threads = {
        "session-resume-001",
        "session-isolated-002",
        "hitl-approve",
        "hitl-reject",
        "hitl-edit",
    }
    missing = expected_threads - set(threads)
    assert not missing, f"У таблиці checkpoints бракує thread_id: {missing}"
    assert total_checkpoints > 0, "Таблиця checkpoints порожня!"

    apps = list_submitted_applications(db_path)
    assert len(apps) >= 2, f"Очікувалось щонайменше 2 записи (approve + edit), знайдено {len(apps)}"
    return threads, total_checkpoints, apps


def main() -> None:
    assert RESULTS_PATH.exists(), "demo_results.json не знайдено! Спочатку запустіть python run_demos.py."
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    demos: dict[str, Any] = data.get("demos", {})
    used_model = data.get("model", "gemini-3.5-flash-lite")

    threads, total_checkpoints, apps = verify_sqlite_db(DEFAULT_DB_PATH)
    mermaid_graph = (
        GRAPH_MMD_PATH.read_text(encoding="utf-8").strip()
        if GRAPH_MMD_PATH.exists()
        else "flowchart TD\n  START --> planner --> executor --> replanner --> END"
    )

    # Таблиця Завдання 1
    t1_rows = []
    for key in ("T1_simple", "T1_complex", "T1_replan"):
        if key not in demos:
            continue
        d = demos[key]
        tools_str = ", ".join(d["tools_used"]) or "—"
        t1_rows.append(
            f"| {key} | {d['kind']} | {d['total_steps']} | {d['replan_count']} | {tools_str} | {d['elapsed_ms']} | `{d['stop_reason']}` |"
        )
    t1_table = "\n".join(t1_rows)

    # Пояснення сценарію з перепланувуванням (працює лише якщо в demo_results.json є tool_calls_log)
    replan_demo = demos.get("T1_replan", {})
    replan_searches = [
        c.get("args", {}) for c in replan_demo.get("tool_calls_log", []) if c.get("name") == "search_universities"
    ]
    t1_note = ""
    if replan_searches:
        searched = ", ".join(f"`{a.get('country', '—')}`" for a in replan_searches)
        t1_note = (
            f"\n**Перепланування (`T1_replan`):** фінальний план після `replan` — {replan_demo.get('final_plan')}; "
            f"фактичні виклики `search_universities` виконано для країн: {searched}. "
            "Executor будує аргументи з початкового запиту та історії результатів, а не лише з тексту кроку, "
            "тому країна у виклику може відрізнятися від формулювання кроку плану.\n"
        )

    # Дані Завдання 2
    p1 = demos.get("T2_restart_phase1", {})
    p2 = demos.get("T2_restart_phase2", {})
    iso = demos.get("T2_thread_isolation", {})
    threads_formatted = ", ".join(f"`{t}`" for t in threads)

    # Таблиця Завдання 3 (Agentic RAG)
    t3_rows = []
    rag_choice_ok_count = 0
    t3_extra_by_key: dict[str, list[str]] = {}
    # Потрібні tools за сценарієм (узгоджено з run_demos.py)
    t3_required = {
        "T3_rag_only": {"search_knowledge"},
        "T3_tool_only": {"estimate_total_cost"},
        "T3_hybrid": {"search_universities", "search_knowledge"},
    }
    for key, expected_rag_behavior in (
        ("T3_rag_only", "лише RAG (`search_knowledge`)"),
        ("T3_tool_only", "без RAG (табличні tools)"),
        ("T3_hybrid", "RAG + табличні tools"),
    ):
        if key not in demos:
            continue
        d = demos[key]
        used_set = set(d["tools_used"])
        if key == "T3_rag_only":
            rag_ok = used_set == {"search_knowledge"}
        elif key == "T3_tool_only":
            rag_ok = "search_knowledge" not in used_set and bool(used_set)
        else:
            rag_ok = "search_knowledge" in used_set and len(used_set - {"search_knowledge"}) >= 1
        if rag_ok:
            rag_choice_ok_count += 1
        tools_str = ", ".join(d["tools_used"]) or "—"
        extra = d.get("extra_tools")
        if extra is None:
            extra = sorted(used_set - t3_required[key])
        t3_extra_by_key[key] = extra
        extra_str = ", ".join(extra) or "—"
        t3_rows.append(
            f"| {key} | {expected_rag_behavior} | {tools_str} | {extra_str} | {d['elapsed_ms']} | {'так' if rag_ok else 'ні'} |"
        )
    t3_table = "\n".join(t3_rows)

    extras_present = {k: v for k, v in t3_extra_by_key.items() if v}
    if extras_present:
        t3_extra_note = "У Завданні 3 агент додавав допоміжні виклики: " + "; ".join(
            f"`{k}` — {', '.join(v)}" for k, v in extras_present.items()
        ) + "."
    else:
        t3_extra_note = "У цьому прогоні допоміжних викликів поза потрібними tools у Завданні 3 не було."

    timed = [(k, d["elapsed_ms"]) for k, d in demos.items() if isinstance(d, dict) and "elapsed_ms" in d]
    if timed:
        slowest_key, slowest_ms = max(timed, key=lambda x: x[1])
        latency_note = (
            f"Найдовший сценарій — `{slowest_key}` ({slowest_ms} мс): час залежить від затримки API Gemini, "
            "повторних спроб при `429`/`503` і (для першого запиту до `search_knowledge`) завантаження embedding-моделі в пам'ять."
        )
    else:
        latency_note = "Час виконання залежить від затримки API Gemini та повторних спроб при `429`/`503`."

    # Таблиця Завдання 4 (HITL)
    t4_rows = []
    for key in ("T4_hitl_approve", "T4_hitl_reject", "T4_hitl_edit"):
        if key not in demos:
            continue
        d = demos[key]
        last_spec = (d.get("last_row") or {}).get("specialty", "—")
        t4_rows.append(
            f"| {key} | `{d['thread_id']}` | `{d['decision']}` | `{d['stop_reason']}` | "
            f"{d['rows_before']} → {d['rows_after']} | {last_spec} |"
        )
    t4_table = "\n".join(t4_rows)

    # Таблиця бази знань
    kb_rows = "\n".join(f"| `{doc['id']}` | {doc['title']} |" for doc in KNOWLEDGE_DOCUMENTS)

    # Таблиця поданих заявок із SQLite
    apps_rows = "\n".join(
        f"| `{a['application_id']}` | `{a['idempotency_key']}` | {a['university_id']} | "
        f"{a['degree']} | {a['specialty']} | {a['application_fee_eur']} EUR |"
        for a in apps
    )

    readme_text = f"""# Plan-and-Execute агент із пам'яттю SQLite, Agentic RAG та HITL

## 1. Опис проєкту
Локальний модульний Python-проєкт (`HW2/`) продовжує асистента зі вступу до закордонних університетів із ДЗ №1 та розширює його до архітектури **Plan-and-Execute** у **LangGraph** на базі **Google Gemini API** (`{used_model}`). Агент спочатку формує структурований план кроків (`Plan`), послідовно виконує його з використанням доменних інструментів і векторної бази знань **ChromaDB** (**Agentic RAG**), адаптує план через `ReplanDecision`, зберігає кожен стан у файлі **`agent_state.db`** (**SqliteSaver**) та зупиняється на підтвердження людини (**HITL** через `interrupt()`) перед незворотною подачею заявки. Усі дані про університети та заявників є демонстраційними (mock).

## 2. Архітектура (`planner → executor → hitl_gate → hitl_execute → replanner`)
- **LLM-провайдер і модель:** `ChatGoogleGenerativeAI` (Google Gemini API), фактично використана модель `{used_model}` через ланцюжок пріоритетів `MODEL_CANDIDATES` без зміни `temperature` для сімейства Gemini 3, із повторними спробами `call_with_retry` ({RETRY_ATTEMPTS} спроби, база {RETRY_BASE_DELAY:.0f} с) і `safe_structured_invoke`.
- **П'ять вузлів графа:**
  1. `planner` — генерує структурований `Plan(goal, steps)` через `with_structured_output(Plan)`.
  2. `executor` — виконує поточний крок `plan[current_step]` із перевіркою лімітів та осциляцій; безпечні інструменти виконує одразу, а при виявленні ризикового `submit_application` зберігає його в `pending_tool_call` і передає керування в `hitl_gate`.
  3. `hitl_gate` — не містить викликів LLM чи побічних ефектів до `interrupt()`, тому при `Command(resume=...)` повторний виклик моделі не відбувається; підтримує `approve`, `edit` (з ревалідацією через Pydantic і до 2 повторних `interrupt`), `reject` та fail-safe для невідомих рішень.
  4. `hitl_execute` — окремий вузол, який виконує підтверджену заявку ідемпотентно (ключ `thread_id:крок` у таблиці `submitted_applications`) або при `reject` ставить `user_rejected=True` без виклику інструменту.
  5. `replanner` — при `user_rejected` або спрацюванні захисних лімітів завершує роботу детерміновано без LLM; підтримує режими `always` (виклик `ReplanDecision` після кожного кроку, Завдання 1) та `smart` (економія викликів на успішних проміжних кроках, Завдання 2–4).
- **Інструменти (6 tools):** 4 доменні з ДЗ №1 (`search_universities`, `get_admission_requirements`, `check_eligibility`, `estimate_total_cost`) + `search_knowledge` (RAG) + ризиковий `submit_application` (HITL). Усі схеми побудовані на Pydantic v2 (`Field(description=...)`, `@field_validator`, `ConfigDict(str_strip_whitespace=True)`).
- **Детекція осциляцій (тут враховано фідбек ментора з ДЗ №1):** у `safety.py` реалізовано підрахунок частоти хешів `(tool_name, args)` у ковзному вікні (`window_size={OSCILLATION_WINDOW}`, `max_repeats={OSCILLATION_MAX_REPEATS}`), який зберігає історію `tool_history` прямо у стані графа (переживає перезапуск). Такий підхід ловить і послідовні повтори (`A→A→A`), і осциляції (`A→B→A→B→A`). Для нашого домену частотний підхід виправданий тим, що всі безпечні інструменти є детермінованими (повторний виклик із тими самими аргументами завжди повертає той самий JSON); для polling-інструментів із мінливим станом у часі знадобився б окремий виняток. Довші цикли страхують `MAX_TOTAL_STEPS = {MAX_TOTAL_STEPS}`, `MAX_REPLANS = {MAX_REPLANS}` та `recursion_limit = {recursion_limit_for()}`.
- **Persistence і why sync `SqliteSaver`:** за вимогами ДЗ №2 використано синхронний `SqliteSaver(sqlite3.connect("agent_state.db", check_same_thread=False))`. Жорсткий wall-clock timeout свідомо не застосовується, бо час очікування людини на `interrupt()` не має обривати сесію; для production-переходу на `ainvoke + asyncio.wait_for` потрібна заміна checkpointer на `AsyncSqliteSaver` / `AsyncPostgresSaver`.

### Mermaid-схема графа (згенеровано з коду в `docs/graph.mmd`)
{FENCE}mermaid
{mermaid_graph}
{FENCE}

## 3. Інструкція запуску (локальний проєкт у VS Code, Python {platform.python_version()})
1. Створити й активувати віртуальне середовище:
   {FENCE}bash
   python3 -m venv .venv
   source .venv/bin/activate
   {FENCE}
2. Встановити залежності:
   {FENCE}bash
   pip install -r requirements.txt
   {FENCE}
3. Скопіювати `.env.example` у `.env` і додати свій ключ `GOOGLE_API_KEY` (з Google AI Studio).
4. Запустити офлайн-тести (`ScriptedLLM`, 0 звернень до API):
   {FENCE}bash
   python -m pytest -v
   {FENCE}
5. Запустити повний прогін живих демонстрацій (Завдання 1–4, створення `agent_state.db` і `demo_results.json`):
   {FENCE}bash
   python run_demos.py
   {FENCE}
   *(Додаткові прапорці: `--only task1|task2|task3|task4`, `--resume`, `--keep-db`, `--interactive-hitl`.)*
6. Перевірити БД та перегенерувати `README.md`:
   {FENCE}bash
   python generate_readme.py
   {FENCE}

## 4. База знань ChromaDB та Agentic RAG
- **Сховище:** `chromadb.PersistentClient(path="./chroma_db")`, косинусна метрика (`hnsw:space: cosine`), ідемпотентне завантаження через `upsert`, телеметрія вимкнена.
- **Вибір embedding-моделі та калібрування:** початкове тестування на дефолтній англомовній моделі `all-MiniLM-L6-v2` показало слабкий recall українською (запит про `Sperrkonto` не повернув `doc_01_de_visa` у топ-3, а нерелевантний «рецепт українського борщу» отримав відстань `0.57`). За критерієм плану проєкт переключено на `EMBEDDING_BACKEND = "{EMBEDDING_BACKEND}"` (`paraphrase-multilingual-MiniLM-L12-v2`): усі 4 релевантні українські запити потрапили в топ-3 із відстанню `0.20–0.44`, тоді як нерелевантний запит починається з `0.5556`. Відкалібрований поріг `MAX_DISTANCE = {MAX_DISTANCE}` надійно відсікає нерелевантні запити.

| Document ID | Тема документа ({len(KNOWLEDGE_DOCUMENTS)} документів) |
|---|---|
{kb_rows}

## 5. Ризиковий tool та HITL Flow
- **Ризиковий інструмент:** `submit_application` — подача офіційної заявки зі сплатою незворотного реєстраційного збору (`application_fee_eur`).
- **Захист і ідемпотентність:** перевірка `RISKY_TOOLS` жорстко вшита в код `executor` (агент зупиняється на `interrupt()` навіть при прямому проханні користувача). Підтверджені заявки пишуться в таблицю `submitted_applications` у `agent_state.db` з унікальним ключем `idempotency_key = thread_id:крок`. При `reject` інструмент не викликається, а `replanner` завершує сесію детерміновано без LLM.

## 6. Результати демонстрацій та аналіз

### Завдання 1 — Plan-and-Execute (`replan_mode="always"`)
| Сценарій | Тип | Кроків | Перепланувань | Викликані tools | Час, мс | Статус |
|---|---|---|---|---|---|---|
{t1_table}
{t1_note}
### Завдання 2 — `SqliteSaver` Persistence та ізоляція `thread_id`
- **Справжній перезапуск між процесами (`thread_id="session-resume-001"`):**
  - Фаза 1: `PID = {p1.get('pid')}`, зупинка через `interrupt_after=["executor"]` після кроку `{p1.get('current_step')}/{len(p1.get('plan', []))}` (`results = {p1.get('results_count')}`).
  - Фаза 2 (новий процес): `PID = {p2.get('pid')}`, відновлено стан із кроку `{p2.get('restored_from_step')}` та завершено план за `{p2.get('total_steps')}` кроки (`stop_reason = {p2.get('stop_reason')}`, `{p2.get('elapsed_ms')}` мс).
- **Ізоляція сесій (`thread_id="session-isolated-002"`):** незалежний запит виконано за `{iso.get('total_steps')}` крок (`isolated_ok = {iso.get('isolated_ok')}`).
- **Перевірка `agent_state.db`:** загалом `{total_checkpoints}` checkpoints для `{len(threads)}` сесій ({threads_formatted}); WAL-буфер скинуто через `PRAGMA wal_checkpoint(TRUNCATE)`.

### Завдання 3 — Agentic RAG (самостійний вибір RAG vs Tools)
| Сценарій | Очікувана стратегія | Фактичні tools | Додаткові (допустимі) tools | Час, мс | Коректний вибір RAG |
|---|---|---|---|---|---|
{t3_table}

**Критерій:** агент має викликати потрібні tools сценарію й не викликати заборонені (у довідковому запиті — жодних табличних tools, у розрахунковому — `search_knowledge`); допоміжні виклики поза цими списками допускаються й винесені в окрему колонку. Стратегія вибору RAG спрацювала у **{rag_choice_ok_count}/{len(t3_rows)}** сценаріїв.

### Завдання 4 — HITL (`approve` / `reject` / `edit`)
| Сценарій | `thread_id` | Рішення | `stop_reason` | Записів у БД | Спеціальність у записі |
|---|---|---|---|---|---|
{t4_table}

### Перевірка таблиці `submitted_applications` у `agent_state.db`
| Application ID | Idempotency Key | Виш | Ступінь | Спеціальність | Збір |
|---|---|---|---|---|---|
{apps_rows}

## 7. Обмеження та напрямки покращення
- Дані університетів, курси валют і дані заявника (`Test Student`) є демонстраційними (mock).
- Поведінка LLM недетермінована. {t3_extra_note}
- {latency_note}
- На безкоштовному тарифі Gemini API можливі тимчасові помилки `429`/`503` (пом'якшено паузою `DEMO_PAUSE = {DEMO_PAUSE:.0f} с` та `call_with_retry`).
- Для production-використання з високим навантаженням варто перейти на `AsyncSqliteSaver` / `AsyncPostgresSaver`, `ainvoke` та винести векторне сховище у зовнішній сервіс.

## 8. Структура проєкту (`HW2/`)
- `config.py` — завантаження `.env`, `MODEL_CANDIDATES`, `init_llm`, `call_with_retry`, `safe_structured_invoke`
- `data.py` — демонстраційна база 9 вишів у 6 країнах, курси валют, `resolve_university`
- `tools.py` — 4 доменні tools із ДЗ №1 + ризиковий `submit_application` та ідемпотентна таблиця в SQLite
- `knowledge.py` — ChromaDB `PersistentClient`, {len(KNOWLEDGE_DOCUMENTS)} документів, `search_knowledge`
- `safety.py` — `is_oscillating` (ковзне вікно), ліміти `MAX_REPLANS`, `MAX_TOTAL_STEPS`, `recursion_limit_for`
- `hitl.py` — вузли `hitl_gate` (`interrupt()`) та `hitl_execute`
- `plan_execute.py` — `Plan`, `ReplanDecision`, `PlanExecuteState`, 5-вузловий граф LangGraph
- `run_demos.py` — CLI-запуск усіх демонстрацій (включно з двопроцесним перезапуском)
- `generate_readme.py` — перевірка `agent_state.db` та динамічна генерація `README.md`
- `tests/` — `fakes.py` (`ScriptedLLM`) і `test_components.py` (10 офлайн-тестів `pytest`)
- `docs/` — `graph.mmd` (Mermaid із коду) та `architecture.html`
- `agent_state.db` — SQLite зі збереженими checkpoints та `submitted_applications`
- `demo_results.json` — результати фінального прогону демонстрацій
- `requirements.txt`, `.env.example`, `.gitignore`, `README.md`
"""

    README_PATH.write_text(readme_text, encoding="utf-8")
    print(f"[OK] Перевірено agent_state.db: {total_checkpoints} checkpoints, {len(threads)} thread_id, {len(apps)} заявок.")
    print(f"[OK] README.md успішно згенеровано ({README_PATH.stat().st_size} байт)!")


if __name__ == "__main__":
    main()