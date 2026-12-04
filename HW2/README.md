# Plan-and-Execute агент із пам'яттю SQLite, Agentic RAG та HITL

## 1. Опис проєкту
Локальний модульний Python-проєкт (`HW2/`) продовжує асистента зі вступу до закордонних університетів із ДЗ №1 та розширює його до архітектури **Plan-and-Execute** у **LangGraph** на базі **Google Gemini API** (`gemini-3.5-flash-lite`). Агент спочатку формує структурований план кроків (`Plan`), послідовно виконує його з використанням доменних інструментів і векторної бази знань **ChromaDB** (**Agentic RAG**), адаптує план через `ReplanDecision`, зберігає кожен стан у файлі **`agent_state.db`** (**SqliteSaver**) та зупиняється на підтвердження людини (**HITL** через `interrupt()`) перед незворотною подачею заявки. Усі дані про університети та заявників є демонстраційними (mock).

## 2. Архітектура (`planner → executor → hitl_gate → hitl_execute → replanner`)
- **LLM-провайдер і модель:** `ChatGoogleGenerativeAI` (Google Gemini API), фактично використана модель `gemini-3.5-flash-lite` через ланцюжок пріоритетів `MODEL_CANDIDATES` без зміни `temperature` для сімейства Gemini 3, із повторними спробами `call_with_retry` (3 спроби, база 5 с) і `safe_structured_invoke`.
- **П'ять вузлів графа:**
  1. `planner` — генерує структурований `Plan(goal, steps)` через `with_structured_output(Plan)`.
  2. `executor` — виконує поточний крок `plan[current_step]` із перевіркою лімітів та осциляцій; безпечні інструменти виконує одразу, а при виявленні ризикового `submit_application` зберігає його в `pending_tool_call` і передає керування в `hitl_gate`.
  3. `hitl_gate` — не містить викликів LLM чи побічних ефектів до `interrupt()`, тому при `Command(resume=...)` повторний виклик моделі не відбувається; підтримує `approve`, `edit` (з ревалідацією через Pydantic і до 2 повторних `interrupt`), `reject` та fail-safe для невідомих рішень.
  4. `hitl_execute` — окремий вузол, який виконує підтверджену заявку ідемпотентно (ключ `thread_id:крок` у таблиці `submitted_applications`) або при `reject` ставить `user_rejected=True` без виклику інструменту.
  5. `replanner` — при `user_rejected` або спрацюванні захисних лімітів завершує роботу детерміновано без LLM; підтримує режими `always` (виклик `ReplanDecision` після кожного кроку, Завдання 1) та `smart` (економія викликів на успішних проміжних кроках, Завдання 2–4).
- **Інструменти (6 tools):** 4 доменні з ДЗ №1 (`search_universities`, `get_admission_requirements`, `check_eligibility`, `estimate_total_cost`) + `search_knowledge` (RAG) + ризиковий `submit_application` (HITL). Усі схеми побудовані на Pydantic v2 (`Field(description=...)`, `@field_validator`, `ConfigDict(str_strip_whitespace=True)`).
- **Детекція осциляцій (тут враховано фідбек ментора з ДЗ №1):** у `safety.py` реалізовано підрахунок частоти хешів `(tool_name, args)` у ковзному вікні (`window_size=6`, `max_repeats=3`), який зберігає історію `tool_history` прямо у стані графа (переживає перезапуск). Такий підхід ловить і послідовні повтори (`A→A→A`), і осциляції (`A→B→A→B→A`). Для нашого домену частотний підхід виправданий тим, що всі безпечні інструменти є детермінованими (повторний виклик із тими самими аргументами завжди повертає той самий JSON); для polling-інструментів із мінливим станом у часі знадобився б окремий виняток. Довші цикли страхують `MAX_TOTAL_STEPS = 8`, `MAX_REPLANS = 2` та `recursion_limit = 38`.
- **Persistence і why sync `SqliteSaver`:** за вимогами ДЗ №2 використано синхронний `SqliteSaver(sqlite3.connect("agent_state.db", check_same_thread=False))`. Жорсткий wall-clock timeout свідомо не застосовується, бо час очікування людини на `interrupt()` не має обривати сесію; для production-переходу на `ainvoke + asyncio.wait_for` потрібна заміна checkpointer на `AsyncSqliteSaver` / `AsyncPostgresSaver`.

### Mermaid-схема графа (згенеровано з коду в `docs/graph.mmd`)
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	executor(executor)
	hitl_gate(hitl_gate)
	hitl_execute(hitl_execute)
	replanner(replanner)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	executor -.-> hitl_gate;
	executor -.-> replanner;
	hitl_execute --> replanner;
	hitl_gate --> hitl_execute;
	planner --> executor;
	replanner -.-> __end__;
	replanner -.-> executor;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 3. Інструкція запуску (локальний проєкт у VS Code, Python 3.14.5)
1. Створити й активувати віртуальне середовище:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Встановити залежності:
   ```bash
   pip install -r requirements.txt
   ```
3. Скопіювати `.env.example` у `.env` і додати свій ключ `GOOGLE_API_KEY` (з Google AI Studio).
4. Запустити офлайн-тести (`ScriptedLLM`, 0 звернень до API):
   ```bash
   python -m pytest -v
   ```
5. Запустити повний прогін живих демонстрацій (Завдання 1–4, створення `agent_state.db` і `demo_results.json`):
   ```bash
   python run_demos.py
   ```
   *(Додаткові прапорці: `--only task1|task2|task3|task4`, `--resume`, `--keep-db`, `--interactive-hitl`.)*
6. Перевірити БД та перегенерувати `README.md`:
   ```bash
   python generate_readme.py
   ```

## 4. База знань ChromaDB та Agentic RAG
- **Сховище:** `chromadb.PersistentClient(path="./chroma_db")`, косинусна метрика (`hnsw:space: cosine`), ідемпотентне завантаження через `upsert`, телеметрія вимкнена.
- **Вибір embedding-моделі та калібрування:** початкове тестування на дефолтній англомовній моделі `all-MiniLM-L6-v2` показало слабкий recall українською (запит про `Sperrkonto` не повернув `doc_01_de_visa` у топ-3, а нерелевантний «рецепт українського борщу» отримав відстань `0.57`). За критерієм плану проєкт переключено на `EMBEDDING_BACKEND = "multilingual"` (`paraphrase-multilingual-MiniLM-L12-v2`): усі 4 релевантні українські запити потрапили в топ-3 із відстанню `0.20–0.44`, тоді як нерелевантний запит починається з `0.5556`. Відкалібрований поріг `MAX_DISTANCE = 0.52` надійно відсікає нерелевантні запити.

| Document ID | Тема документа (11 документів) |
|---|---|
| `doc_01_de_visa` | Німецька студентська віза та блокований рахунок Sperrkonto |
| `doc_02_uk_visa` | Британська студентська віза Student Route, CAS та IHS |
| `doc_03_platforms` | Платформи подачі документів: uni-assist, Studielink, UCAS |
| `doc_04_gpa_conversion` | Переведення українських оцінок у шкалу GPA 0.0-4.0 |
| `doc_05_sop` | Мотиваційний лист (Statement of Purpose / Motivation Letter) |
| `doc_06_lor_cv` | Рекомендаційні листи (LoR) та академічне резюме Europass CV |
| `doc_07_apostille` | Апостиль, нострифікація та присяжний переклад (CZ, SK, PL) |
| `doc_08_scholarships` | Стипендіальні програми: DAAD, Erasmus Mundus, Chevening, Visegrad |
| `doc_09_english_tests` | Мовні сертифікати: IELTS Academic, TOEFL iBT, Duolingo |
| `doc_10_housing_insurance` | Студентське житло та медичне страхування (Studentenwerk, TK, AOK) |
| `doc_11_cz_sk_study` | Вступ і студентська віза до Чехії (CZ) та Словаччини (SK) |

## 5. Ризиковий tool та HITL Flow
- **Ризиковий інструмент:** `submit_application` — подача офіційної заявки зі сплатою незворотного реєстраційного збору (`application_fee_eur`).
- **Захист і ідемпотентність:** перевірка `RISKY_TOOLS` жорстко вшита в код `executor` (агент зупиняється на `interrupt()` навіть при прямому проханні користувача). Підтверджені заявки пишуться в таблицю `submitted_applications` у `agent_state.db` з унікальним ключем `idempotency_key = thread_id:крок`. При `reject` інструмент не викликається, а `replanner` завершує сесію детерміновано без LLM.

## 6. Результати демонстрацій та аналіз

### Завдання 1 — Plan-and-Execute (`replan_mode="always"`)
| Сценарій | Тип | Кроків | Перепланувань | Викликані tools | Час, мс | Статус |
|---|---|---|---|---|---|---|
| T1_simple | simple | 1 | 0 | get_admission_requirements | 4637 | `completed` |
| T1_complex | complex | 4 | 0 | search_universities, get_admission_requirements, check_eligibility, estimate_total_cost | 17567 | `completed` |
| T1_replan | replan | 2 | 1 | search_universities, search_universities | 33309 | `completed` |

**Перепланування (`T1_replan`):** фінальний план після `replan` — ['Шукати університети у Чехії або Польщі за спеціальністю AI та вартістю до 5000 EUR [tool: search_universities]']; фактичні виклики `search_universities` виконано для країн: `NL`, `DE`. Executor будує аргументи з початкового запиту та історії результатів, а не лише з тексту кроку, тому країна у виклику може відрізнятися від формулювання кроку плану.

### Завдання 2 — `SqliteSaver` Persistence та ізоляція `thread_id`
- **Справжній перезапуск між процесами (`thread_id="session-resume-001"`):**
  - Фаза 1: `PID = 37735`, зупинка через `interrupt_after=["executor"]` після кроку `1/3` (`results = 1`).
  - Фаза 2 (новий процес): `PID = 37743`, відновлено стан із кроку `1` та завершено план за `3` кроки (`stop_reason = completed`, `8376` мс).
- **Ізоляція сесій (`thread_id="session-isolated-002"`):** незалежний запит виконано за `1` крок (`isolated_ok = True`).
- **Перевірка `agent_state.db`:** загалом `41` checkpoints для `5` сесій (`hitl-approve`, `hitl-edit`, `hitl-reject`, `session-isolated-002`, `session-resume-001`); WAL-буфер скинуто через `PRAGMA wal_checkpoint(TRUNCATE)`.

### Завдання 3 — Agentic RAG (самостійний вибір RAG vs Tools)
| Сценарій | Очікувана стратегія | Фактичні tools | Додаткові (допустимі) tools | Час, мс | Коректний вибір RAG |
|---|---|---|---|---|---|
| T3_rag_only | лише RAG (`search_knowledge`) | search_knowledge, search_knowledge | — | 17601 | так |
| T3_tool_only | без RAG (табличні tools) | search_universities, estimate_total_cost | search_universities | 4260 | так |
| T3_hybrid | RAG + табличні tools | search_universities, get_admission_requirements, search_knowledge | get_admission_requirements | 12706 | так |

**Критерій:** агент має викликати потрібні tools сценарію й не викликати заборонені (у довідковому запиті — жодних табличних tools, у розрахунковому — `search_knowledge`); допоміжні виклики поза цими списками допускаються й винесені в окрему колонку. Стратегія вибору RAG спрацювала у **3/3** сценаріїв.

### Завдання 4 — HITL (`approve` / `reject` / `edit`)
| Сценарій | `thread_id` | Рішення | `stop_reason` | Записів у БД | Спеціальність у записі |
|---|---|---|---|---|---|
| T4_hitl_approve | `hitl-approve` | `approve` | `completed` | 0 → 1 | AI |
| T4_hitl_reject | `hitl-reject` | `reject` | `user_rejected` | 1 → 1 | — |
| T4_hitl_edit | `hitl-edit` | `edit` | `completed` | 1 → 2 | Data Science |

### Перевірка таблиці `submitted_applications` у `agent_state.db`
| Application ID | Idempotency Key | Виш | Ступінь | Спеціальність | Збір |
|---|---|---|---|---|---|
| `APP-TUM-D9DD32` | `hitl-approve:2` | TUM | master | AI | 75.0 EUR |
| `APP-TUM-53EA4E` | `hitl-edit:2` | TUM | master | Data Science | 90.0 EUR |

## 7. Обмеження та напрямки покращення
- Дані університетів, курси валют і дані заявника (`Test Student`) є демонстраційними (mock).
- Поведінка LLM недетермінована. У Завданні 3 агент додавав допоміжні виклики: `T3_tool_only` — search_universities; `T3_hybrid` — get_admission_requirements.
- Найдовший сценарій — `T1_replan` (33309 мс): час залежить від затримки API Gemini, повторних спроб при `429`/`503` і (для першого запиту до `search_knowledge`) завантаження embedding-моделі в пам'ять.
- На безкоштовному тарифі Gemini API можливі тимчасові помилки `429`/`503` (пом'якшено паузою `DEMO_PAUSE = 8 с` та `call_with_retry`).
- Для production-використання з високим навантаженням варто перейти на `AsyncSqliteSaver` / `AsyncPostgresSaver`, `ainvoke` та винести векторне сховище у зовнішній сервіс.

## 8. Структура проєкту (`HW2/`)
- `config.py` — завантаження `.env`, `MODEL_CANDIDATES`, `init_llm`, `call_with_retry`, `safe_structured_invoke`
- `data.py` — демонстраційна база 9 вишів у 6 країнах, курси валют, `resolve_university`
- `tools.py` — 4 доменні tools із ДЗ №1 + ризиковий `submit_application` та ідемпотентна таблиця в SQLite
- `knowledge.py` — ChromaDB `PersistentClient`, 11 документів, `search_knowledge`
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
