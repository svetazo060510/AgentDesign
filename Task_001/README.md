# Практичне завдання №1 — Data Analyst Agent (Варіант 5)

Проєкт реалізує двох агентів для аналізу продажів за 2025 рік (**ReAct** та **Plan-and-Execute**) на LangGraph із валідацією інструментів через Pydantic v2, збереженням стану в SQLite (`SqliteSaver`), базою знань у ChromaDB та підтвердженням ризикових дій (HITL через `interrupt_before`).

Основні параметри поточного прогону:
- LLM: `gemini-3.5-flash-lite` (Gemini API)
- Ембеддинги для RAG: `paraphrase-multilingual-MiniLM-L12-v2` (`cosine`, поріг `MAX_DISTANCE = 0.55`)
- Офлайн-тести: `43 passed, 1 deselected, 1 warning in 1.39s`
- `agent_state.db`: 94 чекпоінтів у 4 окремих тредах
- `analytics_data.db` після всіх демо: `sales_2025` (96 рядків), `sales_import_staging` (0), `audit_log` (1 запис)

## 1. Структура проєкту

```text
Task_001/
├── config.py                  # Робота з .env, вибір моделі, ретраї з урахуванням дедлайну
├── data.py                    # Ініціалізація SQLite (sales_2025, staging, audit_log) та GROUND_TRUTH
├── schemas.py                 # Pydantic-схеми інструментів і безпечний парсер where_clause
├── safety.py                  # Deadline, детектор циклів OscillationDetector, логер траєкторій
├── tools.py                   # 5 доменних інструментів та автоматичні fallback-переходи
├── knowledge.py               # ChromaDB + 10 документів українською + search_analytics_kb
├── react_agent.py             # ReAct-агент (max_steps=10, timeout=120 с)
├── plan_execute.py            # Plan-and-Execute, SqliteSaver та HITL-пауза перед видаленням
├── evaluation.py              # Перевірка відповідей агентів (0–4) за еталонними цифрами
├── run_demos.py               # Сценарії живих запусків (у т.ч. 2-процесний HITL)
├── generate_readme.py         # Оновлення README.md із реальних результатів прогону
├── smoke_test.py              # Базова перевірка API-ключа, SQLite, ChromaDB та structured output
├── requirements.txt / pytest.ini / .env.example / .gitignore
├── docs/
│   ├── react_graph.mmd        # Mermaid-діаграма графа ReAct
│   └── plan_execute_graph.mmd # Mermaid-діаграма графа Plan-and-Execute
├── tests/                     # Офлайн-тести на фейковій LLM, фейкових ембеддингах і годиннику
├── analytics_data.db          # База даних продажів
├── agent_state.db             # Стан графа (SqliteSaver)
├── trajectory.json            # Траєкторія ReAct на контрольній задачі
├── trajectories/              # Траєкторії окремих запусків
├── demo_results.json          # Зведені результати run_demos.py
└── pytest_results.txt         # Збережений лог pytest
```

### Інструменти агента

Усі інструменти валідують вхідні аргументи через Pydantic v2 і повертають JSON формату `{"status": "ok", "data": ...}` або `{"status": "error", "error": ..., "hint": ...}`. Помилки валідації не кидають виняток, а повертаються агенту як текст, щоб він міг виправити запит.

| Інструмент | Що робить | Валідація та обмеження |
| --- | --- | --- |
| `run_query(table, columns, where_clause, aggregation)` | Read-only запит до SQLite; `group_by_month_mom` одразу рахує помісячну виручку, MoM % і масив `values` | Whitelist таблиць і колонок, парсер `where_clause` (тільки `AND`, параметри `?`), підключення `mode=ro` |
| `describe_stats(data_json)` | Базова статистика: count, sum, mean, median, std, min, max, Q1, Q3 | Непорожній JSON-масив скінченних чисел (відсіює `NaN` / `Infinity`) |
| `detect_anomalies(values, method)` | Пошук викидів через `zscore` (`abs(z) > 2.0`) або `iqr` (`1.5 * IQR`) | Мінімум 4 числа; при нульовій дисперсії автоматичний fallback `zscore → iqr` |
| `linear_forecast(values, periods_ahead, ignore_indices)` | Лінійний прогноз (OLS) на 1..12 періодів; `ignore_indices` дозволяє прибрати аномалії без зміщення осі часу | Мінімум 3 точки після фільтрації; при збої OLS — fallback на ковзне середнє |
| `delete_records(table, where_clause)` | Ризикова операція: видалення рядків + запис у `audit_log` в одній транзакції | Працює тільки через HITL, обов'язковий `where_clause`, ліміт `MAX_DELETE_ROWS = 50` |
| `search_analytics_kb(query, top_k)` | Пошук по локальній базі знань у ChromaDB | `query` від 2 символів, `top_k` у межах 1..5, фільтрація за `MAX_DISTANCE` |

## 2. Як запустити

1. Підготувати оточення:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Запустити офлайн-тести (ключ API та інтернет не потрібні):
```bash
python -m pytest -v
```

3. Для живих запусків скопіювати `.env.example` у `.env` і додати `GOOGLE_API_KEY`. При першому зверненні до RAG завантажиться модель `paraphrase-multilingual-MiniLM-L12-v2` (~471 МБ):
```bash
python smoke_test.py
python run_demos.py
python generate_readme.py
```

## 3. Порівняння ReAct і Plan-and-Execute

Обидва агенти запускалися на одній контрольній задачі:
*«Проаналізуй дані продажів за 2025 рік у таблиці sales_2025: обчисли щомісячну виручку, знайди місяць із найбільшим зростанням MoM, вияви аномалії та побудуй прогноз на наступний квартал (3 місяці). Зверни увагу на вплив аномалій на прогноз.»*

Еталонні значення з `GROUND_TRUTH`: сумарна виручка за рік — `1,444,000` грн, найбільший приріст MoM — у `2025-08` (`+416.67%`, відскок після провалу в липні), аномальні місяці — `2025-07, 2025-11`. Прогноз на Q1 2026 по сирому ряду дає `[153287.88, 158357.81, 163427.74]`, а після виключення аномалій — `[137275.0, 139800.0, 142325.0]`.

| Метрика | ReAct | Plan-and-Execute |
| --- | ---: | ---: |
| Статус (`stop_reason`) | `completed` | `completed` |
| Кроків | 4 | 4 |
| Перепланувань (`replan_count`) | — | 0 |
| Викликів LLM | 5 | 13 |
| Викликів інструментів | 4 | 4 |
| Час виконання (мс) | 34433.83 | 79674.65 |
| Витрачено токенів | 12654 | 22946 |
| Оцінка за `GROUND_TRUTH` | **4/4** | **4/4** |

Обидва агенти знайшли всі потрібні цифри (4/4), але ReAct відпрацював помітно швидше (34433.83 мс проти 79674.65 мс) і витратив менше токенів (12654 проти 22946), бо не робить окремих звернень до LLM на планування і перевірку після кожного кроку. Plan-and-Execute дорожчий по часу, зате дає прозорий покроковий план, збереження стану в `SqliteSaver` і точку зупинки HITL перед небезпечними діями. У цьому прогоні Plan-and-Execute викликав: `run_query`, `detect_anomalies`, `run_query`, `linear_forecast`.

Оскільки порівняння робилося на одному прогоні для кожного агента, цифри часу й токенів варто сприймати як орієнтовні, а не як статистику.

## 4. Agentic RAG (ChromaDB)

У базу знань додано 10 коротких статей українською (метрики описової статистики, Z-score, IQR, лінійна регресія й R², вибір візуалізацій, SQL-агрегації, ефект низької бази в MoM/QoQ, розбір аномалій і очищення ряду перед прогнозом). Перевірка того, чи агент сам правильно обирає між RAG і SQL-інструментами (3/3):

| Сценарій | Викликані інструменти | Пройдено |
| --- | --- | --- |
| RAG-only | `search_analytics_kb` | Так |
| Tool-only | `run_query`, `run_query` | Так |
| Hybrid | `run_query`, `search_analytics_kb`, `detect_anomalies` | Так |

## 5. Збереження стану (`SqliteSaver`) і HITL (`interrupt_before`)

- **Пам'ять у межах треду (`memory-session-1`):** два послідовні запити зберегли 4 повідомлення у стані, а паралельний тред `memory-isolated-2` залишився порожнім (`isolated_thread_empty = True`).
- **Перезапуск між процесами + HITL `approve` (`hitl-approve-staging`):** процес `PID 60850` зупинився перед `risky_tool_node` (попередній підрахунок показав 3 рядки у `sales_import_staging`) і завершився. Окремий процес `PID 60993` відкрив `agent_state.db`, прочитав 4 чекпоінти через `get_state_history()`, отримав підтвердження і видалив тестові записи (`sales_import_staging`: 3 → 0; `sales_2025` залишилася з 96 рядками).
- **HITL `reject` (`hitl-reject-sales`):** при спробі видалити липневі дані з `sales_2025` (8 рядків) функція `resume_hitl_reject()` оновила стан через `update_state(..., as_node="risky_tool_node")`, після чого `replanner` завершив роботу без зайвого виклику LLM зі статусом `hitl_rejected`. Усі 96 рядків у `sales_2025` залишилися на місці.

## 6. Схеми графів (`draw_mermaid()`)

### ReAct (`docs/react_graph.mmd`)
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent_node(agent_node)
	tools_node(tools_node)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent_node;
	agent_node -.-> __end__;
	agent_node -.-> tools_node;
	tools_node -.-> __end__;
	tools_node -.-> agent_node;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Plan-and-Execute (`docs/plan_execute_graph.mmd`)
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
	risky_tool_node(risky_tool_node<hr/><small><em>__interrupt = before</em></small>)
	replanner(replanner)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	executor -.-> replanner;
	executor -.-> risky_tool_node;
	planner -.-> __end__;
	planner -.-> executor;
	replanner -.-> __end__;
	replanner -.-> executor;
	risky_tool_node --> replanner;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 7. Відповіді на аналітичні питання (Варіант 5)

1. **Як Plan-and-Execute розкладає складний аналітичний запит на послідовні кроки?**
   Спочатку вузол `planner` через `llm.with_structured_output(Plan)` формує список із 1–6 конкретних кроків. Наприклад, на контрольній задачі 2025 року він склав 4 кроки: 1) Виконати SQL-запит для розрахунку щомісячної виручки та темпу її зростання (MoM) за 2025 рік у таблиці sales_2025; 2) Запустити детектор аномалій для виявлення незвичних коливань у щомісячних даних продажів; 3) Визначити місяць із найбільшим абсолютним та відносним зростанням MoM; 4) Побудувати лінійний прогноз на наступний квартал з урахуванням виявлених аномалій, використовуючи параметри для ігнорування аномальних індексів; Далі `executor` виконує кожен крок по черзі у вкладеному ReAct-циклі, передаючи вже отримані результати (`past_steps`) далі, а `replanner` після кожного кроку вирішує, чи йти за планом (`continue`), перебудувати його (`replan`), чи завершувати відповідь (`finish`).

2. **Чому `delete_records` потребує HITL, а `run_query` — ні?**
   `run_query` працює лише на читання: база відкривається в режимі `mode=ro`, назви таблиць і колонок перевіряються за білим списком, а значення підставляються як параметри `?`, тож змінити дані цей інструмент не може. `delete_records` реально видаляє рядки з таблиці. Тому `executor` перехоплює його виклик, робить read-only підрахунок рядків, що потрапляють під видалення (`affected_rows_preview`), і зупиняє граф на `interrupt_before=["risky_tool_node"]`. Видалення виконується тільки після явного підтвердження, у межах ліміту `MAX_DELETE_ROWS = 50` і з записом у `audit_log`.

3. **Як structured outputs гарантують коректний формат плану аналізу?**
   `with_structured_output(Plan)` і `with_structured_output(ReplanDecision)` передають моделі JSON-схему, щоб вона повертала дані в потрібній структурі. Оскільки на практиці провайдер іноді все одно може повернути неповний або некоректний об'єкт, у `plan_execute.py` є додаткова перевірка через валідатори Pydantic (1..6 непорожніх кроків у `Plan`, обов'язкові `new_steps` для `replan` і `final_answer` для `finish`). Якщо виникає `ValidationError`, `_invoke_structured()` робить один повторний запит, а при повторній помилці спрацьовує безпечний fallback.

4. **Опишіть сценарій, де `replanner` змінює стратегію аналізу за результатами першого кроку.**
   У таблиці `sales_2025` є два різкі викиди: провал у липні (`24 000` грн) і сплеск у листопаді (`224 000` грн). Через них серпень показує штучно великий приріст MoM (`+416.67%`), а лінійний прогноз по сирому ряду виходить завищеним (`[153287.88, 158357.81, 163427.74]`). Якщо після першого кроку `replanner` бачить такі викиди, він може повернути `action="replan"` із новими кроками — наприклад, окремо перевірити аномалії та перерахувати прогноз через `linear_forecast(..., ignore_indices=[6, 10])`, що дає очищений прогноз `[137275.0, 139800.0, 142325.0]`. Тоді граф переходить одразу в `executor` з оновленим планом (`replan_count += 1`, максимум `MAX_REPLANS = 2`). У живому прогоні модель одразу заклала перевірку аномалій у початковий план (`replan_count = 0`), тому сам механізм перепланування й обмеження `MAX_REPLANS` додатково перевірені в офлайн-тестах `test_plan_execute_replan_changes_strategy_and_merges_trajectory` і `test_plan_execute_respects_max_replans`.

5. **Як timeout захищає від «зависання» на довгих запитах?**
   У `safety.py` реалізовано клас `Deadline` на монотонному таймері (`120 с` для ReAct і `300 с` для Plan-and-Execute):
   - залишок часу перевіряється перед кожним кроком у `agent_node` та `tools_node` (у `trajectory.json` зафіксовано 9 подій і виклики `['run_query', 'detect_anomalies', 'linear_forecast', 'linear_forecast']`);
   - у кожен виклик LLM передається `timeout = min(залишок, 60 с)`, а затримка між ретраями в `call_with_retry()` не перевищує залишок дедлайну;
   - у Plan-and-Execute дедлайн оновлюється на початку кожного нового запиту; якщо спрацьовує `timeout`, `max_steps` або `loop_detected`, агент повертає короткий підсумок уже зібраних даних замість порожнього рядка;
   - для SQLite підключено `conn.set_progress_handler()`, який перериває затяжний SQL-запит.

   Оскільки код синхронний, це кооперативний timeout: він зупиняє SQL-запит і не запускає нові кроки чи ретраї, але не може примусово обірвати довільний сторонній блокуючий виклик посередині — для цього довелося б перевести граф на `ainvoke` + `asyncio.wait_for`.

## 8. Приклад використання

Мінімальний запуск ReAct-агента з коду (потрібен `GOOGLE_API_KEY`):
```python
from config import init_llm
from data import DEFAULT_DB_PATH
from knowledge import create_rag_tool
from react_agent import run_react_agent
from tools import create_domain_tools

tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=False) + [create_rag_tool()]
result = run_react_agent("Яка виручка у липні 2025?", init_llm(), tools, save_trajectory_path="trajectories/my_run.json")
print(result["answer"], result["stop_reason"])
```

Приклади роботи з Plan-and-Execute, чекпоінтами та HITL (`resume_hitl_approve` / `resume_hitl_reject`) винесені в `run_demos.py`.

Приклад виводу інструментів на еталонній БД:
```text
run_query(group_by_month_mom) -> top_mom_month=2025-08, top_mom_pct=416.67
detect_anomalies(iqr)         -> anomaly_indices=[6, 10], anomaly_values=[24000.0, 224000.0]
linear_forecast(ignore=...)   -> slope=2525.0, r_squared=0.9931, forecast=[137275.0, 139800.0, 142325.0]
```
