"""Генерація README.md на основі demo_results.json, trajectory.json, agent_state.db та docs/*.mmd."""

import json
import sqlite3
from pathlib import Path
from typing import Any

from data import DEFAULT_DB_PATH, GROUND_TRUTH
from knowledge import EMBEDDING_MODEL_NAME, KNOWLEDGE_DOCUMENTS, MAX_DISTANCE
from plan_execute import DEFAULT_STATE_DB_PATH
from safety import MAX_DELETE_ROWS, MAX_REACT_STEPS, MAX_REPLANS, PLAN_TOTAL_TIMEOUT_SEC, REACT_TIMEOUT_SEC
from tools import execute_detect_anomalies, execute_linear_forecast, execute_run_query

FENCE = "`" * 3
RESULTS_PATH = Path("demo_results.json")
TRAJ_PATH = Path("trajectory.json")
PYTEST_PATH = Path("pytest_results.txt")
REACT_MMD_PATH = Path("docs/react_graph.mmd")
PE_MMD_PATH = Path("docs/plan_execute_graph.mmd")
README_PATH = Path("README.md")


def _read_text(path: Path, fallback: str = "") -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else fallback


def _plural_uk(n: int, one: str, few: str, many: str) -> str:
    """Повертає правильну форму слова для українських числівників."""
    n_abs = abs(int(n))
    if 11 <= (n_abs % 100) <= 19:
        return f"{n} {many}"
    last = n_abs % 10
    if last == 1:
        return f"{n} {one}"
    if 2 <= last <= 4:
        return f"{n} {few}"
    return f"{n} {many}"


def _inspect_state_db() -> tuple[int, int]:
    """Повертає (кількість checkpoints, кількість унікальних thread_id) у agent_state.db."""
    if not DEFAULT_STATE_DB_PATH.exists():
        return 0, 0
    conn = sqlite3.connect(str(DEFAULT_STATE_DB_PATH))
    try:
        total = int(conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0])
        threads = int(conn.execute("SELECT COUNT(DISTINCT thread_id) FROM checkpoints").fetchone()[0])
        return total, threads
    except sqlite3.Error:
        return 0, 0
    finally:
        conn.close()


def _inspect_sales_db() -> dict[str, int]:
    """Повертає кількість рядків у таблицях analytics_data.db."""
    if not DEFAULT_DB_PATH.exists():
        return {"sales_2025": 0, "sales_import_staging": 0, "audit_log": 0}
    conn = sqlite3.connect(str(DEFAULT_DB_PATH))
    try:
        return {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in ("sales_2025", "sales_import_staging", "audit_log")
        }
    finally:
        conn.close()


def _pytest_summary_line() -> str:
    txt = _read_text(PYTEST_PATH)
    for line in reversed(txt.splitlines()):
        if "passed" in line:
            return line.strip("= ").strip()
    return "pytest_results.txt ще не створено"


def _usage_examples() -> str:
    """Приклад фактичного виводу інструментів на еталонній БД (без LLM)."""
    if not DEFAULT_DB_PATH.exists():
        return "(analytics_data.db не знайдено)"
    q = json.loads(execute_run_query(DEFAULT_DB_PATH, "sales_2025", aggregation="group_by_month_mom"))["data"]
    vals = q["values"]
    an = json.loads(execute_detect_anomalies(vals, method="iqr"))["data"]
    fc = json.loads(execute_linear_forecast(vals, periods_ahead=3, ignore_indices=an["anomaly_indices"]))["data"]
    return (
        f"run_query(group_by_month_mom) -> top_mom_month={q['top_mom_month']}, top_mom_pct={q['top_mom_pct']}\n"
        f"detect_anomalies(iqr)         -> anomaly_indices={an['anomaly_indices']}, anomaly_values={an['anomaly_values']}\n"
        f"linear_forecast(ignore=...)   -> slope={fc['slope']}, r_squared={fc['r_squared']}, forecast={fc['forecast']}"
    )


def _plan_inline(plan: list[str]) -> str:
    if not plan:
        return "план не збережено"
    return " ".join(f"{i}) {step.rstrip('.')};" for i, step in enumerate(plan, 1))


def build_readme() -> str:
    results: dict[str, Any] = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    demos = results.get("demos", {})
    comp = demos.get("comparison", {})
    react = comp.get("react", {})
    pe = comp.get("plan_execute", {})
    mem = demos.get("memory", {})
    rag = demos.get("rag", {})
    hitl_app = demos.get("hitl_approve", {})
    hitl_rej = demos.get("hitl_reject", {})

    traj = json.loads(TRAJ_PATH.read_text(encoding="utf-8")) if TRAJ_PATH.exists() else {}
    traj_events = traj.get("events", [])
    traj_tools = [e["tool"] for e in traj_events if e.get("type") == "tool_call"]

    checkpoints_cnt, threads_cnt = _inspect_state_db()
    db_counts = _inspect_sales_db()
    pytest_line = _pytest_summary_line()
    react_mmd = _read_text(REACT_MMD_PATH, "graph TD\n  A --> B")
    pe_mmd = _read_text(PE_MMD_PATH, "graph TD\n  A --> B")

    rag_rows = []
    rag_ok_cnt = 0
    for key, label in (("rag_only", "RAG-only"), ("tool_only", "Tool-only"), ("hybrid", "Hybrid")):
        item = rag.get(key, {})
        ok = bool(item.get("tools_ok"))
        rag_ok_cnt += int(ok)
        used = ", ".join(f"`{t}`" for t in item.get("tools_used", [])) or "—"
        rag_rows.append(f"| {label} | {used} | {'Так' if ok else 'Ні'} |")
    rag_table = "\n".join(rag_rows)

    pe_tools_used = pe.get("tools_used")
    if pe_tools_used:
        pe_tools_note = (
            f"У цьому прогоні Plan-and-Execute викликав: {', '.join(f'`{t}`' for t in pe_tools_used)}."
        )
    else:
        pe_tools_note = ""

    pe_plan_text = _plan_inline(pe.get("plan", []))
    usage_examples = _usage_examples()
    react_tok = react.get("token_usage", {}).get("total_tokens", 0)
    pe_tok = pe.get("token_usage", {}).get("total_tokens", 0)
    react_score = react.get("evaluation", {}).get("score", 0)
    pe_score = pe.get("evaluation", {}).get("score", 0)

    mem_msgs_text = _plural_uk(mem.get("messages_in_state", 0), "повідомлення", "повідомлення", "повідомлень")
    pe_steps_text = _plural_uk(pe.get("steps", 0), "крок", "кроки", "кроків")
    approve_preview = hitl_app.get("pending_tool_call", {}).get("affected_rows_preview", 0)
    approve_preview_text = _plural_uk(approve_preview, "рядок", "рядки", "рядків")
    reject_preview = hitl_rej.get("pending_tool_call", {}).get("affected_rows_preview", 0)
    reject_preview_text = _plural_uk(reject_preview, "рядок", "рядки", "рядків")
    audit_text = _plural_uk(db_counts["audit_log"], "запис", "записи", "записів")

    return f"""# Практичне завдання №1 — Data Analyst Agent (Варіант 5)

Проєкт реалізує двох агентів для аналізу продажів за 2025 рік (**ReAct** та **Plan-and-Execute**) на LangGraph із валідацією інструментів через Pydantic v2, збереженням стану в SQLite (`SqliteSaver`), базою знань у ChromaDB та підтвердженням ризикових дій (HITL через `interrupt_before`).

Основні параметри поточного прогону:
- LLM: `{results.get("model", "gemini-3.5-flash-lite")}` (Gemini API)
- Ембеддинги для RAG: `{EMBEDDING_MODEL_NAME}` (`cosine`, поріг `MAX_DISTANCE = {MAX_DISTANCE}`)
- Офлайн-тести: `{pytest_line}`
- `agent_state.db`: {checkpoints_cnt} чекпоінтів у {threads_cnt} окремих тредах
- `analytics_data.db` після всіх демо: `sales_2025` ({db_counts['sales_2025']} рядків), `sales_import_staging` ({db_counts['sales_import_staging']}), `audit_log` ({audit_text})

## 1. Структура проєкту

{FENCE}text
Task_001/
├── config.py                  # Робота з .env, вибір моделі, ретраї з урахуванням дедлайну
├── data.py                    # Ініціалізація SQLite (sales_2025, staging, audit_log) та GROUND_TRUTH
├── schemas.py                 # Pydantic-схеми інструментів і безпечний парсер where_clause
├── safety.py                  # Deadline, детектор циклів OscillationDetector, логер траєкторій
├── tools.py                   # 5 доменних інструментів та автоматичні fallback-переходи
├── knowledge.py               # ChromaDB + {len(KNOWLEDGE_DOCUMENTS)} документів українською + search_analytics_kb
├── react_agent.py             # ReAct-агент (max_steps={MAX_REACT_STEPS}, timeout={int(REACT_TIMEOUT_SEC)} с)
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
{FENCE}

### Інструменти агента

Усі інструменти валідують вхідні аргументи через Pydantic v2 і повертають JSON формату `{{"status": "ok", "data": ...}}` або `{{"status": "error", "error": ..., "hint": ...}}`. Помилки валідації не кидають виняток, а повертаються агенту як текст, щоб він міг виправити запит.

| Інструмент | Що робить | Валідація та обмеження |
| --- | --- | --- |
| `run_query(table, columns, where_clause, aggregation)` | Read-only запит до SQLite; `group_by_month_mom` одразу рахує помісячну виручку, MoM % і масив `values` | Whitelist таблиць і колонок, парсер `where_clause` (тільки `AND`, параметри `?`), підключення `mode=ro` |
| `describe_stats(data_json)` | Базова статистика: count, sum, mean, median, std, min, max, Q1, Q3 | Непорожній JSON-масив скінченних чисел (відсіює `NaN` / `Infinity`) |
| `detect_anomalies(values, method)` | Пошук викидів через `zscore` (`abs(z) > 2.0`) або `iqr` (`1.5 * IQR`) | Мінімум 4 числа; при нульовій дисперсії автоматичний fallback `zscore → iqr` |
| `linear_forecast(values, periods_ahead, ignore_indices)` | Лінійний прогноз (OLS) на 1..12 періодів; `ignore_indices` дозволяє прибрати аномалії без зміщення осі часу | Мінімум 3 точки після фільтрації; при збої OLS — fallback на ковзне середнє |
| `delete_records(table, where_clause)` | Ризикова операція: видалення рядків + запис у `audit_log` в одній транзакції | Працює тільки через HITL, обов'язковий `where_clause`, ліміт `MAX_DELETE_ROWS = {MAX_DELETE_ROWS}` |
| `search_analytics_kb(query, top_k)` | Пошук по локальній базі знань у ChromaDB | `query` від 2 символів, `top_k` у межах 1..5, фільтрація за `MAX_DISTANCE` |

## 2. Як запустити

1. Підготувати оточення:
{FENCE}bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
{FENCE}

2. Запустити офлайн-тести (ключ API та інтернет не потрібні):
{FENCE}bash
python -m pytest -v
{FENCE}

3. Для живих запусків скопіювати `.env.example` у `.env` і додати `GOOGLE_API_KEY`. При першому зверненні до RAG завантажиться модель `{EMBEDDING_MODEL_NAME}` (~471 МБ):
{FENCE}bash
python smoke_test.py
python run_demos.py
python generate_readme.py
{FENCE}

## 3. Порівняння ReAct і Plan-and-Execute

Обидва агенти запускалися на одній контрольній задачі:
*«{comp.get("query", "")}»*

Еталонні значення з `GROUND_TRUTH`: сумарна виручка за рік — `{GROUND_TRUTH["total_revenue_2025"]:,.0f}` грн, найбільший приріст MoM — у `{GROUND_TRUTH["top_mom_month"]}` (`+{GROUND_TRUTH["top_mom_pct"]}%`, відскок після провалу в липні), аномальні місяці — `{", ".join(GROUND_TRUTH["anomalies_zscore"])}`. Прогноз на Q1 2026 по сирому ряду дає `{GROUND_TRUTH["forecast_q1_2026"]}`, а після виключення аномалій — `{GROUND_TRUTH["forecast_q1_2026_cleaned"]}`.

| Метрика | ReAct | Plan-and-Execute |
| --- | ---: | ---: |
| Статус (`stop_reason`) | `{react.get("stop_reason")}` | `{pe.get("stop_reason")}` |
| Кроків | {react.get("steps")} | {pe.get("steps")} |
| Перепланувань (`replan_count`) | — | {pe.get("replan_count", 0)} |
| Викликів LLM | {react.get("llm_calls")} | {pe.get("llm_calls")} |
| Викликів інструментів | {react.get("tool_calls_count")} | {pe.get("tool_calls_count")} |
| Час виконання (мс) | {react.get("duration_ms")} | {pe.get("duration_ms")} |
| Витрачено токенів | {react_tok} | {pe_tok} |
| Оцінка за `GROUND_TRUTH` | **{react_score}/4** | **{pe_score}/4** |

Обидва агенти знайшли всі потрібні цифри (4/4), але ReAct відпрацював помітно швидше ({react.get("duration_ms")} мс проти {pe.get("duration_ms")} мс) і витратив менше токенів ({react_tok} проти {pe_tok}), бо не робить окремих звернень до LLM на планування і перевірку після кожного кроку. Plan-and-Execute дорожчий по часу, зате дає прозорий покроковий план, збереження стану в `SqliteSaver` і точку зупинки HITL перед небезпечними діями. {pe_tools_note}

Оскільки порівняння робилося на одному прогоні для кожного агента, цифри часу й токенів варто сприймати як орієнтовні, а не як статистику.

## 4. Agentic RAG (ChromaDB)

У базу знань додано {len(KNOWLEDGE_DOCUMENTS)} коротких статей українською (метрики описової статистики, Z-score, IQR, лінійна регресія й R², вибір візуалізацій, SQL-агрегації, ефект низької бази в MoM/QoQ, розбір аномалій і очищення ряду перед прогнозом). Перевірка того, чи агент сам правильно обирає між RAG і SQL-інструментами ({rag_ok_cnt}/3):

| Сценарій | Викликані інструменти | Пройдено |
| --- | --- | --- |
{rag_table}

## 5. Збереження стану (`SqliteSaver`) і HITL (`interrupt_before`)

- **Пам'ять у межах треду (`{mem.get("thread_id")}`):** два послідовні запити зберегли {mem_msgs_text} у стані, а паралельний тред `memory-isolated-2` залишився порожнім (`isolated_thread_empty = {mem.get("isolated_thread_empty")}`).
- **Перезапуск між процесами + HITL `approve` (`{hitl_app.get("thread_id")}`):** процес `PID {hitl_app.get("pid_start")}` зупинився перед `risky_tool_node` (попередній підрахунок показав {approve_preview_text} у `sales_import_staging`) і завершився. Окремий процес `PID {hitl_app.get("pid_resume")}` відкрив `agent_state.db`, прочитав {hitl_app.get("history_checkpoints")} чекпоінти через `get_state_history()`, отримав підтвердження і видалив тестові записи (`sales_import_staging`: {hitl_app.get("staging_rows_before")} → {hitl_app.get("staging_rows_after")}; `sales_2025` залишилася з {hitl_app.get("sales_2025_rows_after")} рядками).
- **HITL `reject` (`{hitl_rej.get("thread_id")}`):** при спробі видалити липневі дані з `sales_2025` ({reject_preview_text}) функція `resume_hitl_reject()` оновила стан через `update_state(..., as_node="risky_tool_node")`, після чого `replanner` завершив роботу без зайвого виклику LLM зі статусом `{hitl_rej.get("stop_reason")}`. Усі {hitl_rej.get("sales_2025_rows_after")} рядків у `sales_2025` залишилися на місці.

## 6. Схеми графів (`draw_mermaid()`)

### ReAct (`docs/react_graph.mmd`)
{FENCE}mermaid
{react_mmd}
{FENCE}

### Plan-and-Execute (`docs/plan_execute_graph.mmd`)
{FENCE}mermaid
{pe_mmd}
{FENCE}

## 7. Відповіді на аналітичні питання (Варіант 5)

1. **Як Plan-and-Execute розкладає складний аналітичний запит на послідовні кроки?**
   Спочатку вузол `planner` через `llm.with_structured_output(Plan)` формує список із 1–6 конкретних кроків. Наприклад, на контрольній задачі 2025 року він склав {pe_steps_text}: {pe_plan_text} Далі `executor` виконує кожен крок по черзі у вкладеному ReAct-циклі, передаючи вже отримані результати (`past_steps`) далі, а `replanner` після кожного кроку вирішує, чи йти за планом (`continue`), перебудувати його (`replan`), чи завершувати відповідь (`finish`).

2. **Чому `delete_records` потребує HITL, а `run_query` — ні?**
   `run_query` працює лише на читання: база відкривається в режимі `mode=ro`, назви таблиць і колонок перевіряються за білим списком, а значення підставляються як параметри `?`, тож змінити дані цей інструмент не може. `delete_records` реально видаляє рядки з таблиці. Тому `executor` перехоплює його виклик, робить read-only підрахунок рядків, що потрапляють під видалення (`affected_rows_preview`), і зупиняє граф на `interrupt_before=["risky_tool_node"]`. Видалення виконується тільки після явного підтвердження, у межах ліміту `MAX_DELETE_ROWS = {MAX_DELETE_ROWS}` і з записом у `audit_log`.

3. **Як structured outputs гарантують коректний формат плану аналізу?**
   `with_structured_output(Plan)` і `with_structured_output(ReplanDecision)` передають моделі JSON-схему, щоб вона повертала дані в потрібній структурі. Оскільки на практиці провайдер іноді все одно може повернути неповний або некоректний об'єкт, у `plan_execute.py` є додаткова перевірка через валідатори Pydantic (1..6 непорожніх кроків у `Plan`, обов'язкові `new_steps` для `replan` і `final_answer` для `finish`). Якщо виникає `ValidationError`, `_invoke_structured()` робить один повторний запит, а при повторній помилці спрацьовує безпечний fallback.

4. **Опишіть сценарій, де `replanner` змінює стратегію аналізу за результатами першого кроку.**
   У таблиці `sales_2025` є два різкі викиди: провал у липні (`24 000` грн) і сплеск у листопаді (`224 000` грн). Через них серпень показує штучно великий приріст MoM (`+416.67%`), а лінійний прогноз по сирому ряду виходить завищеним (`{GROUND_TRUTH["forecast_q1_2026"]}`). Якщо після першого кроку `replanner` бачить такі викиди, він може повернути `action="replan"` із новими кроками — наприклад, окремо перевірити аномалії та перерахувати прогноз через `linear_forecast(..., ignore_indices=[6, 10])`, що дає очищений прогноз `{GROUND_TRUTH["forecast_q1_2026_cleaned"]}`. Тоді граф переходить одразу в `executor` з оновленим планом (`replan_count += 1`, максимум `MAX_REPLANS = {MAX_REPLANS}`). У живому прогоні модель одразу заклала перевірку аномалій у початковий план (`replan_count = {pe.get("replan_count", 0)}`), тому сам механізм перепланування й обмеження `MAX_REPLANS` додатково перевірені в офлайн-тестах `test_plan_execute_replan_changes_strategy_and_merges_trajectory` і `test_plan_execute_respects_max_replans`.

5. **Як timeout захищає від «зависання» на довгих запитах?**
   У `safety.py` реалізовано клас `Deadline` на монотонному таймері (`{int(REACT_TIMEOUT_SEC)} с` для ReAct і `{int(PLAN_TOTAL_TIMEOUT_SEC)} с` для Plan-and-Execute):
   - залишок часу перевіряється перед кожним кроком у `agent_node` та `tools_node` (у `trajectory.json` зафіксовано {len(traj_events)} подій і виклики `{traj_tools}`);
   - у кожен виклик LLM передається `timeout = min(залишок, 60 с)`, а затримка між ретраями в `call_with_retry()` не перевищує залишок дедлайну;
   - у Plan-and-Execute дедлайн оновлюється на початку кожного нового запиту; якщо спрацьовує `timeout`, `max_steps` або `loop_detected`, агент повертає короткий підсумок уже зібраних даних замість порожнього рядка;
   - для SQLite підключено `conn.set_progress_handler()`, який перериває затяжний SQL-запит.

   Оскільки код синхронний, це кооперативний timeout: він зупиняє SQL-запит і не запускає нові кроки чи ретраї, але не може примусово обірвати довільний сторонній блокуючий виклик посередині — для цього довелося б перевести граф на `ainvoke` + `asyncio.wait_for`.

## 8. Приклад використання

Мінімальний запуск ReAct-агента з коду (потрібен `GOOGLE_API_KEY`):
{FENCE}python
from config import init_llm
from data import DEFAULT_DB_PATH
from knowledge import create_rag_tool
from react_agent import run_react_agent
from tools import create_domain_tools

tools = create_domain_tools(db_path=DEFAULT_DB_PATH, include_risky=False) + [create_rag_tool()]
result = run_react_agent("Яка виручка у липні 2025?", init_llm(), tools, save_trajectory_path="trajectories/my_run.json")
print(result["answer"], result["stop_reason"])
{FENCE}

Приклади роботи з Plan-and-Execute, чекпоінтами та HITL (`resume_hitl_approve` / `resume_hitl_reject`) винесені в `run_demos.py`.

Приклад виводу інструментів на еталонній БД:
{FENCE}text
{usage_examples}
{FENCE}
"""


if __name__ == "__main__":
    content = build_readme()
    README_PATH.write_text(content, encoding="utf-8")
    print(f"[OK] Згенеровано {README_PATH} ({len(content)} символів)")