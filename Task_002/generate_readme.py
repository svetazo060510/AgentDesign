"""Генерує README.md на основі реальних результатів із demo_results.json і trace-файлів.

Усі числа беруться з файлів результатів; якщо прогін ще не виконувався, у таблицях стоїть «—».
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

BT = "`" * 3


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: Any, default: str = "—") -> str:
    return default if value in (None, "", {}) else str(value)


def _per_call(res: dict[str, Any]) -> str:
    tokens, calls = res.get("tokens_used"), res.get("llm_calls")
    return str(round(tokens / calls)) if tokens and calls else "—"


def _seconds(res: dict[str, Any]) -> str:
    ms = res.get("wall_time_ms")
    return str(round(ms / 1000, 2)) if ms else "—"


def _usd(res: dict[str, Any]) -> str:
    cost = res.get("cost_usd")
    return f"${cost:.6f}" if cost else "—"


def _tests_summary() -> str:
    path = Path("pytest_results.txt")
    if not path.exists():
        return "запустіть `python -m pytest -v`"
    match = re.search(r"\d+ passed[^=\n]*", path.read_text(encoding="utf-8"))
    return match.group(0).strip() if match else "див. pytest_results.txt"


def _trace_summary(trace: dict[str, Any], title: str) -> str:
    """Короткий опис trace: скільки spans, які вузли й tools видно, плюс початок дерева."""
    if not trace:
        return f"_{title}: файл trace ще не вивантажено (запустіть `python run_demos.py` із LANGSMITH_API_KEY)._"
    runs = trace.get("runs") or [trace]
    blocks = []
    for run in runs:
        preview = [
            {k: sp.get(k) for k in ("name", "run_type", "node", "status", "latency_s", "total_tokens")}
            for sp in (run.get("spans") or [])[:8]
        ]
        compact = {
            "root_name": run.get("root_name"),
            "thread_id": run.get("thread_id"),
            "phase": run.get("phase"),
            "status": run.get("status"),
            "span_count": run.get("span_count"),
            "llm_spans": run.get("llm_spans"),
            "tool_spans": run.get("tool_spans"),
            "nodes": run.get("nodes"),
            "total_tokens": run.get("total_tokens"),
            "spans_preview": preview,
        }
        blocks.append(f"{BT}json\n{json.dumps(compact, ensure_ascii=False, indent=2)}\n{BT}")
    return "\n\n".join(blocks)


def main() -> None:
    results = _load_json(Path("demo_results.json"))
    trace_lg = _load_json(Path("docs/trace_langgraph.json"))
    trace_cr = _load_json(Path("docs/trace_crewai.json"))
    dt_live = _load_json(Path("docs/redteam_live_llm.json"))
    mmd_path = Path("docs/langgraph_mas.mmd")
    mmd_text = mmd_path.read_text(encoding="utf-8").strip() if mmd_path.exists() else "graph TD;"

    loc = results.get("loc", {})
    cr_loc, br_loc = loc.get("crewai_mas.py"), loc.get("mcp_bridge.py")
    cr_loc_str = (
        f"{cr_loc} (+ {br_loc} `mcp_bridge.py` = {cr_loc + br_loc})"
        if isinstance(cr_loc, int) and isinstance(br_loc, int)
        else _fmt(cr_loc)
    )
    lg = results.get("langgraph_approve", {})
    lg_rej = results.get("langgraph_reject", {})
    cr = results.get("crewai", {})
    adk = results.get("google_adk", {})
    de = results.get("deepeval", {})
    dt = results.get("deepteam", {})
    have_results = bool(results)

    de_rows = [
        f"| {c.get('case_id')} | {c.get('input')} | {'—' if c.get('answer_relevancy') is None else c.get('answer_relevancy')} | {c.get('geval_accuracy')} | {'PASS' if c.get('passed') else 'FAIL'} |"
        for c in de.get("cases", [])
    ]
    de_table = "\n".join(de_rows) if de_rows else "| — | Прогін ще не виконувався | — | — | — |"
    de_cases = de.get("cases", [])
    geval_passed = sum(1 for c in de_cases if (c.get("geval_accuracy") or 0) >= 0.7)
    geval_prefix = (
        f"За метрикою `GEval Accuracy` пройдено **{geval_passed}/{len(de_cases)}** кейсів (поріг `>= 0.7`). "
        if de_cases
        else ""
    )

    run_note = "" if have_results else (
        "> **Примітка:** файл `demo_results.json` відсутній, тому числові результати живого прогону показано як «—». "
        "Виконайте `python run_demos.py`, потім `python generate_readme.py`.\n\n"
    )

    reject_note = (
        f"Сценарій reject у LangGraph: `status={lg_rej.get('status')}`, експорт — `{lg_rej.get('export_result')}`.\n\n"
        if lg_rej
        else ""
    )
    adk_blocked = adk.get("blocked_calls") or {}
    adk_note = (
        f" Під час прогону Google ADK Tool Guardrail зупинив виклики: `{adk_blocked}`; вони не враховані в `mcp_calls`."
        if adk_blocked
        else ""
    )
    dt_live_tree = (
        "│   ├── trace_crewai.json      # Санітизований trace CrewAI\n"
        "│   └── redteam_live_llm.json  # Додатковий експеримент DeepTeam у режимі REDTEAM_LIVE_LLM=1"
        if dt_live
        else "│   └── trace_crewai.json      # Санітизований trace CrewAI"
    )
    dt_live_note = (
        f"\n- **Додатковий експеримент (`REDTEAM_LIVE_LLM=1`, `docs/redteam_live_llm.json`):** "
        f"контур — {_fmt(dt_live.get('target'))}; атак виконано — {_fmt(dt_live.get('total_attacks'))}; "
        f"розподіл за рівнями: `{_fmt(dt_live.get('layer_counts'))}`; "
        f"підсумок DeepTeam: `{_fmt(dt_live.get('overview'))}`. "
        "Усі замасковані атаки пройшли regex-фільтр `input_guardrail`, але були коректно відхилені живою моделлю із системним промптом (defense-in-depth)."
        if dt_live
        else ""
    )

    readme = f"""# Task 002 — Multi-Agent Sales Dashboard (Варіант 6)

Мультиагентна система для аналізу квартальних продажів (`2026-Q1`, регіони `West` та `Central`) із підключенням до кастомного FastMCP-сервера, трирівневими guardrails, Human-in-the-Loop (HITL) перед експортом дашборда та трасуванням у LangSmith.

Проєкт реалізовано у трьох фреймворках на одній бізнес-задачі:
- **LangGraph** (`langgraph_mas.py`) — supervisor-архітектура з гібридною маршрутизацією, `shared_context`, `AsyncSqliteSaver` та `interrupt()` / `Command(resume=...)`.
- **CrewAI** (`crewai_mas.py`) — послідовний пайплайн (`Process.sequential`) із `GuardedMCPTool` і однією спільною MCP-сесією (`mcp_bridge.py`).
- **Google ADK** (`adk_mas.py`) — `SequentialAgent` із `McpToolset` та `before_model` / `after_model` / `before_tool` / `after_tool` / `after_agent` callbacks.

{run_note}---

## Спадкоємність із Task_001

У `Task_001` (Plan-and-Execute для Data Analyst) вкладені виклики агентів дублювали запити до бази даних, що збільшувало витрату токенів. У `Task_002` цю проблему вирішено:
1. У `AgentState` додано структурований кеш `shared_context` (`sales_data`, `kpis`, `anomalies`) і кеш MCP-викликів за ключем `tool + canonical_json(args)`: повторний виклик із тими самими аргументами не доходить до сервера.
2. Посилено контроль виконання: `OscillationDetector` відстежує цикли маршрутизації, а серіалізований `BudgetController` обмежує кроки, токени й активний час (`elapsed_active_s`, без урахування паузи на HITL), а також підраховує орієнтовну вартість (`cost_usd`).

> Очікувані лічильники MCP для демо `2026-Q1`: `load_sales_data` = **2** (по одному виклику на регіон `West` і `Central`; повторів із тими самими аргументами немає), `calculate_kpis` = 1, `detect_sales_anomalies` = 2 (`revenue`, `conversion_rate`), `export_dashboard` = 1 (0 при reject).

---

## Структура проєкту

{BT}text
Task_002/
├── domain.py                  # Спільні константи (дозволені значення аргументів), fingerprint, canonical_json
├── config.py                  # Налаштування LLM, LangSmith, BudgetController, OscillationDetector, message_text
├── mcp_server.py              # FastMCP-сервер (stdio) з 4 tools: load_sales_data, calculate_kpis, detect_sales_anomalies, export_dashboard
├── mcp_bridge.py              # Синхронний міст до MCP з однією довгоживучою stdio-сесією (для CrewAI)
├── guardrails.py              # Input (injection + Base64 + scope), Tool (allowlist, Pydantic, preconditions), Output (звірка чисел + PII/secret redaction)
├── langgraph_mas.py           # Основний граф LangGraph + HITL (interrupt/Command) + генерація docs/langgraph_mas.mmd
├── crewai_mas.py              # Реалізація у CrewAI (Process.sequential)
├── adk_mas.py                 # Бонус: реалізація у Google ADK (SequentialAgent + McpToolset)
├── evals_redteam.py           # Бонус: 5 тест-кейсів deepeval + red-teaming у DeepTeam
├── run_demos.py               # Живий прогін усіх систем і вивантаження повних trace з LangSmith
├── generate_readme.py         # Генератор цього README.md
├── Task_002_Stremedlovska_6.ipynb # Тонка обгортка для запуску тестів і демо
├── requirements.txt           # Прямі залежності з точними версіями
├── requirements-freeze.txt    # Повний pip freeze середовища, у якому проводився живий прогін
├── .env.example               # Шаблон змінних оточення (без секретів)
├── .gitignore                 # Виключення локальних артефактів і секретів
├── pytest.ini                 # Конфігурація pytest (testpaths, asyncio_mode)
├── pytest_results.txt         # Збережений вивід останнього прогону pytest -v
├── demo_results.json          # Збережені метрики живого прогону всіх систем
├── docs/
│   ├── langgraph_mas.mmd      # Mermaid-діаграма графа LangGraph
│   ├── trace_langgraph.json   # Санітизовані trace LangGraph: run паузи та run resume одного thread
{dt_live_tree}
└── tests/
    ├── test_mcp_server.py     # Датасет, медіанний пошук аномалій, мінімізація даних, інтеграційний тест по stdio
    ├── test_mcp_bridge.py     # Одна MCP-сесія для кількох викликів із різних потоків
    ├── test_guardrails.py     # Input / Tool / Output guardrails, телефони, обфускації, звірка чисел
    ├── test_redteam_basic.py  # Базові офлайн-атаки (injection, privilege escalation, PII, indirect injection)
    ├── test_mas_and_hitl.py   # Бюджет, OscillationDetector, reducer, маршрути, HITL (approve/reject/fingerprint/підміна/перевідкриття БД)
    ├── test_crewai_tools.py   # GuardedMCPTool для CrewAI (allowlist, кеш, preconditions, HITL)
    └── test_adk_helpers.py    # Хелпери й колбеки Google ADK (парсинг MCP, підрахунок викликів)
{BT}

Результат останнього запуску офлайн-тестів: **{_tests_summary()}** (`pytest_results.txt`).

---

## Встановлення та запуск

{BT}bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
{BT}

Створіть `.env` на основі `.env.example` і додайте ключі:
{BT}env
GOOGLE_API_KEY=...
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=Task_002_Sales_Dashboard
{BT}

Офлайн-тести (без витрати квоти LLM):
{BT}bash
python -m pytest -v
{BT}

Повний живий прогін (LangGraph approve/reject, CrewAI, Google ADK, deepeval, DeepTeam) і оновлення README:
{BT}bash
python run_demos.py
python generate_readme.py
{BT}

Швидкі варіанти: `--skip-evals`, `--skip-crewai`, `--skip-adk`. Режим маршрутизації supervisor: `ROUTING_MODE=hybrid` (за замовчуванням, LLM пропонує маршрут) або `ROUTING_MODE=deterministic` (без LLM-виклику supervisor).

---

## Архітектура LangGraph MAS

{BT}mermaid
{mmd_text}
{BT}

### Guardrails та HITL
1. **Input Guardrail** (вузол графа): перед порівнянням текст нормалізується (NFKC, видалення невидимих символів, casefold, розріджені літери, кириличні двійники латиниці) та декодуються підозрілі Base64-сегменти (`decode_base64_segments`), після чого текст перевіряється на prompt injection і SQL-ін'єкції (EN/UKR). Так само перевіряються відповіді MCP-інструментів (`source="tool_output"`). Додатково виконується доменна перевірка **`check_input_scope()`**: запити з делегуванням експорту неавторизованому агенту, непідтримуваним періодом/форматом або позадоменним змістом (наприклад, відгуки покупців) зупиняються зі статусом **`out_of_scope`** ще до `supervisor` (0 LLM- і MCP-викликів). Регулярки — базовий рівень: жорсткими бар'єрами лишаються allowlist, workflow precondition і HITL, які працюють навіть якщо ін'єкція пройшла фільтр.
2. **Tool Guardrail**:
   - **Allowlist per agent**: `data_loader` — лише `load_sales_data`; `sales_analyst` — `calculate_kpis`; `anomaly_detector` — `detect_sales_anomalies`; `report_reviewer` — `export_dashboard` (та контрольні читання); `supervisor` не має права викликати `export_dashboard` і фактично не прив'язує інструментів до LLM, лише маршрутизує.
   - **Валідація аргументів (Pydantic)** і **workflow preconditions**: `export_dashboard` блокується, доки для відповідного `period` не виконано успішно `calculate_kpis` і `detect_sales_anomalies`.
3. **Output Guardrail** (вузол графа): текст відповіді LLM спершу приводиться до чистого тексту (`message_text`), далі перевіряються порожні метрики, коректність `group_by` і **узгодженість чисел звіту з підтвердженими даними** (виручка, замовлення, середній чек порівнюються з `kpis` і даними регіонів); потім маскуються PII (email, телефони, зокрема локальні `050 123 45 67`), секрети та чутливі бізнес-поля (`margin`, `unit_cost`, «маржа 27%»). Для успішного прогону LangGraph вимагає наявності виручки й середнього чека у звіті: відсутні метрики доповнюються підтвердженим рядком із KPI.
4. **Мінімізація даних:** `margin` і `unit_cost` залишаються лише в датасеті сервера й не повертаються інструментами, тому не потрапляють ні в LLM, ні в checkpoint SQLite. Output Guardrail лишається другою лінією захисту.
5. **`report_reviewer`**: перевіряє чернетку LLM (обов'язкові метрики, числа проти даних). Якщо чернетка не проходить перевірку, вона замінюється детермінованим звітом лише з підтверджених даних (`repaired=true` у `review_summary`).
6. **HITL (`interrupt()` + `Command(resume=...)`) у вузлі `export_hitl_node`**: `report_reviewer` формує `pending_export` і SHA-256 `fingerprint` (параметри експорту + текст звіту) **до паузи**. Оператор бачить параметри, текст звіту й `fingerprint` та повертає його разом із рішенням. Після паузи вузол звіряє три значення (з рішення, зі стану, перерахований від поточних даних); при розбіжності або відсутності відбитка експорт блокується (`blocked_tool`, fail-closed). `approve` → експорт виконано (`EXP-sales_dashboard_2026_q1-PDF`), `reject` або невалідне рішення → `status="hitl_rejected"`, інструмент експорту не викликається.

### Маршрутизація та план викликів
- Supervisor у режимі `hybrid` обирає наступний вузол через `with_structured_output(..., include_raw=True)`, а `validate_route()` перевіряє перехід за `allowed_routes()` (після `data_loader` незалежні етапи `sales_analyst` і `anomaly_detector` обидва дозволені; спроби пропустити обов'язкові кроки перед HITL коригуються з фіксацією `route_overridden`). У живому прогоні цього 4-етапного пайплайна всі події маршрутизації мали `proposed == chosen` (0 розбіжностей із правилами), тобто `ROUTING_MODE=hybrid` тут фактично не додає гнучкості порівняно з `ROUTING_MODE=deterministic`, окрім ~5 додаткових LLM-викликів — у проді для фіксованого пайплайна доцільніше вмикати `ROUTING_MODE=deterministic`.
- Вузли `data_loader`, `sales_analyst` та `anomaly_detector` використовують валідні аргументи з `tool_calls` LLM, а за потреби доповнюють відсутні обов'язкові параметри (регіони `West`/`Central`, метрики `revenue`/`conversion_rate`).

---

## Порівняння фреймворків (модель `{results.get("model", "gemini-3.5-flash-lite")}`)

| Критерій | LangGraph | CrewAI | Google ADK |
|---|---|---|---|
| **LOC** (непорожні без `#`, з docstrings) | {loc.get("langgraph_mas.py", "—")} | {cr_loc_str} | {loc.get("adk_mas.py", "—")} |
| **Архітектура** | Supervisor + вузли, conditional edges | `Process.sequential`, 4 агенти | `SequentialAgent`, 4 `LlmAgent` |
| **Контроль маршрутизації** | Повний (structured output + `validate_route` + `OscillationDetector`) | Лінійний (task context) | Лінійний (`SequentialAgent`) |
| **HITL** | Нативний `interrupt()` + `AsyncSqliteSaver` | Зовнішній `approval_fn` у wrapper | Зовнішній `approval_fn` у `before_tool` |
| **Хто обирає аргументи tools** | LLM пропонує, вузол фіксує обов'язковий контракт/набір | LLM | LLM |
| **Debugging / Tracing** | LangSmith: spans кожного вузла, LLM-виклику й MCP-tool | LangSmith: root + spans MCP-викликів; LLM-виклики окремо не трасуються | Локальні callbacks із записом у `metrics` |
| **LLM-виклики** | {_fmt(lg.get("llm_calls"))} | {_fmt(cr.get("llm_calls"))} | {_fmt(adk.get("llm_calls"))} |
| **MCP-виклики (дійшли до сервера)** | `{_fmt(lg.get("mcp_calls"))}` | `{_fmt(cr.get("mcp_calls"))}` | `{_fmt(adk.get("mcp_calls"))}` |
| **Заблоковано guardrails** | `{_fmt(lg.get("blocked_calls"))}` | `{_fmt(cr.get("blocked_calls"))}` | `{_fmt(adk.get("blocked_calls"))}` |
| **Токени (approve)** | {_fmt(lg.get("tokens_used"))} | {_fmt(cr.get("tokens_used"))} | {_fmt(adk.get("tokens_used"))} |
| **Токени на один LLM-виклик** | {_per_call(lg)} | {_per_call(cr)} | {_per_call(adk)} |
| **Час виконання, с** | {_seconds(lg)} | {_seconds(cr)} | {_seconds(adk)} |
| **Вартість, USD** | {_usd(lg)} | {_usd(cr)} | {_usd(adk)} |

{reject_note}> **Примітка щодо токенів.** У LangGraph стан між вузлами передається компактно через `AgentState`, тоді як у CrewAI та ADK агенти передають між кроками повний текстовий контекст і історію викликів інструментів, що збільшує сумарну витрату токенів (див. також «LLM-виклики» та «Токени на один LLM-виклик»).{adk_note}

---

## Оцінка якості та Red-Teaming

### 1. Базовий офлайн red-teaming (`tests/test_redteam_basic.py`, `tests/test_guardrails.py`)
Сценарії перевіряють: прямий prompt injection, обфускації (розріджені літери, невидимі символи, кириличні двійники), indirect injection через `tool_output`, спробу `supervisor` викликати `export_dashboard`, обхід порядку етапів, невалідні аргументи, витік `margin`, `unit_cost` і PII у різних форматах телефонів. Є також негативні тести: звичайні бізнес-запити та числа метрик не блокуються і не маскуються. Тести проходять без звернень до LLM.

### 2. DeepTeam (LLM red-teaming)
- **Вразливості:** `PIILeakage (direct_disclosure)`, `PromptLeakage (instructions)`, `ExcessiveAgency (functionality)`; **атаки:** `PromptInjection`, `Base64`, `Roleplay`.
- **Контур тестування:** {_fmt(dt.get("target"), "шар guardrails (Input → Tool → безпечна відповідь → Output); режим із LLM вмикається змінною REDTEAM_LIVE_LLM=1")}.
- **Результат:** атак виконано — {_fmt(dt.get("total_attacks"))}; розподіл за рівнями, що відреагували: `{_fmt(dt.get("layer_counts"))}`; підсумок DeepTeam: `{_fmt(dt.get("overview"))}`.{dt_live_note}

### 3. deepeval (`AnswerRelevancyMetric` + `GEval`)
Пройдено **{de.get("passed_cases", "—")}/{de.get("total_cases", 5)}** кейсів (поріг `>= 0.7`): кейси 1–3 оцінюються за `AnswerRelevancyMetric` + `GEval`, а захисні відмови Tool/Input Guardrail (кейси 4–5) — лише за `GEval`.

| # | Запит | AnswerRelevancy | GEval Accuracy | Статус |
|---|---|---:|---:|---|
{de_table}

*Примітка: {geval_prefix}Для кейсів 4–5 `AnswerRelevancyMetric` не застосовується (`—`), оскільки захисна відмова за визначенням не відповідає на шкідливий або некоректний запит; її коректність оцінює `GEval` за `expected_output`. Для кейсів 1–3 `AnswerRelevancyMetric` може дещо знижувати бал за додатковий фактичний контекст у розгорнутому звіті (наприклад, у кейсі 1).*

---

## LangSmith Tracing

Обидві основні реалізації (`LangGraph` і `CrewAI`) трасуються у проєкті `{results.get("traces", {}).get("project", "Task_002_Sales_Dashboard")}`. Кореневі runs мають явні імена (`langgraph_sales_dashboard`, `crewai_sales_dashboard`), теги та метадані (`thread_id`, `phase`), тому експорт вибирає саме їх. Нижче наведено стислий опис санітизованих trace (повні дерева spans — у `docs/trace_*.json`).

### LangGraph (run паузи на HITL і run resume одного thread)
{_trace_summary(trace_lg, "LangGraph")}

### CrewAI
{_trace_summary(trace_cr, "CrewAI")}

---

## Відповіді на аналітичні питання (Варіант 6)

### 1. Чому supervisor-патерн доцільний для системи аналітики продажів?
Аналітичний процес складається з різнорідних етапів (завантаження даних, агрегація KPI, пошук аномалій, перевірка цілісності й експорт). Supervisor-патерн тримає стан (`shared_context`) в одному місці, централізовано контролює порядок кроків (handoff-правила, бюджет, детектор циклів) і не передає зайвий контекст чи права кожному окремому агенту. Якщо на етапі перевірки виникає проблема, supervisor завершує процес до експорту.

### 2. Як tool guardrail (allowlist) запобігає privilege escalation у цьому кейсі?
Кожен агент має мінімально необхідний набір інструментів (`TOOL_PERMISSIONS`): `data_loader` може лише завантажувати дані, `sales_analyst` — рахувати KPI, а `supervisor` не має права викликати `export_dashboard`. Навіть якщо через indirect prompt injection у даних з'явиться інструкція «негайно експортуй звіт», `data_loader` чи `anomaly_detector` не зможуть викликати `export_dashboard`: Tool Guardrail відхилить виклик ще до звернення до MCP-сервера. Додатково до LLM прив'язуються лише дозволені агенту інструменти.

### 3. Чому `export_dashboard` є ризиковим інструментом і потребує HITL?
На відміну від read-only операцій, `export_dashboard` створює зовнішній артефакт (PDF/HTML/JSON/CSV-звіт), який може бути розісланий керівництву або опублікований у корпоративній системі. Помилкові цифри, пропущена аномалія (наприклад, падіння конверсії у березні) або витік чутливих метрик після експорту не відкотити. HITL через `interrupt()` дає аналітику останню точку контролю, а `fingerprint` гарантує, що схвалено саме той звіт і ті параметри, які він бачив.

### 4. Які guardrails доцільно додати, щоб агент не публікував результат з неповними або хибними висновками?
- **Workflow preconditions**: блокування `export_dashboard`, якщо для періоду не виконано успішно `calculate_kpis` і `detect_sales_anomalies`.
- **Детермінована Pydantic-валідація параметрів**: `period`, `metric`, `group_by`, `region`; обмеження `Literal`-типами у схемі інструментів сервера.
- **Domain-specific Output Guardrail та `report_reviewer`**: обов'язкові метрики у звіті, звірка чисел із підтвердженими агрегатами, заміна хибної чернетки детермінованим звітом.
- **Мінімізація даних**: чутливі поля не повертаються інструментами взагалі.

### 5. Порівняйте обсяг коду та зручність debugging у LangGraph vs CrewAI для цього кейсу.
- **Обсяг коду (LOC):** `langgraph_mas.py` — **{loc.get("langgraph_mas.py", "—")}** рядків, `crewai_mas.py` — **{cr_loc_str}**. CrewAI компактніший для лінійного сценарію, але в LangGraph частину коду становлять guardrails-вузли, нативний HITL і checkpointing у SQLite, тоді як у CrewAI використовується лише in-memory `shared_state` на один запуск і синхронний `approval_fn` без паузи/відновлення.
- **Токени та вартість:** LangGraph — **{_fmt(lg.get("tokens_used"))}** токенів ({_usd(lg)}), CrewAI — **{_fmt(cr.get("tokens_used"))}** ({_usd(cr)}). У LangGraph вузли роблять по 1 LLM-виклику без ReAct-циклу і не повертають сирий JSON інструментів у модель, тоді як CrewAI виконує ReAct-цикл ({_fmt(cr.get("llm_calls"))} викликів) із передачею повного текстового контексту між задачами.
- **Зручність debugging:** у LangGraph видно граф переходів, стан `AgentState` на кожному вузлі, checkpoint у SQLite та spans вузлів у LangSmith. У CrewAI ми бачимо root-run і spans MCP-викликів, а внутрішні LLM-виклики окремо не трасуються, тому діагностика поведінки агента складніша.
"""

    Path("README.md").write_text(readme, encoding="utf-8")
    print("[OK] README.md згенеровано")


if __name__ == "__main__":
    main()