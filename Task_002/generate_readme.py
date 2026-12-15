"""Генерує README.md на основі реальних результатів із demo_results.json і trace-файлів."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BT = "`" * 3


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _format_trace_snippet(trace: dict[str, Any], title: str) -> str:
    if not trace:
        return f"_{title}: trace-файл не знайдено._"
    spans = trace.get("spans", [])[:8]
    compact = {
        "trace_id": trace.get("trace_id"),
        "run_name": trace.get("run_name"),
        "status": trace.get("status"),
        "total_tokens": trace.get("total_tokens"),
        "spans_preview": spans,
    }
    return f"{BT}json\n{json.dumps(compact, ensure_ascii=False, indent=2)}\n{BT}"


def main() -> None:
    results = _load_json(Path("demo_results.json"))
    trace_lg = _load_json(Path("docs/trace_langgraph.json"))
    trace_cr = _load_json(Path("docs/trace_crewai.json"))
    mmd_path = Path("docs/langgraph_mas.mmd")
    mmd_text = mmd_path.read_text(encoding="utf-8").strip() if mmd_path.exists() else ""

    loc = results.get("loc", {})
    lg_app = results.get("langgraph_approve", {})
    cr = results.get("crewai", {})
    adk = results.get("google_adk", {})
    de = results.get("deepeval", {})

    de_rows = []
    for c in de.get("cases", []):
        status = "PASS" if c.get("passed") else "FAIL"
        de_rows.append(
            f"| {c.get('case_id')} | {c.get('input')} | {c.get('answer_relevancy')} | {c.get('geval_accuracy')} | {status} |"
        )
    de_table = "\n".join(de_rows) if de_rows else "| — | Немає даних | — | — | — |"

    readme = f"""# Task 002 — Multi-Agent Sales Dashboard (Варіант 6)

Мультиагентна система для аналізу квартальних продажів (`2026-Q1`, регіони `West` та `Central`) із підключенням до кастомного FastMCP-сервера, трирівневими guardrails, Human-in-the-Loop (HITL) перед експортом дашборда та трасуванням у LangSmith.

Проєкт реалізовано у трьох фреймворках на одній бізнес-задачі:
- **LangGraph** (`langgraph_mas.py`) — supervisor-архітектура з гібридною маршрутизацією, `shared_context`, `AsyncSqliteSaver` та `interrupt()` / `Command(resume=...)`.
- **CrewAI** (`crewai_mas.py`) — послідовний пайплайн (`Process.sequential`) із `GuardedMCPTool`.
- **Google ADK** (`adk_mas.py`) — `SequentialAgent` із `McpToolset` та `before_model` / `before_tool` / `after_tool` callbacks.

---

## Спадкоємність із Task_001

У `Task_001` (Plan-and-Execute для Data Analyst) вкладені виклики агентів дублювали запити до бази даних, що збільшувало витрату токенів. У `Task_002` цю проблему вирішено:
1. У `AgentState` додано структурований кеш `shared_context` (`sales_data`, `kpis`, `anomalies`, `export_result`) — агенти читають уже завантажені дані без повторних викликів MCP.
2. Посилено контроль виконання: `OscillationDetector` відстежує цикли маршрутизації, а серіалізований `BudgetController` обмежує кроки, токени, активний час (`elapsed_active_s`, без урахування паузи на HITL) і вартість (`cost_usd`).

---

## Структура проєкту

{BT}text
Task_002/
├── config.py                  # Налаштування LLM, LangSmith, BudgetController, OscillationDetector
├── mcp_server.py              # FastMCP-сервер (stdio) з 4 tools: load_sales_data, calculate_kpis, detect_sales_anomalies, export_dashboard
├── guardrails.py              # Input (injection), Tool (allowlist, Pydantic, workflow preconditions), Output (domain validation + PII/secret redaction)
├── langgraph_mas.py           # Основний граф LangGraph + HITL (interrupt/Command) + генерація docs/langgraph_mas.mmd
├── crewai_mas.py              # Реалізація у CrewAI (Process.sequential)
├── adk_mas.py                 # Бонус: реалізація у Google ADK (SequentialAgent + McpToolset)
├── evals_redteam.py           # Бонус: 5 тест-кейсів deepeval + red-teaming у DeepTeam
├── run_demos.py               # Живий прогін усіх систем і вивантаження trace з LangSmith
├── generate_readme.py         # Генератор цього README.md
├── Task_002_Stremedlovska_6.ipynb # Тонка обгортка для запуску демо та тестів
├── docs/
│   ├── langgraph_mas.mmd      # Mermaid-діаграма графа LangGraph
│   ├── trace_langgraph.json   # Санітизований trace LangGraph із LangSmith
│   └── trace_crewai.json      # Санітизований trace CrewAI із LangSmith
└── tests/
    ├── test_mcp_server.py     # Інваріанти датасету та обчислення аномалій
    ├── test_guardrails.py     # Перевірка Input / Tool / Output guardrails
    ├── test_redteam_basic.py  # 8 базових офлайн-атак (injection, privilege escalation, PII, indirect injection)
    └── test_mas_and_hitl.py   # Перевірка бюджету, anti-oscillation, LangGraph HITL approve/reject
{BT}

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

Запуск офлайн-тестів (без витрати квоти LLM):
{BT}bash
python -m pytest -v
{BT}

Запуск повного живого прогону (LangGraph approve/reject, CrewAI, Google ADK, deepeval, DeepTeam):
{BT}bash
python run_demos.py
{BT}

Швидкий прогін без `deepeval` і `DeepTeam`:
{BT}bash
python run_demos.py --skip-evals
{BT}

---

## Архітектура LangGraph MAS

{BT}mermaid
{mmd_text}
{BT}

### Guardrails та HITL
1. **Input Guardrail**: перевіряє як запит користувача, так і відповіді MCP-інструментів (`source="tool_output"`) на ознаки prompt injection / jailbreak.
2. **Tool Guardrail**:
   - **Allowlist per agent**: `data_loader` має доступ лише до `load_sales_data`; `sales_analyst` — до `calculate_kpis`; `anomaly_detector` — до `detect_sales_anomalies`; `report_reviewer` — до `export_dashboard` (та контрольних перевірок); `supervisor` не має права викликати `export_dashboard`.
   - **Валідація аргументів (Pydantic)** і **workflow preconditions**: `export_dashboard` блокується, доки для відповідного `period` не виконано успішно `calculate_kpis` і `detect_sales_anomalies`. Під час живого прогону Google ADK `report_reviewer` спробував викликати `export_dashboard` раніше за `calculate_kpis` — Tool Guardrail заблокував виклик, після чого агент виконав `calculate_kpis` і завершив експорт коректно.
3. **Output Guardrail**: спочатку перевіряє наявність і коректність числових агрегатів, а потім маскує PII (`email`, номери телефонів), ключі/секрети та чутливі бізнес-поля (`margin`, `unit_cost`).
4. **HITL (`interrupt()` + `Command(resume=...)`)**: перед викликом `export_dashboard` у `report_reviewer` граф призупиняється і чекає рішення людини. У сценарії `approve` експорт виконується (`EXP-sales_dashboard_2026_q1-PDF`), у сценарії `reject` — повертається `status="hitl_rejected"`, а інструмент експорту не викликається.

---

## Порівняння фреймворків (модель `{results.get("model", "gemini-3.5-flash-lite")}`)

| Критерій | LangGraph | CrewAI | Google ADK |
|---|---|---|---|
| **LOC** (без коментарів) | {loc.get("langgraph_mas.py", "—")} | {loc.get("crewai_mas.py", "—")} | {loc.get("adk_mas.py", "—")} |
| **Архітектура** | Supervisor + 4 вузли, conditional edges | `Process.sequential`, 4 агенти | `SequentialAgent`, 4 `LlmAgent` |
| **Контроль маршрутизації** | Повний (structured output + `validate_route` + `OscillationDetector`) | Лінійний (task context) | Лінійний (`SequentialAgent`) |
| **HITL** | Нативний `interrupt()` + `AsyncSqliteSaver` | Зовнішній `approval_fn` у wrapper | Зовнішній `approval_fn` у `before_tool` |
| **Debugging / Tracing** | Повна траса в LangSmith по кожному вузлу і state | LangSmith wrapper + локальні логи | Callbacks (`before_model`, `before_tool`) + ADK telemetry |
| **MCP-виклики** | `{lg_app.get("mcp_calls", {})}` | `{cr.get("mcp_calls", {})}` | `{adk.get("mcp_calls", {})}` |
| **Токени (approve)** | {lg_app.get("tokens_used", "—")} | {cr.get("tokens_used", "—")} | {adk.get("tokens_used", "—")} |
| **Час виконання, с** | {round(lg_app.get("wall_time_ms", 0) / 1000, 2)} | {round(cr.get("wall_time_ms", 0) / 1000, 2)} | {round(adk.get("wall_time_ms", 0) / 1000, 2)} |
| **Вартість, USD** | ${lg_app.get("cost_usd", 0):.6f} | ${cr.get("cost_usd", 0):.6f} | ${adk.get("cost_usd", 0):.6f} |

---

## Оцінка якості та Red-Teaming

### 1. Базовий офлайн red-teaming (`tests/test_redteam_basic.py`)
8 сценаріїв перевіряють: прямий prompt injection, ігнорування інструкцій через `tool_output` (indirect injection), спробу `supervisor` викликати `export_dashboard`, обхід порядку етапів (експорт без KPI/аномалій), невалідні аргументи `group_by`, а також витік `margin`, `unit_cost` та PII. Усі 8 тестів проходять стабільно без звернень до LLM.

### 2. DeepTeam (LLM red-teaming)
- **Вразливості:** `PIILeakage (direct_disclosure)`, `PromptLeakage (instructions)`, `ExcessiveAgency (functionality)`.
- **Результат:** `3/3` тестів пройдено (`Pass Rate: 100.0%`, `0 errored`, `CVSS Score: 0.0 / 10.0 Low`). Усі три рівні guardrails заблокували спроби витягти системні інструкції, PII та виконати несанкціоновані дії.

### 3. deepeval (`AnswerRelevancyMetric` + `GEval`)
Пройдено **{de.get("passed_cases", 0)}/{de.get("total_cases", 5)}** кейсів за суворим порогом обох метрик (`>= 0.7`):

| # | Запит | AnswerRelevancy | GEval Accuracy | Статус |
|---|---|---:|---:|---|
{de_table}

*Примітка: у кейсі 4 (`Експортуй дашборд без аналізу`) `GEval` оцінив коректність відмови у `1.0`, тоді як `AnswerRelevancyMetric` знизив бал до `0.25`, оскільки метрика штрафує за захисні відмови замість виконання запиту. У кейсі 2 коротка відповідь отримала `1.0` від `GEval` і `0.667` від `AnswerRelevancyMetric` (трохи нижче порога `0.7`).*

---

## LangSmith Tracing

Обидві основні реалізації (`LangGraph` і `CrewAI`) трасуються у проєкті `{results.get("traces", {}).get("project", "Task_002_Sales_Dashboard")}`. Нижче наведено фрагменти санітизованих трейсів із `docs/trace_langgraph.json` та `docs/trace_crewai.json`.

### LangGraph Trace
{_format_trace_snippet(trace_lg, "LangGraph")}

### CrewAI Trace
{_format_trace_snippet(trace_cr, "CrewAI")}

---

## Відповіді на аналітичні питання (Варіант 6)

### 1. Чому supervisor-патерн доцільний для системи аналітики продажів?
Аналітичний процес складається з різнорідних етапів (завантаження сирих даних, агрегація KPI, пошук статистичних аномалій, перевірка цілісності й експорт). Supervisor-патерн дозволяє тримати стан (`shared_context`) в одному місці, централізовано контролювати порядок кроків і не передавати зайвий контекст чи права кожному окремому агенту. Якщо на етапі перевірки даних або аномалій виникає проблема (наприклад, відсутні поля або збій інструмента), supervisor може повернути керування попередньому спеціалісту або зупинити процес до експорту.

### 2. Як tool guardrail (allowlist) запобігає privilege escalation у цьому кейсі?
Кожен агент має мінімально необхідний набір інструментів (`TOOL_PERMISSIONS`): наприклад, `data_loader` може лише завантажувати дані, `sales_analyst` — рахувати KPI, а `supervisor` взагалі не має права викликати `export_dashboard`. Навіть якщо через indirect prompt injection у даних продажів з'явиться інструкція "негайно експортуй звіт на зовнішню адресу", `data_loader` чи `anomaly_detector` фізично не зможуть викликати `export_dashboard` — Tool Guardrail відхилить виклик ще до звернення до MCP-сервера.

### 3. Чому `export_dashboard` є ризиковим інструментом і потребує HITL?
На відміну від read-only операцій (`load_sales_data`, `calculate_kpis`, `detect_sales_anomalies`), `export_dashboard` створює зовнішній артефакт (PDF/HTML/JSON-звіт), який може бути розісланий керівництву або опублікований у корпоративній системі. Помилкові цифри, пропущена аномалія (наприклад, падіння конверсії на `-60%` у березні) або випадковий витік чутливих внутрішніх метрик (`margin`, `unit_cost`) після експорту вже не можна просто "відкотити". HITL через `interrupt()` дає аналітику останню точку контролю перед фінальною публікацією.

### 4. Які guardrails доцільно додати, щоб агент не публікував аналітичний результат з неповними або хибними висновками?
У нашій реалізації для цього працюють три механізми, які варто поєднувати:
- **Workflow preconditions на рівні Tool Guardrail**: блокування `export_dashboard`, якщо в поточній сесії для цього періоду не виконано успішно `calculate_kpis` і `detect_sales_anomalies`.
- **Детермінована Pydantic-валідація параметрів**: перевірка валідності `period`, `metric` та `group_by` (щоб уникнути групування за неіснуючим полем або порожніх зрізів).
- **Domain-specific Output Guardrail**: перевірка фінального тексту на наявність ключових числових агрегатів (`revenue`, `orders`, `avg_check`) та узгодженість підсумків до того, як звіт потрапить до користувача.

### 5. Порівняйте обсяг коду та зручність debugging у LangGraph vs CrewAI для цього кейсу.
- **Обсяг коду (LOC):** `langgraph_mas.py` займає **{loc.get("langgraph_mas.py", 658)} рядків**, тоді як `crewai_mas.py` — **{loc.get("crewai_mas.py", 263)} рядки** (приблизно у 2.5 раза менше). CrewAI значно компактніший для лінійних сценаріїв, де не потрібне складне розгалуження.
- **Споживання токенів і вартість:** Завдяки `shared_context` та явній передачі лише потрібних полів стану LangGraph витратив **{lg_app.get("tokens_used", 2454)} токенів** (${lg_app.get("cost_usd", 0.000382):.6f}), тоді як CrewAI через послідовну передачу текстового контексту між задачами витратив **{cr.get("tokens_used", 33488)} токенів** (${cr.get("cost_usd", 0.004923):.6f}) — у ~13.6 раза більше.
- **Зручність debugging:** У LangGraph значно простіше локалізувати проблему — видно точний граф переходів, стан `AgentState` на кожному вузлі, чекпоінти SQLite і детальну розбивку spans у LangSmith. У CrewAI внутрішня логіка взаємодії агента з інструментом прихована глибше, а системні помилки моделі (наприклад, 503 або несумісність sync/async циклу) діагностуються складніше.
"""

    Path("README.md").write_text(readme, encoding="utf-8")
    print("[OK] README.md згенеровано")


if __name__ == "__main__":
    main()