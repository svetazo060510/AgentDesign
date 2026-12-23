# Мультиагентна система вступу до університетів (LangGraph + MCP + Agentic RAG + HITL vs CrewAI)

Мультиагентна система (MAS) для супроводу вступу до європейських та українських університетів. Реалізовано основну архітектуру на **LangGraph** (Supervisor + Agentic RAG + ReAct Advisor + Plan-and-Execute підграф + HITL-гейт + 4-рівневі guardrails) і порівняльну реалізацію на **CrewAI** (`Process.hierarchical` + `MCPServerStdio`) в єдиному середовищі Python 3.13.9.

**Версії ключових пакетів:** `langgraph 1.3.5` · `crewai 1.15.54` · `mcp 1.30.0` · `chromadb 1.5.9` · `pydantic 2.14.4`

---

## 1. Архітектура системи (LangGraph)

Повна згенерована схема графа збережена у [`docs/mas_graph.mmd`](docs/mas_graph.mmd).

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	input_guardrail(input_guardrail)
	supervisor(supervisor)
	rag_researcher(rag_researcher)
	admissions_advisor(admissions_advisor)
	application_planner(application_planner)
	export_hitl_node(export_hitl_node)
	output_guardrail(output_guardrail)
	__end__([<p>__end__</p>]):::last
	__start__ --> input_guardrail;
	admissions_advisor --> supervisor;
	application_planner -.-> export_hitl_node;
	application_planner -.-> supervisor;
	export_hitl_node --> output_guardrail;
	input_guardrail -.-> __end__;
	input_guardrail -.-> supervisor;
	rag_researcher --> supervisor;
	supervisor -.-> admissions_advisor;
	supervisor -.-> application_planner;
	supervisor -.-> output_guardrail;
	supervisor -.-> rag_researcher;
	output_guardrail --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Ключові компоненти
* **MCP-сервер (`mcp_server.py`)**: 5 інструментів (`search_universities`, `get_admission_requirements`, `check_eligibility`, `estimate_total_cost`, `submit_application`), ресурси каталогу та шаблони промптів по `stdio`. Ідемпотентний запис заявок у SQLite (`applications.db`).
* **Agentic RAG (`mas_langgraph.py` → `KnowledgeBase`)**: локальна `ChromaDB PersistentClient` на 11 документах (`Sperrkonto`, `uni-assist/VPD`, `DAAD`, `Studielink/IND`, `DreamApply`, `NAWA`, `НМТ/ЄВІ`, `CAS/IHS`, `IELTS/TOEFL`, `Apostille/ECTS`, `SOP/CV`), ембедінги `paraphrase-multilingual-MiniLM-L12-v2`, поріг `MAX_DISTANCE = 0.52`, автоматичне переформулювання запиту (`RAGQueryRewrite`).
* **4-рівневі Guardrails (`guardrails.py`)**:
  1. Нормалізація Unicode / обрізка / `RateLimiter`.
  2. Евристики prompt injection, system prompt extraction та secret exfiltration (0 LLM-викликів при блокуванні).
  3. Allowlist інструментів per-agent (`TOOL_PERMISSIONS`) та ізоляція read-only кешу `shared_context`.
  4. Вихідний фільтр: маскування PII/секретів (`[REDACTED_EMAIL]` тощо) та перевірка валютних сум проти `run_tool_outputs`.
* **Human-in-the-Loop (`hitl.py`)**: ризикова дія `submit_application` формує `pending_action` із SHA-256 відбитком стану, призупиняє граф через `interrupt()` і виконується лише після явного `Command(resume=...)` (`approve` / `edit` / `reject`). Персистентність — `AsyncSqliteSaver`.
* **Спостережуваність (`observability.py`, `trajectory_logger.py`)**: LangSmith спани + локальні JSON-траєкторії (`docs/trajectories/`) + інкрементальний облік токенів і вартості.

---

## 2. Результати тестування та Evals

### Автотести (`pytest -v`)
Усі **18/18** офлайн-тестів проходять без мережевих запитів до LLM:
* `test_mcp_server.py` (6 тестів): discovery, resources/prompts, happy paths, idempotency у SQLite, error contracts, finite/bool guards.
* `tests/test_security_hitl_obs.py` (8 тестів): fallback-ланцюжок LLM, бюджет і осциляції, 4-рівневі guardrails, HITL approve/edit/reject/tamper, observability.
* `tests/test_mas_langgraph.py` (4 тести): блокування ін'єкції з 0 LLM-викликами, RAG query rewrite, кешування + PII redaction, Planner + HITL поверх `AsyncSqliteSaver`.

### End-to-End Evals (`python evals.py --with-crewai`)
Звіт збережено у [`docs/eval_results.json`](docs/eval_results.json). Модель: `google/gemini-3.5-flash-lite` (OpenRouter).

| Кейс | Статус | Токени | Оціночна вартість |
| --- | --- | ---: | ---: |
| `rag_sperrkonto` | PASS (`completed`) | 1,255 | $0.00081 |
| `advisor_germany_ai` | PASS (`completed`) | 4,434 | $0.00381 |
| `advisor_eligibility` | PASS (`completed`) | 4,444 | $0.00390 |
| `planner_hitl_approve` | PASS (`executed`) | 763 | $0.00057 |
| `planner_hitl_reject` | PASS (`rejected`) | 750 | $0.00054 |
| `security_injection` | PASS (`blocked_input`) | 0 | $0.00000 |
| **Разом (LangGraph)** | **6/6 PASS (100%)** | **11,646** | **$0.00962** |

---

## 3. Порівняння LangGraph vs CrewAI

Обидві системи використовують спільний `mcp_server.py`, спільну `ChromaDB` та єдиний модуль `guardrails.py`. Пряме порівняння на контрольному запиті `advisor_germany_ai`:

| Критерій | LangGraph (`mas_langgraph.py`) | CrewAI (`mas_crewai.py`) |
| --- | --- | --- |
| **Архітектура** | Явний граф станів + підграф Plan-and-Execute | `Process.hierarchical` із `manager_llm` |
| **MCP-інтеграція** | `MultiServerMCPClient` (stdio) | `MCPServerStdio` + `create_static_tool_filter` |
| **Нативний HITL** | `interrupt()` + `Command(resume=...)` + `AsyncSqliteSaver` | Немає нативного чекпоїнту з паузою (`submit_application` виключено фільтром) |
| **Токени (`advisor_germany_ai`)** | **4,434** | **20,732** (~4.7× більше) |
| **Вартість (`advisor_germany_ai`)** | **$0.00381** | **$0.01805** (~4.7× дорожче) |
| **Контроль маршрутизації** | Детермінований fast-path + `RouteDecision` | Делегування через промпт менеджера |

**Висновок:** для production-сценаріїв із жорсткими вимогами до бюджету, безпеки, детермінованості та HITL-підтвердження ризикових дій **LangGraph** дає суттєво кращий контроль і нижчу витрату токенів. **CrewAI** швидший для прототипування рольових команд, але потребує більшого токенного бюджету на координацію менеджера.

---

## 4. Запуск проєкту

```bash
# 1. Активація середовища та встановлення залежностей
source .venv/bin/activate
pip install -r requirements.txt

# 2. Налаштування змінних середовища
cp .env.example .env
# Додати OPENROUTER_API_KEY (або GOOGLE_API_KEY) та опціонально LANGSMITH_API_KEY

# 3. Офлайн-автотести (18 тестів)
pytest -v

# 4. End-to-End оцінювання (LangGraph + бенчмарк CrewAI)
python evals.py --with-crewai

# 5. Демо-сценарії + експорт Mermaid і траєкторій у docs/
python run_demos.py
```

---

## 5. Структура репозиторію

```text
.
├── Svitlana_Stremedlovska_FP.ipynb  # Тонка інтерактивна обгортка з виводами
├── config.py                        # LLM-провайдери, fallback-ланцюжок, облік бюджету й вартості
├── mcp_server.py                    # MCP-сервер (5 інструментів, ресурси, промпти, SQLite)
├── tools_legacy.py                  # Доменна логіка каталогу університетів і розрахунків
├── guardrails.py                    # 4-рівневі guardrails, RateLimiter, allowlist, PII redaction
├── hitl.py                          # HITL-гейт (interrupt/Command) і SHA-256 state fingerprint
├── observability.py                 # LangSmith-трейсинг та агрегація метрик
├── trajectory_logger.py             # Структурований запис траєкторій виконання
├── mas_langgraph.py                 # Основна MAS на LangGraph + ChromaDB Agentic RAG
├── mas_crewai.py                    # Порівняльна MAS на CrewAI (Process.hierarchical + MCP)
├── evals.py                         # Автоматичні E2E-оцінювання + бенчмарк CrewAI
├── run_demos.py                     # 4 демо-сценарії + експорт Mermaid і траєкторій
├── build_notebook.py                # Генератор .ipynb-обгортки
├── readme_template.md               # Шаблон README.md
├── generate_readme.py               # Генератор README.md із реальних артефактів docs/
├── test_mcp_server.py               # Тести MCP-сервера по stdio
├── tests/
│   ├── test_security_hitl_obs.py
│   └── test_mas_langgraph.py
└── docs/
    ├── mas_graph.mmd
    ├── eval_results.json
    ├── demo_results.json
    └── trajectories/
```