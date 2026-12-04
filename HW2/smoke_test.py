"""5-етапний smoke-test (SqliteSaver, ChromaDB, interrupt, Plan, ReplanDecision)."""

import sqlite3
import tempfile
from pathlib import Path
from typing import Literal, Optional

import chromadb
from chromadb.config import Settings
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from config import init_llm, safe_structured_invoke


class SmokePlan(BaseModel):
    """Тестова схема Plan для перевірки structured output."""

    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(description="Список із 2-3 конкретних кроків")


class SmokeReplanDecision(BaseModel):
    """Тестова схема ReplanDecision (з Optional та Literal — найкрихкіша для Gemini)."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=наступний крок, replan=змінити план, finish=завершити"
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Оновлені кроки (тільки якщо action='replan')",
    )
    reasoning: str = Field(description="Коротке пояснення рішення")
    final_answer: Optional[str] = Field(
        default=None,
        description="Фінальна відповідь (тільки якщо action='finish')",
    )


def main() -> None:
    # TemporaryDirectory створює тимчасову папку й сама видаляє її після завершення блоку with
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 1. SqliteSaver із файлом
        db_file = tmp_path / "smoke.db"
        conn = sqlite3.connect(str(db_file), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        conn.close()
        assert db_file.exists(), "Файл smoke.db не створено!"
        print("1) SqliteSaver (файл): OK")

        # 2. ChromaDB PersistentClient
        chroma_dir = tmp_path / "chroma_smoke"
        client = chromadb.PersistentClient(
            path=str(chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        col = client.get_or_create_collection("smoke_col", metadata={"hnsw:space": "cosine"})
        col.upsert(
            documents=[
                "Для студентської візи до Німеччини потрібен блокований рахунок Sperrkonto.",
                "ChromaDB — це векторна база даних для семантичного пошуку.",
            ],
            ids=["d1", "d2"],
        )
        q = col.query(query_texts=["Sperrkonto Німеччина"], n_results=1)
        assert q["ids"][0][0] == "d1", f"Неочікуваний результат ChromaDB: {q}"
        print("2) ChromaDB PersistentClient: OK")

    # 3. Імпорт interrupt і Command для HITL
    assert callable(interrupt) and Command is not None
    print("3) LangGraph interrupt & Command: OK")

    # 4-5. Перевірка LLM + structured output для Plan і ReplanDecision
    llm, model_name = init_llm()

    plan = safe_structured_invoke(
        llm,
        "Склади план із 2 кроків для перевірки вимог вступу до TUM українською.",
        SmokePlan,
        fallback_fn=lambda: SmokePlan(goal="fallback", steps=["fallback"]),
    )
    assert plan.goal != "fallback" and len(plan.steps) >= 1
    print(f"4) with_structured_output(Plan) [{model_name}]: OK -> {plan.steps}")

    decision = safe_structured_invoke(
        llm,
        "Усі кроки виконано, дані про TUM зібрано. Обери action='finish' і напиши коротке reasoning та final_answer українською.",
        SmokeReplanDecision,
        fallback_fn=lambda: SmokeReplanDecision(action="continue", reasoning="fallback"),
    )
    assert decision.reasoning != "fallback"
    print(f"5) with_structured_output(ReplanDecision): OK -> action={decision.action}")

    print("\nУсі 5 перевірок Кроку 0 пройдено успішно!")


if __name__ == "__main__":
    main()