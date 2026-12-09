"""Швидка перевірка середовища: Gemini structured output, SqliteSaver, ChromaDB, LangGraph."""

import sqlite3
import tempfile
from pathlib import Path
from typing import TypedDict

import chromadb
from chromadb.config import Settings
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from config import call_with_retry, init_llm


class SmokePlan(BaseModel):
    """Тестова Pydantic-схема для перевірки with_structured_output."""

    steps: list[str] = Field(description="Список із 2 коротких кроків аналізу.")


class TinyState(TypedDict):
    """Мінімальний стан для перевірки компіляції LangGraph з interrupt_before."""

    value: str


def check_langgraph_and_sqlite() -> None:
    """Перевіряє SqliteSaver на реальному файлі та компіляцію з interrupt_before."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "smoke_state.db"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        saver = SqliteSaver(conn)

        graph = StateGraph(TinyState)
        graph.add_node("step", lambda s: {"value": s["value"] + "_ok"})
        graph.set_entry_point("step")
        graph.add_edge("step", END)

        app = graph.compile(checkpointer=saver, interrupt_before=["step"])
        cfg = {"configurable": {"thread_id": "smoke-1"}}

        # Перший запуск має зупинитися ПЕРЕД вузлом "step"
        app.invoke({"value": "test"}, cfg)
        state = app.get_state(cfg)
        assert state.next == ("step",), f"Очікували паузу на ('step',), отримали {state.next}"

        # Продовження (approve) має завершити вузол
        res = app.invoke(None, cfg)
        assert res["value"] == "test_ok"

        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.close()
    print("[OK] 1/3 LangGraph + SqliteSaver + interrupt_before працюють")


def check_chromadb() -> None:
    """Перевіряє створення локальної колекції ChromaDB із метрикою cosine."""
    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(
            path=tmpdir,
            settings=Settings(anonymized_telemetry=False),
        )
        col = client.get_or_create_collection(
            name="smoke_kb",
            metadata={"hnsw:space": "cosine"},
        )
        # Передаємо прості фіктивні вектори, щоб перевірка не завантажувала велику модель
        col.upsert(
            ids=["d1"],
            documents=["Тестовий документ про статистику"],
            embeddings=[[0.1, 0.2, 0.3, 0.4]],
        )
        assert col.count() == 1
    print("[OK] 2/3 ChromaDB PersistentClient (cosine) працює")


def check_gemini_structured_output() -> None:
    """Перевіряє живий ключ GOOGLE_API_KEY та with_structured_output."""
    llm = init_llm()
    structured_llm = llm.with_structured_output(SmokePlan)
    plan = call_with_retry(
        structured_llm.invoke,
        "Склади план із 2 коротких кроків для аналізу місячної виручки.",
    )
    assert isinstance(plan, SmokePlan) and len(plan.steps) >= 1
    print(f"[OK] 3/3 Gemini with_structured_output працює (отримано кроків: {len(plan.steps)})")


if __name__ == "__main__":
    check_langgraph_and_sqlite()
    check_chromadb()
    check_gemini_structured_output()
    print("\nУсі перевірки середовища пройдені успішно!")