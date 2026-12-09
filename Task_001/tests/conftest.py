"""Спільні фікстури pytest: ізольована тимчасова БД, fake-ембединги та вимкнення LangSmith."""

import os
from pathlib import Path

import pytest

# Вимикаємо LangSmith під час офлайн-тестів
os.environ["LANGSMITH_TRACING"] = "false"

from data import init_sales_db
from tests.fakes import FakeEmbeddingFunction


@pytest.fixture()
def tmp_db(tmp_path: Path) -> Path:
    """Створює чисту тимчасову SQLite-базу з sales_2025, staging та audit_log для кожного тесту."""
    db_file = tmp_path / "test_analytics.db"
    return init_sales_db(db_file)


@pytest.fixture()
def tmp_chroma_dir(tmp_path: Path) -> Path:
    """Повертає ізольовану тимчасову директорію для тестової колекції ChromaDB."""
    return tmp_path / "test_chroma"


@pytest.fixture()
def fake_embeddings() -> FakeEmbeddingFunction:
    """Повертає легку офлайн embedding-функцію для ChromaDB."""
    return FakeEmbeddingFunction()