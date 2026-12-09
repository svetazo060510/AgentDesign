"""Офлайн-заглушки (fakes) для тестування без Gemini API та без завантаження моделі ембеддингів."""

from typing import Any, Optional

from langchain_core.messages import AIMessage
from pydantic import BaseModel


class FakeClock:
    """Керований годинник для миттєвого тестування Deadline і timeout без time.sleep()."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += float(seconds)


class _StructuredWrapper:
    """Обгортка для імітації llm.with_structured_output(Schema)."""

    def __init__(self, parent: "FakeToolCallingModel", schema: type[BaseModel]) -> None:
        self._parent = parent
        self._schema = schema

    def invoke(self, prompt: Any, **kwargs: Any) -> Any:
        # kwargs (наприклад, timeout) фіксуються для перевірки в тестах
        self._parent.structured_kwargs.append(kwargs)
        return self._parent._next_structured(self._schema)


class FakeToolCallingModel:
    """
    Детермінована fake-LLM із підтримкою bind_tools() та with_structured_output().
    Повертає заздалегідь задану чергу AIMessage або Pydantic-об'єктів (Plan / ReplanDecision).
    """

    def __init__(
        self,
        responses: Optional[list[AIMessage]] = None,
        structured_responses: Optional[list[BaseModel]] = None,
    ) -> None:
        self._responses = list(responses or [])
        self._structured = list(structured_responses or [])
        self.invocations: int = 0
        self.structured_invocations: int = 0
        self.invoke_kwargs: list[dict[str, Any]] = []
        self.structured_kwargs: list[dict[str, Any]] = []

    def bind_tools(self, tools: Any) -> "FakeToolCallingModel":
        """Імітує прив'язку інструментів, повертаючи self."""
        return self

    def invoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        self.invocations += 1
        self.invoke_kwargs.append(kwargs)
        if not self._responses:
            return AIMessage(content="Фінальна відповідь fake-LLM.")
        return self._responses.pop(0)

    def with_structured_output(self, schema: type[BaseModel]) -> _StructuredWrapper:
        return _StructuredWrapper(self, schema)

    def _next_structured(self, schema: type[BaseModel]) -> BaseModel:
        self.structured_invocations += 1
        if not self._structured:
            raise ValueError(f"У FakeToolCallingModel закінчилися відповіді для {schema.__name__}.")
        return self._structured.pop(0)


class FakeEmbeddingFunction:
    """
    Легка детермінована embedding-функція для офлайн-тестів ChromaDB.
    Розкладає тексти за тематичними ключовими словами у 10-вимірний вектор.
    """

    _TOPICS: tuple[tuple[str, ...], ...] = (
        ("статистик", "квартил", "дисперс", "mean", "std"),
        ("медіан", "середн", "робастн"),
        ("z-score", "zscore", "стандартних відхилень"),
        ("iqr", "міжквартильн"),
        ("регрес", "прогноз", "ols", "slope", "r²"),
        ("візуалізац", "графік", "boxplot", "scatter"),
        ("sql", "group by", "where", "агрегац"),
        ("mom", "qoq", "низької бази", "приріст"),
        ("аномал", "викид", "збоєм", "black friday"),
    )

    @staticmethod
    def name() -> str:
        return "fake_analytics_embeddings"

    @staticmethod
    def is_legacy() -> bool:
        return False

    @staticmethod
    def supported_spaces() -> list[str]:
        """Метрики, які підтримує ця embedding-функція (потрібно новим версіям ChromaDB)."""
        return ["cosine", "l2", "ip"]

    def _embed_one(self, text: str) -> list[float]:
        low = text.lower()
        vec = [
            1.0 if any(kw in low for kw in keywords) else 0.0
            for keywords in self._TOPICS
        ]
        # 10-та координата активується лише для нерелевантних текстів -> cosine distance = 1.0
        vec.append(0.0 if any(vec) else 1.0)
        return vec

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in input]

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def embed_query(self, input: list[str] | str) -> list[list[float]]:
        if isinstance(input, str):
            return [self._embed_one(input)]
        return self.__call__(input)