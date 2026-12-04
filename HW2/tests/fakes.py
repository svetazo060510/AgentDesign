"""unit-тести без викликів Gemini API."""

from typing import Any

from langchain_core.messages import AIMessage


class ScriptedLLM:
    """Підтримує bind_tools() (executor) та with_structured_output() (planner / replanner)."""

    def __init__(
        self,
        plan_responses: list[Any] | None = None,
        executor_responses: list[AIMessage] | None = None,
        replan_responses: list[Any] | None = None,
    ):
        self.plan_responses = list(plan_responses or [])
        self.executor_responses = list(executor_responses or [])
        self.replan_responses = list(replan_responses or [])

        self.plan_calls = 0
        self.executor_calls = 0
        self.replan_calls = 0

    def bind_tools(self, tools: list[Any]) -> "ScriptedLLM":
        return self

    def invoke(self, messages: Any) -> AIMessage:
        self.executor_calls += 1
        idx = min(self.executor_calls - 1, len(self.executor_responses) - 1)
        return self.executor_responses[idx]

    def with_structured_output(self, schema: type) -> Any:
        parent = self
        schema_name = schema.__name__

        class _StructuredStub:
            def invoke(self, prompt: Any) -> Any:
                if schema_name == "Plan":
                    parent.plan_calls += 1
                    idx = min(parent.plan_calls - 1, len(parent.plan_responses) - 1)
                    return parent.plan_responses[idx]
                if schema_name == "ReplanDecision":
                    parent.replan_calls += 1
                    idx = min(parent.replan_calls - 1, len(parent.replan_responses) - 1)
                    return parent.replan_responses[idx]
                raise ValueError(f"ScriptedLLM не підтримує схему: {schema_name}")

        return _StructuredStub()