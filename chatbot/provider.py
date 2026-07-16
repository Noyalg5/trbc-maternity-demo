"""Swappable LLMProvider interface — design invariant (b) in PROJECT.md.

chatbot.orchestrator must depend only on LLMProvider.complete(), never on a
concrete vendor SDK. Provider (and model) is selected via
`chatbot.llm_provider` in config.yaml: mock | anthropic | openai. Swapping
providers must never require touching orchestrator.py.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        """messages: [{"role": "user"|"assistant", "content": str}, ...]"""
        raise NotImplementedError


class AnthropicProvider(LLMProvider):
    """Production default: Anthropic's Messages API."""

    def __init__(self, model: str, api_key: str | None = None):
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=system,
            messages=messages,
        )
        return "".join(block.text for block in response.content if block.type == "text")


class OpenAIProvider(LLMProvider):
    """Production stub: set `chatbot.llm_provider: openai` in config.yaml
    and implement .complete() against the OpenAI API to swap in OpenAI
    models instead of Anthropic. No orchestrator.py changes needed — this
    is exactly the swap design invariant (b) exists for.
    """

    def __init__(self, model: str, api_key: str | None = None):
        self._model = model
        self._api_key = api_key

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        raise NotImplementedError(
            "OpenAIProvider is a production stub. Implement .complete() "
            "against the OpenAI API to use it."
        )


class MockProvider(LLMProvider):
    """Deterministic offline provider — no network or API key required.
    This is the default in config.yaml so `make chatbot` and the test
    suite work out of the box. Recognizes the sentinel TASK markers in
    chatbot/prompts.py's system prompt templates to decide which canned
    behavior to produce, so it stays meaningfully testable rather than
    returning a generic canned string regardless of input.
    """

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        from chatbot.prompts import (
            GROUNDED_EXPLANATION_TASK_MARKER,
            TRANSLATE_FROM_EN_TASK_MARKER,
            TRANSLATE_TO_EN_TASK_MARKER,
        )

        last_message = messages[-1]["content"] if messages else ""

        if TRANSLATE_TO_EN_TASK_MARKER in system or TRANSLATE_FROM_EN_TASK_MARKER in system:
            # No real translation offline — deterministic passthrough is
            # sufficient for exercising the orchestration pipeline itself.
            return last_message

        if GROUNDED_EXPLANATION_TASK_MARKER in system:
            return self._grounded_explanation(system, last_message)

        return last_message

    @staticmethod
    def _grounded_explanation(system: str, question: str) -> str:
        # Pull the top driver's feature name back out of the system
        # prompt (see prompts.py::grounded_explanation_system) so the mock
        # response genuinely references it, rather than being a fixed
        # string unrelated to the actual grounding payload.
        match = re.search(r"Top drivers:\n1\. (.+?) \(", system)
        top_feature = match.group(1) if match else "your clinical factors"
        return (
            f"Based on your information, the model's top factor was {top_feature}. "
            f'Here is more detail on your question: "{question}".'
        )


def get_llm_provider(config: dict) -> LLMProvider:
    chatbot_cfg = config["chatbot"]
    provider_name = chatbot_cfg["llm_provider"]

    if provider_name == "mock":
        return MockProvider()
    if provider_name == "anthropic":
        return AnthropicProvider(
            model=chatbot_cfg["anthropic_model"], api_key=os.environ.get("ANTHROPIC_API_KEY")
        )
    if provider_name == "openai":
        return OpenAIProvider(
            model=chatbot_cfg.get("openai_model", ""), api_key=os.environ.get("OPENAI_API_KEY")
        )
    raise ValueError(f"Unknown chatbot.llm_provider: {provider_name!r}")
