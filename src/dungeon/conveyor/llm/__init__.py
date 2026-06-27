"""Pluggable async LLM backends for the prose conveyor."""

from dungeon.conveyor.llm.base import LLMAdapter
from dungeon.conveyor.llm.cache import CachingAdapter
from dungeon.conveyor.llm.fake import FakeAdapter
from dungeon.conveyor.llm.ollama_adapter import OllamaAdapter
from dungeon.conveyor.llm.openrouter_adapter import OpenRouterAdapter

__all__ = [
    "LLMAdapter",
    "CachingAdapter",
    "FakeAdapter",
    "OllamaAdapter",
    "OpenRouterAdapter",
]
