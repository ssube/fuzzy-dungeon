"""The conveyor: re-expresses world state into a modality the agent consumes.

The prose path ships two conveyors behind one :class:`Conveyor` protocol:
:class:`ProseConveyor` (LLM-backed, via the pluggable Ollama/OpenRouter
:class:`LLMAdapter` backends) is the high-fidelity lens, and
:class:`TemplateProseConveyor` is the deterministic, LLM-free lens the Phase 1 RL
inner loop trains against. The trust/fitness machinery (multiple conveyors, learned
``Trusts`` weights) is still Phase 2.
"""

from dungeon.conveyor.base import Conveyor, ProseConveyor
from dungeon.conveyor.llm import LLMAdapter, OllamaAdapter, OpenRouterAdapter
from dungeon.conveyor.template import TemplateProseConveyor

__all__ = [
    "Conveyor",
    "ProseConveyor",
    "TemplateProseConveyor",
    "LLMAdapter",
    "OllamaAdapter",
    "OpenRouterAdapter",
]
