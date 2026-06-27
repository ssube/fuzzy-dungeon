"""The adapter contract every prose backend implements."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMAdapter(Protocol):
    """An async text-completion backend.

    ``max_tokens`` is the conveyor's bandwidth cap — the compression pressure the
    spec requires of every representation.
    """

    async def complete(self, *, system: str, prompt: str, model: str, max_tokens: int) -> str: ...
