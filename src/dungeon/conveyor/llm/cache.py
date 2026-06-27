"""A content-addressed cache wrapping any :class:`LLMAdapter`.

The prose conveyor is called live every tick, but the same local situation recurs constantly, so
memoizing on the request (system + prompt + model + cap) collapses the call count by orders of
magnitude — what makes per-tick LLM prose tractable. The cache is also the *record* of the one
non-recomputable renderer: ``dump``/``load`` persist it next to a generation snapshot so a replay
re-renders identical prose with no live model.
"""

from __future__ import annotations

import hashlib
import json

from dungeon.conveyor.llm.base import LLMAdapter


def _key(system: str, prompt: str, model: str, max_tokens: int) -> str:
    blob = json.dumps([system, prompt, model, max_tokens], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()


class CachingAdapter:
    """Memoize completions on their request; expose the cache for persistence/replay."""

    def __init__(self, adapter: LLMAdapter) -> None:
        self._adapter = adapter
        self.cache: dict[str, str] = {}

    async def complete(self, *, system: str, prompt: str, model: str, max_tokens: int) -> str:
        key = _key(system, prompt, model, max_tokens)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        value = await self._adapter.complete(
            system=system, prompt=prompt, model=model, max_tokens=max_tokens
        )
        self.cache[key] = value
        return value

    def dump(self) -> dict[str, str]:
        return dict(self.cache)

    def load(self, data: dict[str, str]) -> None:
        self.cache.update(data)
