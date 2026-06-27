"""A deterministic, network-free prose backend for tests and replay.

Satisfies :class:`LLMAdapter` but renders the world slice into a fixed natural-language sentence
with no model call, so the per-tick prose path stays hermetic in CI and bit-reproducible on
replay. It is *not* a quality renderer — it just turns the keyword slice into "you see …" prose so
the text encoder and trust machinery exercise the real prose channel.
"""

from __future__ import annotations


class FakeAdapter:
    """Echo the slice as a deterministic ``"you see …"`` sentence, capped to ``max_tokens``."""

    async def complete(self, *, system: str, prompt: str, model: str, max_tokens: int) -> str:
        body = prompt.split("World state:", 1)[-1]
        words = body.replace("\n", " ").split()
        return " ".join(["you", "see", *words][:max_tokens])
