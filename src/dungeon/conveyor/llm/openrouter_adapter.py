"""Hosted-model backend via the official OpenRouter Python SDK."""

import os

from openrouter import OpenRouter


class OpenRouterAdapter:
    """Wraps the OpenRouter client. Reads ``OPENROUTER_API_KEY`` if no key is passed."""

    def __init__(self, api_key: str | None = None) -> None:
        self._client = OpenRouter(api_key=api_key or os.environ.get("OPENROUTER_API_KEY"))

    async def complete(self, *, system: str, prompt: str, model: str, max_tokens: int) -> str:
        response = await self._client.chat.send_async(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        if isinstance(content, str):
            return content
        if content is None:
            return ""
        # Structured content: concatenate any text parts into a single string.
        return "".join(getattr(part, "text", "") or "" for part in content)
