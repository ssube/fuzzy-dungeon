"""Local-model backend via the Ollama Python library."""

import ollama


class OllamaAdapter:
    """Wraps :class:`ollama.AsyncClient`. ``host`` defaults to the local Ollama daemon."""

    def __init__(self, host: str | None = None) -> None:
        self._client = ollama.AsyncClient(host=host)

    async def complete(self, *, system: str, prompt: str, model: str, max_tokens: int) -> str:
        response = await self._client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            options={"num_predict": max_tokens},  # Ollama's token cap
        )
        return response["message"]["content"]
