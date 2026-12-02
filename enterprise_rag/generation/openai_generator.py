"""Generator backed by the OpenAI Chat Completions API. Requires
`OPENAI_API_KEY`; not exercised in this sandbox for the same network
reason as the other API-backed classes in this package.
"""
from __future__ import annotations

from collections.abc import Iterator

from ..config import SETTINGS
from .base import BaseGenerator


class OpenAIGenerator(BaseGenerator):
    name = "openai"

    def __init__(self, model: str | None = None, max_tokens: int = 1024):
        if not SETTINGS.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        from openai import OpenAI

        self._client = OpenAI(
            api_key=SETTINGS.openai_api_key,
            timeout=SETTINGS.llm_timeout_seconds,
            max_retries=SETTINGS.llm_max_retries,
        )
        self.model = model or SETTINGS.openai_model
        self.max_tokens = max_tokens

    def generate(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""

    def stream(self, prompt: str) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                yield delta
