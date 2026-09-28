"""Generator backed by the Claude Messages API.

Per the article's pricing note: "weigh Claude Sonnet 5 at $2/$10 per
million tokens against GPU cost and utilization" — i.e. self-hosting on
vLLM/SGLang only wins at enough sustained throughput; below that, a
hosted API is both cheaper and removes the fleet-management problem
entirely. Requires `ANTHROPIC_API_KEY`; not exercised in this sandbox
(no outbound network to api.anthropic.com here), but this is real,
runnable code.
"""
from __future__ import annotations

from collections.abc import Iterator

from ..config import SETTINGS
from .base import BaseGenerator


class AnthropicGenerator(BaseGenerator):
    name = "anthropic"

    def __init__(self, model: str | None = None, max_tokens: int = 1024):
        if not SETTINGS.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        import anthropic

        self._client = anthropic.Anthropic(api_key=SETTINGS.anthropic_api_key)
        self.model = model or SETTINGS.anthropic_model
        self.max_tokens = max_tokens

    def generate(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    def stream(self, prompt: str) -> Iterator[str]:
        with self._client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            yield from stream.text_stream
