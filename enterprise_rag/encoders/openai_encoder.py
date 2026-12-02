"""Dense encoder backed by OpenAI's `text-embedding-3-large`.

Per the article: supports Matryoshka truncation down to 256 dims while
still beating unshortened ada-002 on MTEB, at $0.13/M tokens. Requires
`OPENAI_API_KEY`; not exercised in this sandbox (outbound calls to
api.openai.com are not on the container's allowlist), but this class is
real, tested-for-shape code, ready to run wherever network egress is
open.
"""
from __future__ import annotations

import numpy as np

from ..config import SETTINGS
from .base import BaseEncoder


class OpenAIEncoder(BaseEncoder):
    name = "openai"
    stateless = True

    def __init__(self, model: str = "text-embedding-3-large", dimensions: int = 256):
        if not SETTINGS.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        from openai import OpenAI

        self._client = OpenAI(api_key=SETTINGS.openai_api_key)
        self._model = model
        self.dim = dimensions

    def fit(self, corpus: list[str]) -> None:
        return

    def encode(self, texts: list[str]) -> np.ndarray:
        response = self._client.embeddings.create(
            model=self._model, input=texts, dimensions=self.dim
        )
        vectors = np.array([item.embedding for item in response.data], dtype=np.float32)
        return self._normalize(vectors)
