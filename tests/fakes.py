"""Test doubles shared across test modules."""
from __future__ import annotations

import hashlib
import re

import numpy as np

from enterprise_rag.encoders.base import BaseEncoder

DIM = 128


class HashingEncoder(BaseEncoder):
    """Deterministic, stateless bag-of-words hashing encoder: no downloads, no fitting,
    and (like a pretrained model) the same text always maps to the same vector."""

    name = "hashing-test"
    stateless = True
    dim = DIM

    def fit(self, corpus: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % DIM] += 1.0 if (h >> 8) % 2 else -1.0
        return self._normalize(out)


class RecordingAsymmetricEncoder(HashingEncoder):
    """Like BGE/E5: queries and documents go through different entry points."""

    name = "recording-asymmetric-test"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode_query(self, texts):
        self.calls.append("query")
        return super().encode(texts)

    def encode_documents(self, texts):
        self.calls.append("documents")
        return super().encode(texts)

    def encode(self, texts):  # untyped path should never be used by the pipeline
        self.calls.append("untyped")
        return super().encode(texts)
