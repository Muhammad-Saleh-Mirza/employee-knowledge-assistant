"""Encoder interface.

The article's framing: "Encoder choice is critical" and "MTEB won't
predict domain performance" — score your own gold set. We make the
encoder a swappable adapter so that decision is a config change, not a
rewrite, and so a domain-specific MTEB-style eval (see eval/retrieval_eval.py)
can be run against any backend.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseEncoder(ABC):
    name: str = "base"
    dim: int = 0
    # True when embeddings depend only on the pretrained model, never on the corpus.
    # Required for persistent vector stores: a corpus-fitted encoder (TF-IDF/SVD) is
    # re-fitted on restart and would no longer match vectors stored earlier.
    stateless: bool = False

    @abstractmethod
    def fit(self, corpus: list[str]) -> None:
        """Fit any corpus-dependent state (vocabulary, projection, ...).

        No-op for API-backed encoders; required for local TF-IDF/SVD.
        """

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) L2-normalized float32 matrix."""

    # Asymmetric models (BGE, E5, Nomic, ...) embed a *query* differently from
    # a *document*: they were trained with an instruction/prefix on one side.
    # Symmetric encoders (TF-IDF, OpenAI) just inherit these defaults.
    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)

    def warmup(self) -> None:
        """Load weights / open connections ahead of the first request."""
        return None

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32)
