"""Production-grade dense encoder backed by `sentence-transformers`.

Not exercised in this sandbox (model downloads from huggingface.co are
network-restricted here), but this is the backend you'd flip on for a
real deployment: `pip install sentence-transformers` and set
`RAG_ENCODER_BACKEND=sentence-transformers` (optionally
`RAG_ST_MODEL_NAME`). Matches the article's MTEB discussion: pick an
instruction-tuned model, truncate dimensions (Matryoshka-style) for
storage/latency, and re-benchmark on your own gold set rather than
trusting the leaderboard.
"""
from __future__ import annotations

import numpy as np

from .base import BaseEncoder

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEncoder(BaseEncoder):
    name = "sentence-transformer"

    def __init__(self, model_name: str = DEFAULT_MODEL, truncate_dim: int | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised only when installed
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run `pip install sentence-transformers` to use this encoder."
            ) from exc
        self._model = SentenceTransformer(model_name, truncate_dim=truncate_dim)
        self.dim = self._model.get_sentence_embedding_dimension()
        self.model_name = model_name

    def fit(self, corpus: list[str]) -> None:
        return  # pretrained; nothing corpus-dependent to fit

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return self._normalize(embeddings)
