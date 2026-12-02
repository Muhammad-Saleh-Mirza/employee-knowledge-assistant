"""Dense encoder backed by `sentence-transformers` (runs locally, no API key).

Enable with `RAG_ENCODER_BACKEND=sentence-transformers` and, optionally,
`RAG_ST_MODEL_NAME` (default `BAAI/bge-small-en-v1.5`, 384-dim, strong
retrieval quality for its size).

What makes this production-grade rather than a thin wrapper:

* **Asymmetric prefixes.** BGE / E5 / Nomic models are trained with an
  instruction on the *query* side (and E5/Nomic on the document side too).
  Skipping it silently costs retrieval quality, so `encode_query` and
  `encode_documents` apply the right prefix for known model families, and
  both are overridable (`RAG_ST_QUERY_PREFIX`, `RAG_ST_DOCUMENT_PREFIX`).
* **Batching + device control** for ingestion throughput (`RAG_ST_BATCH_SIZE`,
  `RAG_ST_DEVICE`), and optional Matryoshka truncation (`RAG_ST_TRUNCATE_DIM`)
  to shrink the pgvector column and index.
* **Thread-safe**: the API calls the encoder from worker threads
  (`asyncio.to_thread`), so inference is serialised with a lock.
* **`warmup()`** so the first user request does not pay model load time.

Like every dense encoder, switching models means re-embedding the corpus;
the pgvector backend refuses to start against a table whose vector size
doesn't match, instead of silently mixing vector spaces.
"""
from __future__ import annotations

import threading

import numpy as np

from ..config import SETTINGS
from .base import BaseEncoder

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# (substring of lower-cased model name) -> (query prefix, document prefix). First match wins.
_KNOWN_PREFIXES: list[tuple[str, tuple[str, str]]] = [
    ("bge-m3", ("", "")),  # BGE-M3 needs no instruction; must be checked before "bge-"
    ("bge-", ("Represent this sentence for searching relevant passages: ", "")),
    ("e5-", ("query: ", "passage: ")),
    ("nomic-embed", ("search_query: ", "search_document: ")),
]


def resolve_prefixes(model_name: str, query_prefix: str | None, document_prefix: str | None) -> tuple[str, str]:
    """Explicit settings win (even an empty string); otherwise detect from the model family."""
    detected = ("", "")
    lowered = model_name.lower()
    for needle, prefixes in _KNOWN_PREFIXES:
        if needle in lowered:
            detected = prefixes
            break
    return (
        detected[0] if query_prefix is None else query_prefix,
        detected[1] if document_prefix is None else document_prefix,
    )


class SentenceTransformerEncoder(BaseEncoder):
    name = "sentence-transformer"
    stateless = True

    def __init__(
        self,
        model_name: str | None = None,
        *,
        truncate_dim: int | None = None,
        batch_size: int | None = None,
        device: str | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run `pip install sentence-transformers` to use this encoder."
            ) from exc

        self.model_name = model_name or SETTINGS.st_model_name
        self.batch_size = batch_size or SETTINGS.st_batch_size
        truncate_dim = truncate_dim if truncate_dim is not None else SETTINGS.st_truncate_dim
        self.query_prefix, self.document_prefix = resolve_prefixes(
            self.model_name,
            query_prefix if query_prefix is not None else SETTINGS.st_query_prefix,
            document_prefix if document_prefix is not None else SETTINGS.st_document_prefix,
        )
        self._lock = threading.Lock()
        self._model = SentenceTransformer(
            self.model_name, device=device or SETTINGS.st_device, truncate_dim=truncate_dim
        )
        # sentence-transformers >= 6 renamed this accessor; support both spellings.
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def fit(self, corpus: list[str]) -> None:
        return  # pretrained; nothing corpus-dependent to fit

    def warmup(self) -> None:
        self.encode_query(["warmup"])

    def _embed(self, texts: list[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
        with self._lock:
            embeddings = self._model.encode(
                prefixed,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return self._normalize(np.asarray(embeddings))

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, self.query_prefix)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, self.document_prefix)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Symmetric/untyped entry point: treated as document text."""
        return self.encode_documents(texts)
