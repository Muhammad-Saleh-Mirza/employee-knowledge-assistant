from __future__ import annotations

from ..config import SETTINGS
from .base import BaseEncoder
from .tfidf_encoder import TfidfSvdEncoder


def get_encoder(backend: str | None = None) -> BaseEncoder:
    """Factory: encoder backend is a config value, not a code change.

    backend in {"tfidf", "sentence-transformers", "openai"}.
    """
    backend = backend or SETTINGS.encoder_backend
    if backend == "tfidf":
        return TfidfSvdEncoder(dim=SETTINGS.embedding_dim)
    if backend == "sentence-transformers":
        from .sentence_transformer_encoder import SentenceTransformerEncoder

        return SentenceTransformerEncoder()
    if backend == "openai":
        from .openai_encoder import OpenAIEncoder

        return OpenAIEncoder(dimensions=SETTINGS.embedding_dim)
    raise ValueError(f"Unknown encoder backend: {backend!r}")


__all__ = ["BaseEncoder", "TfidfSvdEncoder", "get_encoder"]
