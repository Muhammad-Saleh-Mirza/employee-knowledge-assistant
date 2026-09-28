"""Reranking stage.

Per the article: rerankers matter most when the first-stage retriever is
weak (RankZephyr gained 45-55% over top-100 BM25 but only 7-20% over
SPLADE++), and a cross-encoder lifted MRR@5 from 0.160 to 0.750 on SEC
filings. Latency budget: cross-encoder ~+200-400ms, ColBERT-style late
interaction ~+150-300ms, LLM listwise reranking ~+4-6s (usually blows a
2s total budget, so it's opt-in, not default).

Two backends:
  - `LexicalReranker` (default): a dependency-light cross-scoring
    function using token-overlap + BM25-style term weighting between
    query and chunk. Runs in this sandbox with no downloads.
  - `CrossEncoderReranker`: wraps a real sentence-transformers
    CrossEncoder (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2) for
    production use once model downloads are available.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .sparse_index import tokenize
from ..types import ScoredChunk


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...


class LexicalReranker(BaseReranker):
    """A cheap but real cross-scoring reranker: normalized query/chunk term
    overlap with an inverse-length penalty, applied independently of the
    first-stage fused score so it can actually reorder the list (which is
    the point of a second stage) rather than just re-deriving it.
    """

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return candidates[:top_n]
        scored = []
        for sc in candidates:
            c_tokens = tokenize(sc.chunk.embedding_text)
            if not c_tokens:
                sc.rerank_score = 0.0
                scored.append(sc)
                continue
            overlap = len(q_tokens & set(c_tokens))
            score = overlap / (len(q_tokens) ** 0.5 * (len(c_tokens) ** 0.15))
            sc.rerank_score = score
            scored.append(sc)
        scored.sort(key=lambda sc: sc.rerank_score, reverse=True)
        return scored[:top_n]


class CrossEncoderReranker(BaseReranker):  # pragma: no cover - needs network for model weights
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("pip install sentence-transformers to use CrossEncoderReranker") from exc
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        pairs = [(query, sc.chunk.embedding_text) for sc in candidates]
        scores = self._model.predict(pairs)
        for sc, score in zip(candidates, scores):
            sc.rerank_score = float(score)
        candidates.sort(key=lambda sc: sc.rerank_score, reverse=True)
        return candidates[:top_n]


def get_reranker(backend: str = "lexical") -> BaseReranker:
    if backend == "lexical":
        return LexicalReranker()
    if backend == "cross-encoder":
        return CrossEncoderReranker()
    raise ValueError(f"Unknown reranker backend: {backend!r}")
