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

import logging
import threading
from abc import ABC, abstractmethod

import numpy as np

from ..config import SETTINGS

from .sparse_index import tokenize
from ..types import ScoredChunk

logger = logging.getLogger("enterprise_rag.reranker")


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...

    def warmup(self) -> None:
        return None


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


class CrossEncoderReranker(BaseReranker):
    """Second-stage reranker backed by a real cross-encoder.

    A bi-encoder (the dense retriever) embeds query and chunk *separately*;
    a cross-encoder reads them *together* and scores relevance directly,
    which is far more accurate but too slow to run over a whole corpus -
    hence "retrieve ~20 cheaply, rerank those".

    Production details:
      * Only the top `max_candidates` first-stage results are scored, which
        bounds worst-case latency regardless of how many candidates arrive.
      * Scores are squashed through a sigmoid so `rerank_score` is a stable
        0-1 relevance probability instead of an unbounded logit.
      * `blend` (0..1) mixes in the first-stage score (min-max normalised
        over the candidates): 0 = trust the cross-encoder fully (default),
        higher values hedge towards the hybrid retriever.
      * Inference is lock-guarded (called from worker threads) and batched.
    """

    def __init__(
        self,
        model_name: str | None = None,
        *,
        batch_size: int | None = None,
        max_candidates: int | None = None,
        max_length: int | None = None,
        device: str | None = None,
        blend: float = 0.0,
    ):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("pip install sentence-transformers to use CrossEncoderReranker") from exc
        if not 0.0 <= blend <= 1.0:
            raise ValueError("blend must be within [0, 1]")
        self.model_name = model_name or SETTINGS.cross_encoder_model
        self.batch_size = batch_size or SETTINGS.cross_encoder_batch_size
        self.max_candidates = max_candidates or SETTINGS.cross_encoder_max_candidates
        self.blend = blend
        self._lock = threading.Lock()
        requested = max_length or SETTINGS.cross_encoder_max_length
        self._model = CrossEncoder(self.model_name, max_length=requested, device=device or SETTINGS.st_device)
        # Never ask for more tokens than the model has position embeddings for: a longer
        # sequence crashes the forward pass (it is a hard architectural limit, not a soft one).
        self.max_length = self._clamp_to_model_limit(requested)
        # sentence-transformers >= 6 renamed the attribute (max_length -> max_seq_length).
        setattr(self._model, "max_seq_length" if hasattr(self._model, "max_seq_length") else "max_length", self.max_length)

    def _clamp_to_model_limit(self, requested: int) -> int:
        config = getattr(self._model, "config", None)
        positions = getattr(config, "max_position_embeddings", None)
        if not positions:
            return requested
        # RoBERTa-family models reserve two position slots for padding offsets.
        limit = positions - 2 if getattr(config, "model_type", "") in {"roberta", "xlm-roberta"} else positions
        if requested > limit:
            logger.warning("cross_encoder_max_length_clamped requested=%d model_limit=%d", requested, limit)
        return min(requested, limit)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def warmup(self) -> None:
        with self._lock:
            self._model.predict([("warmup query", "warmup passage")], show_progress_bar=False)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        pool = list(candidates[: max(self.max_candidates, top_n)])
        pairs = [(query, sc.chunk.embedding_text) for sc in pool]
        with self._lock:
            raw = self._model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True
            )
        scores = self._sigmoid(np.asarray(raw, dtype=np.float64).reshape(-1))

        if self.blend > 0.0:
            first = np.array([sc.fused_score for sc in pool], dtype=np.float64)
            span = first.max() - first.min()
            first = (first - first.min()) / span if span > 0 else np.ones_like(first)
            scores = (1.0 - self.blend) * scores + self.blend * first

        for sc, score in zip(pool, scores):
            sc.rerank_score = float(score)
        pool.sort(key=lambda sc: sc.rerank_score, reverse=True)
        return pool[:top_n]


def get_reranker(backend: str | None = None) -> BaseReranker:
    backend = backend or SETTINGS.reranker_backend
    if backend == "lexical":
        return LexicalReranker()
    if backend == "cross-encoder":
        return CrossEncoderReranker(blend=SETTINGS.cross_encoder_blend)
    raise ValueError(f"Unknown reranker backend: {backend!r}")
