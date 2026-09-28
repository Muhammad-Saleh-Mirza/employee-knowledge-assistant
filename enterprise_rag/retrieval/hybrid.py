"""Hybrid search: dense + sparse (BM25) with relative-score fusion.

Mirrors Weaviate's default: `relativeScoreFusion` with `alpha=0.75`
(weight on the dense side). Each side's raw scores are min-max
normalized to [0, 1] before the weighted sum, since dense cosine
similarity and BM25 scores live on completely different scales.
"""
from __future__ import annotations

from ..types import Chunk, ScoredChunk


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def fuse(
    dense_results: list[tuple[Chunk, float]],
    sparse_results: list[tuple[Chunk, float]],
    alpha: float = 0.75,
) -> list[ScoredChunk]:
    dense_scores = {c.chunk_id: s for c, s in dense_results}
    sparse_scores = {c.chunk_id: s for c, s in sparse_results}
    chunks_by_id: dict[str, Chunk] = {c.chunk_id: c for c, _ in dense_results}
    chunks_by_id.update({c.chunk_id: c for c, _ in sparse_results})

    dense_norm = _min_max_normalize(dense_scores)
    sparse_norm = _min_max_normalize(sparse_scores)

    fused: list[ScoredChunk] = []
    for chunk_id, chunk in chunks_by_id.items():
        d = dense_norm.get(chunk_id, 0.0)
        s = sparse_norm.get(chunk_id, 0.0)
        fused_score = alpha * d + (1 - alpha) * s
        fused.append(
            ScoredChunk(
                chunk=chunk,
                dense_score=dense_scores.get(chunk_id, 0.0),
                sparse_score=sparse_scores.get(chunk_id, 0.0),
                fused_score=fused_score,
            )
        )
    fused.sort(key=lambda sc: sc.fused_score, reverse=True)
    return fused
