"""Maximal Marginal Relevance re-selection.

Per the article: MMR-style selection reports 4-10% F1 gains on
reasoning-intensive QA, and diverse documents improved correctness by
17-47% where duplicates did not. Trades a little per-chunk similarity
for coverage so near-duplicate chunks don't eat the whole context
window.
"""
from __future__ import annotations

import numpy as np

from ..types import ScoredChunk


def mmr_select(
    candidates: list[ScoredChunk],
    vectors: dict[str, np.ndarray],
    k: int,
    lambda_mult: float = 0.5,
) -> list[ScoredChunk]:
    if not candidates:
        return []
    pool = list(candidates)
    selected: list[ScoredChunk] = []

    while pool and len(selected) < k:
        best_idx, best_value = 0, -float("inf")
        for i, cand in enumerate(pool):
            relevance = cand.final_score
            if selected:
                cand_vec = vectors.get(cand.chunk.chunk_id)
                sims = [
                    float(np.dot(cand_vec, vectors[s.chunk.chunk_id]))
                    for s in selected
                    if cand_vec is not None and s.chunk.chunk_id in vectors
                ]
                redundancy = max(sims) if sims else 0.0
            else:
                redundancy = 0.0
            value = lambda_mult * relevance - (1 - lambda_mult) * redundancy
            if value > best_value:
                best_idx, best_value = i, value
        selected.append(pool.pop(best_idx))

    return selected
