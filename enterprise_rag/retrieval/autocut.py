"""Autocut: truncate a ranked result list at score discontinuities,
mirroring Weaviate's `autocut`. Instead of always returning a fixed k,
cut after the n-th large drop in score so a query with three strong
matches doesn't get padded out with weak ones (or vice versa).
"""
from __future__ import annotations

from ..types import ScoredChunk


def autocut(results: list[ScoredChunk], jumps: int = 1) -> list[ScoredChunk]:
    if len(results) <= 1:
        return results
    scores = [r.final_score for r in results]
    gaps = [scores[i] - scores[i + 1] for i in range(len(scores) - 1)]
    if not gaps:
        return results
    mean_gap = sum(gaps) / len(gaps)
    threshold = max(mean_gap * 2, 1e-6)

    cut_points = [i for i, gap in enumerate(gaps) if gap > threshold]
    if len(cut_points) < jumps:
        return results
    cut_at = cut_points[jumps - 1] + 1
    return results[:cut_at]
