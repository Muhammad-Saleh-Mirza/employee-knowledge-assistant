"""Standard retrieval metrics: Hit@K, MRR@10, nDCG@5. The article cites
these explicitly as what to score on a domain gold set instead of
trusting MTEB leaderboard numbers.
"""
from __future__ import annotations

import math


def hit_at_k(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    return 1.0 if any(d in relevant_doc_ids for d in ranked_doc_ids[:k]) else 0.0


def reciprocal_rank(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int = 10) -> float:
    for i, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int = 5) -> float:
    """nDCG@k over a ranked list of *unique* document ids with binary
    relevance. Callers must dedupe a per-chunk ranking to per-document
    first (see eval/run_eval.py's `_dedupe_preserve_order`) — scoring a
    list with repeats lets one relevant document occupying several ranks
    inflate DCG past its own IDCG.
    """
    if len(ranked_doc_ids) != len(set(ranked_doc_ids)):
        raise ValueError("ndcg_at_k requires a de-duplicated ranked_doc_ids list")

    dcg = 0.0
    for i, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        relevance = 1.0 if doc_id in relevant_doc_ids else 0.0
        dcg += relevance / math.log2(i + 1)

    ideal_hits = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    score = dcg / idcg if idcg > 0 else 0.0
    assert 0.0 <= score <= 1.0 + 1e-9, f"nDCG@{k} out of bounds: {score}"
    return score
