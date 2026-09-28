from __future__ import annotations

import numpy as np

from enterprise_rag.retrieval.autocut import autocut
from enterprise_rag.retrieval.hybrid import fuse
from enterprise_rag.retrieval.mmr import mmr_select
from enterprise_rag.types import Chunk, ScoredChunk


def _chunk(cid: str, text: str = "x") -> Chunk:
    return Chunk(chunk_id=cid, doc_id="d", tenant_id="acme", text=text)


def test_fuse_combines_dense_and_sparse_and_ranks_by_alpha():
    c1, c2, c3 = _chunk("c1"), _chunk("c2"), _chunk("c3")
    dense = [(c1, 0.9), (c2, 0.5), (c3, 0.1)]
    sparse = [(c2, 5.0), (c3, 4.0), (c1, 0.5)]

    fused = fuse(dense, sparse, alpha=1.0)  # alpha=1 -> pure dense ranking
    assert [sc.chunk.chunk_id for sc in fused][0] == "c1"

    fused_sparse_heavy = fuse(dense, sparse, alpha=0.0)  # alpha=0 -> pure sparse ranking
    assert [sc.chunk.chunk_id for sc in fused_sparse_heavy][0] == "c2"


def test_fuse_handles_chunk_present_in_only_one_side():
    c1, c2 = _chunk("c1"), _chunk("c2")
    dense = [(c1, 0.8)]
    sparse = [(c2, 3.0)]
    fused = fuse(dense, sparse, alpha=0.5)
    ids = {sc.chunk.chunk_id for sc in fused}
    assert ids == {"c1", "c2"}


def test_mmr_prefers_diverse_candidates_over_near_duplicates():
    # c1 and c2 are near-identical vectors (would be redundant); c3 is different.
    vectors = {
        "c1": np.array([1.0, 0.0]),
        "c2": np.array([0.99, 0.01]) / np.linalg.norm([0.99, 0.01]),
        "c3": np.array([0.0, 1.0]),
    }
    candidates = [
        ScoredChunk(chunk=_chunk("c1"), fused_score=1.0),
        ScoredChunk(chunk=_chunk("c2"), fused_score=0.95),
        ScoredChunk(chunk=_chunk("c3"), fused_score=0.5),
    ]
    selected = mmr_select(candidates, vectors, k=2, lambda_mult=0.3)  # weight diversity heavily
    ids = [sc.chunk.chunk_id for sc in selected]
    assert ids[0] == "c1"  # highest relevance always picked first
    assert "c3" in ids  # diversity should pull in the dissimilar candidate over the near-duplicate


def test_autocut_truncates_at_score_discontinuity():
    scores = [0.95, 0.93, 0.90, 0.10, 0.08, 0.05]
    candidates = [ScoredChunk(chunk=_chunk(f"c{i}"), fused_score=s) for i, s in enumerate(scores)]
    result = autocut(candidates, jumps=1)
    assert len(result) == 3  # cuts right before the big drop from 0.90 -> 0.10


def test_autocut_returns_all_when_no_sharp_drop():
    scores = [0.5, 0.48, 0.46, 0.44]
    candidates = [ScoredChunk(chunk=_chunk(f"c{i}"), fused_score=s) for i, s in enumerate(scores)]
    result = autocut(candidates, jumps=1)
    assert len(result) == len(candidates)
