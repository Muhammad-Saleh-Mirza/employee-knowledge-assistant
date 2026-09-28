from __future__ import annotations

import pytest

from enterprise_rag.eval.metrics import hit_at_k, ndcg_at_k, reciprocal_rank


def test_hit_at_k_true_when_relevant_doc_in_window():
    assert hit_at_k(["a", "b", "c"], {"b"}, k=3) == 1.0
    assert hit_at_k(["a", "b", "c"], {"z"}, k=3) == 0.0


def test_hit_at_k_respects_k():
    assert hit_at_k(["a", "b", "c"], {"c"}, k=2) == 0.0
    assert hit_at_k(["a", "b", "c"], {"c"}, k=3) == 1.0


def test_reciprocal_rank_scores_by_position():
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0


def test_ndcg_perfect_ranking_scores_one():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)


def test_ndcg_is_bounded_zero_to_one():
    # regression test: an earlier version scored > 1.0 when the caller
    # passed a ranking with duplicate doc ids (multiple chunks from the
    # same document), because each occurrence counted as a fresh hit
    # against an IDCG computed for only one relevant document.
    score = ndcg_at_k(["a", "b", "c", "d", "e"], {"a"}, k=5)
    assert 0.0 <= score <= 1.0


def test_ndcg_rejects_duplicate_doc_ids():
    with pytest.raises(ValueError):
        ndcg_at_k(["a", "a", "b"], {"a"}, k=3)


def test_ndcg_worst_ranking_scores_less_than_best():
    best = ndcg_at_k(["a", "b", "c"], {"a"}, k=3)
    worst = ndcg_at_k(["c", "b", "a"], {"a"}, k=3)
    assert worst < best
