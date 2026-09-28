from __future__ import annotations

from enterprise_rag.rewriter import rewrite_query


def test_clear_query_is_not_rewritten():
    result = rewrite_query("What is Acme's parental leave policy?")
    assert not result.rewritten
    assert result.rewritten_query == result.original_query
    assert result.subqueries == []


def test_vague_query_triggers_rewrite():
    result = rewrite_query("Compare features of both.", history_entities=["platinum card", "gold card"])
    assert result.rewritten
    assert "platinum card" in result.rewritten_query or "gold card" in result.rewritten_query


def test_comparison_query_decomposes_regardless_of_confidence():
    result = rewrite_query("Compare Acme's PTO policy and parental leave policy.")
    assert result.rewritten  # decomposition alone should mark this as rewritten
    assert len(result.subqueries) >= 2


def test_low_confidence_without_history_entities_falls_back_gracefully():
    result = rewrite_query("What about it?", has_history=True)
    # no history_entities provided -> can't resolve "it", but must not crash
    # and should still report low confidence
    assert result.confidence < 0.6


def test_force_always_rewrites():
    result = rewrite_query("A perfectly clear and specific query about PTO days", force=True)
    assert result.rewritten
