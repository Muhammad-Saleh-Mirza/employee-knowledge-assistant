from __future__ import annotations

import numpy as np

from enterprise_rag.cache import SemanticCache


def test_exact_match_hit_within_namespace():
    cache = SemanticCache(similarity_threshold=0.99)
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    cache.put("hello", vec, response="world", namespace="acme")
    assert cache.get("hello", vec, namespace="acme") == "world"


def test_cache_is_scoped_per_tenant():
    """Regression test for a real bug found while building this: a cache
    keyed only on query text served tenant A's cached answer to tenant B
    for an identical query string. Every entry must be namespaced by
    tenant so a second copy of the answer is still access-controlled.
    """
    cache = SemanticCache(similarity_threshold=0.99)
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    cache.put("How many PTO days do I get?", vec, response="acme-answer", namespace="acme")

    assert cache.get("How many PTO days do I get?", vec, namespace="globex") is None
    assert cache.get("How many PTO days do I get?", vec, namespace="acme") == "acme-answer"


def test_semantic_hit_above_threshold():
    cache = SemanticCache(similarity_threshold=0.9)
    v1 = np.array([1.0, 0.0], dtype=np.float32)
    v2 = np.array([0.95, np.sqrt(1 - 0.95**2)], dtype=np.float32)  # cosine sim ~0.95 with v1
    cache.put("original query", v1, response="answer", namespace="acme")
    assert cache.get("a different but similar phrasing", v2, namespace="acme") == "answer"


def test_semantic_miss_below_threshold():
    cache = SemanticCache(similarity_threshold=0.9)
    v1 = np.array([1.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0], dtype=np.float32)  # orthogonal, similarity 0
    cache.put("original query", v1, response="answer", namespace="acme")
    assert cache.get("totally different query", v2, namespace="acme") is None


def test_lru_eviction_respects_max_entries():
    cache = SemanticCache(similarity_threshold=0.99, max_entries=2)
    for i in range(3):
        cache.put(f"q{i}", np.array([float(i), 1.0], dtype=np.float32), response=i, namespace="acme")
    assert len(cache) == 2


def test_clear_namespace_only_removes_that_tenant():
    cache = SemanticCache(similarity_threshold=0.99)
    vec = np.array([1.0, 0.0], dtype=np.float32)
    cache.put("q", vec, response="a", namespace="acme")
    cache.put("q", vec, response="g", namespace="globex")
    cache.clear_namespace("acme")
    assert cache.get("q", vec, namespace="acme") is None
    assert cache.get("q", vec, namespace="globex") == "g"
