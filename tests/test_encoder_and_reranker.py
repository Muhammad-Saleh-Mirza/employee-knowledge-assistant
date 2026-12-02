"""Sentence-transformers encoder and cross-encoder reranker.

Two layers:
  * Pure-logic tests (prefix resolution, reranker scoring/ordering with a stub
    model) always run.
  * Real-library tests build tiny randomly-initialised models on disk, so they
    exercise the actual sentence-transformers code paths (load, batch, pool,
    predict) with no network. They assert mechanics, never semantic quality, and
    are skipped when sentence-transformers / torch are not installed.
"""
from __future__ import annotations

import threading

import numpy as np
import pytest

from enterprise_rag.encoders.sentence_transformer_encoder import resolve_prefixes
from enterprise_rag.retrieval.reranker import CrossEncoderReranker, LexicalReranker, get_reranker
from enterprise_rag.types import Chunk, ScoredChunk


# ------------------------------------------------------------------ prefix resolution

@pytest.mark.parametrize(
    "model, expected",
    [
        ("BAAI/bge-small-en-v1.5", ("Represent this sentence for searching relevant passages: ", "")),
        ("BAAI/bge-m3", ("", "")),
        ("intfloat/e5-base-v2", ("query: ", "passage: ")),
        ("nomic-ai/nomic-embed-text-v1.5", ("search_query: ", "search_document: ")),
        ("sentence-transformers/all-MiniLM-L6-v2", ("", "")),
    ],
)
def test_known_model_families_get_the_right_prefixes(model, expected):
    assert resolve_prefixes(model, None, None) == expected


def test_explicit_prefix_overrides_detection_even_when_empty():
    assert resolve_prefixes("BAAI/bge-small-en-v1.5", "", None) == ("", "")
    assert resolve_prefixes("all-MiniLM-L6-v2", "q: ", "d: ") == ("q: ", "d: ")


# ------------------------------------------------------------------ reranker logic (stub model)

class _StubCrossEncoder:
    """Scores a (query, passage) pair by how many times 'relevant' appears in the passage."""

    def __init__(self):
        self.seen_pairs: list[tuple[str, str]] = []

    def predict(self, pairs, batch_size=None, show_progress_bar=False, convert_to_numpy=True):
        self.seen_pairs.extend(pairs)
        return np.array([float(p[1].count("relevant")) * 4.0 - 2.0 for p in pairs])  # raw logits


def _stub_reranker(**kw) -> tuple[CrossEncoderReranker, _StubCrossEncoder]:
    r = CrossEncoderReranker.__new__(CrossEncoderReranker)  # skip __init__: no model download
    stub = _StubCrossEncoder()
    r._model, r._lock = stub, threading.Lock()
    r.batch_size, r.max_candidates, r.blend = 8, kw.get("max_candidates", 20), kw.get("blend", 0.0)
    return r, stub


def _cands(n: int, relevant_idx: set[int]) -> list[ScoredChunk]:
    return [
        ScoredChunk(
            chunk=Chunk(f"c{i}", "d", "t", "relevant " * 3 if i in relevant_idx else "filler text"),
            fused_score=1.0 - i * 0.01,  # first stage prefers low indices
        )
        for i in range(n)
    ]


def test_cross_encoder_reorders_by_its_own_score_not_first_stage():
    r, _ = _stub_reranker()
    out = r.rerank("q", _cands(10, relevant_idx={7, 9}), top_n=3)
    assert [c.chunk.chunk_id for c in out[:2]] == ["c7", "c9"]  # promoted from ranks 8 and 10
    assert len(out) == 3


def test_cross_encoder_scores_are_probabilities_and_sorted():
    r, _ = _stub_reranker()
    out = r.rerank("q", _cands(6, {2}), top_n=6)
    scores = [c.rerank_score for c in out]
    assert all(0.0 <= s <= 1.0 for s in scores) and scores == sorted(scores, reverse=True)


def test_cross_encoder_caps_work_at_max_candidates():
    r, stub = _stub_reranker(max_candidates=5)
    out = r.rerank("q", _cands(50, {40}), top_n=3)
    assert len(stub.seen_pairs) == 5  # latency stays bounded however many candidates arrive
    assert "c40" not in {c.chunk.chunk_id for c in out}  # beyond the cap, by design


def test_cross_encoder_top_n_larger_than_cap_still_scores_enough():
    r, stub = _stub_reranker(max_candidates=2)
    assert len(r.rerank("q", _cands(10, set()), top_n=4)) == 4
    assert len(stub.seen_pairs) == 4


def test_blend_pulls_the_order_back_towards_the_first_stage():
    pure, _ = _stub_reranker(blend=0.0)
    blended, _ = _stub_reranker(blend=1.0)
    assert pure.rerank("q", _cands(10, {9}), top_n=1)[0].chunk.chunk_id == "c9"
    assert blended.rerank("q", _cands(10, {9}), top_n=1)[0].chunk.chunk_id == "c0"


def test_empty_candidates_return_empty():
    r, stub = _stub_reranker()
    assert r.rerank("q", [], top_n=3) == [] and stub.seen_pairs == []


def test_get_reranker_backends():
    assert isinstance(get_reranker("lexical"), LexicalReranker)
    with pytest.raises(ValueError):
        get_reranker("nonsense")


# ------------------------------------------------------------------ real library, tiny models

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("transformers")
    from tests.tiny_models import build_tiny_bi_encoder, build_tiny_cross_encoder

    root = tmp_path_factory.mktemp("tiny-models")
    return {"bi": str(build_tiny_bi_encoder(root)), "cross": str(build_tiny_cross_encoder(root))}


def test_encoder_outputs_unit_float32_vectors(tiny):
    from enterprise_rag.encoders.sentence_transformer_encoder import SentenceTransformerEncoder

    enc = SentenceTransformerEncoder(tiny["bi"], batch_size=2)
    vecs = enc.encode_documents(["leave policy", "expense report", "paid days", "the", "query passage"])
    assert vecs.shape == (5, enc.dim) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert enc.encode_query([]).shape == (0, enc.dim)
    assert enc.stateless is True
    enc.warmup()


def test_query_prefix_changes_only_the_query_side(tiny):
    from enterprise_rag.encoders.sentence_transformer_encoder import SentenceTransformerEncoder

    plain = SentenceTransformerEncoder(tiny["bi"], query_prefix="", document_prefix="")
    prefixed = SentenceTransformerEncoder(tiny["bi"], query_prefix="query: ", document_prefix="")
    text = ["paid leave policy"]
    assert not np.allclose(plain.encode_query(text), prefixed.encode_query(text))
    assert np.allclose(plain.encode_documents(text), prefixed.encode_documents(text))


def test_matryoshka_truncation_shrinks_dimension(tiny):
    from enterprise_rag.encoders.sentence_transformer_encoder import SentenceTransformerEncoder

    enc = SentenceTransformerEncoder(tiny["bi"], truncate_dim=8)
    assert enc.dim == 8 and enc.encode_query(["x"]).shape == (1, 8)


def test_real_cross_encoder_scores_and_respects_limits(tiny):
    r = CrossEncoderReranker(tiny["cross"], batch_size=4, max_candidates=12)
    cands = _cands(30, {1})
    out = r.rerank("paid leave policy", cands, top_n=5)
    assert len(out) == 5 and all(0.0 <= c.rerank_score <= 1.0 for c in out)
    assert sum(c.rerank_score is not None for c in cands) == 12  # only the capped pool was scored
    r.warmup()


# ------------------------------------------------------------------ pipeline wiring

@pytest.mark.asyncio
async def test_pipeline_uses_document_path_to_index_and_query_path_to_search(tmp_path):
    from enterprise_rag.bootstrap import build_system, seed_demo_tenants
    from tests.fakes import RecordingAsymmetricEncoder

    encoder = RecordingAsymmetricEncoder()
    system = build_system(encoder=encoder, vector_backend="memory", index_dir=tmp_path)
    try:
        keys = seed_demo_tenants(system)
        assert set(encoder.calls) == {"documents"}  # ingestion never uses the query path
        encoder.calls.clear()

        identity = system.authenticator.authenticate(keys["acme"])
        response = await system.pipeline.answer("How many days of PTO do employees get?", identity)
        assert "20 days" in response.answer
        assert "query" in encoder.calls and "documents" not in encoder.calls
        assert "untyped" not in encoder.calls  # nothing falls back to the ambiguous encode()
    finally:
        system.close()


def test_cross_encoder_clamps_max_length_to_the_models_position_limit(tiny):
    """Regression: SETTINGS asks for 384 tokens but this model only has 128 position
    embeddings; before clamping, scoring a long chunk crashed the forward pass."""
    r = CrossEncoderReranker(tiny["cross"], max_length=384)
    assert r.max_length == 128
    long_chunk = ScoredChunk(chunk=Chunk("long", "d", "t", "paid leave policy " * 200), fused_score=1.0)
    short_chunk = ScoredChunk(chunk=Chunk("short", "d", "t", "paid leave"), fused_score=0.5)
    out = r.rerank("paid leave policy", [long_chunk, short_chunk], top_n=2)
    assert {c.chunk.chunk_id for c in out} == {"long", "short"}
