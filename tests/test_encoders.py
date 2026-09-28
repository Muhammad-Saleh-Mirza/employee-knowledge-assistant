from __future__ import annotations

import numpy as np
import pytest

from enterprise_rag.encoders.tfidf_encoder import TfidfSvdEncoder


def test_encoder_produces_normalized_vectors():
    corpus = [
        "Employees get 20 days of paid time off per year.",
        "Passwords must be rotated every 180 days.",
        "The canary rollout ramps traffic from 5 percent to 100 percent.",
    ]
    encoder = TfidfSvdEncoder(dim=8)
    encoder.fit(corpus)
    vectors = encoder.encode(corpus)
    assert vectors.shape[0] == len(corpus)
    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_encode_before_fit_raises():
    encoder = TfidfSvdEncoder(dim=8)
    with pytest.raises(RuntimeError):
        encoder.encode(["hello"])


def test_similar_texts_score_higher_than_dissimilar():
    corpus = [
        "Employees accrue paid time off (PTO) every calendar year.",
        "PTO accrues over the calendar year for every employee.",
        "The canary rollout ramps production traffic gradually.",
    ]
    encoder = TfidfSvdEncoder(dim=8)
    encoder.fit(corpus)
    vectors = encoder.encode(corpus)
    sim_related = float(np.dot(vectors[0], vectors[1]))
    sim_unrelated = float(np.dot(vectors[0], vectors[2]))
    assert sim_related > sim_unrelated


def test_fit_on_empty_corpus_raises():
    encoder = TfidfSvdEncoder(dim=8)
    with pytest.raises(ValueError):
        encoder.fit([])
