"""A dependency-light dense encoder: TF-IDF + truncated SVD (LSA).

This is the default backend so the whole pipeline runs fully offline,
with no model download and no API key. It is a legitimate dense-encoder
baseline (LSA), not a mock: it produces real fixed-width vectors and
plugs into the same cosine-similarity vector store as any other
encoder. Swap in `SentenceTransformerEncoder` or `OpenAIEncoder` for
production-grade quality by changing one config value
(`RAG_ENCODER_BACKEND`) — see encoders/__init__.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import BaseEncoder


class TfidfSvdEncoder(BaseEncoder):
    name = "tfidf-svd"

    def __init__(self, dim: int = 256, ngram_range: tuple[int, int] = (1, 2)):
        self.dim = dim
        self._vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=1,
            sublinear_tf=True,
            stop_words="english",
        )
        self._svd: TruncatedSVD | None = None
        self._fitted = False

    def fit(self, corpus: list[str]) -> None:
        if not corpus:
            raise ValueError("Cannot fit an encoder on an empty corpus.")
        tfidf = self._vectorizer.fit_transform(corpus)
        # n_components must be < n_features and < n_samples
        n_components = max(2, min(self.dim, tfidf.shape[1] - 1, tfidf.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._svd.fit(tfidf)
        self.dim = n_components
        self._fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted or self._svd is None:
            raise RuntimeError("TfidfSvdEncoder.fit() must be called before encode().")
        tfidf = self._vectorizer.transform(texts)
        dense = self._svd.transform(tfidf)
        return self._normalize(dense)
