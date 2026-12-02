"""Sparse (BM25) index — the other half of hybrid search."""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Iterable

from rank_bm25 import BM25Okapi

from ..store.base import BaseSparseIndex
from ..types import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class SparseIndex(BaseSparseIndex):
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        self._vocab_by_tenant: dict[str, Counter] = {}

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        corpus = [tokenize(c.embedding_text) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._vocab_by_tenant = {}
        for chunk, tokens in zip(self._chunks, corpus):
            self._vocab_by_tenant.setdefault(chunk.tenant_id, Counter()).update(tokens)

    def vocabulary(self, tenant_id: str) -> Counter:
        """Term frequencies for one tenant's chunks (used for spell correction)."""
        return self._vocab_by_tenant.get(tenant_id, Counter())

    def add(self, chunks: list[Chunk]) -> None:
        """Rebuild with the new chunks appended. BM25Okapi has no incremental
        update API; for a demo-scale corpus a full rebuild is cheap and
        correct. At production scale, swap for an inverted index service
        (e.g. Elasticsearch/OpenSearch) that supports incremental writes.
        """
        self.build(self._chunks + chunks)

    def remove_by_doc(self, doc_id: str) -> None:
        self.build([c for c in self._chunks if c.doc_id != doc_id])

    def search(
        self,
        query: str,
        top_k: int = 20,
        metadata_filter: Callable[[Chunk], bool] | None = None,
        *,
        tenant_id: str | None = None,
        categories: Iterable[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if self._bm25 is None or not self._chunks:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            ((chunk, float(score)) for chunk, score in zip(self._chunks, scores)),
            key=lambda pair: pair[1],
            reverse=True,
        )
        if tenant_id is not None:
            ranked = [pair for pair in ranked if pair[0].tenant_id == tenant_id]
        if categories:
            wanted = set(categories)
            ranked = [pair for pair in ranked if pair[0].metadata.get("category") in wanted]
        if metadata_filter is not None:
            ranked = [pair for pair in ranked if metadata_filter(pair[0])]
        return ranked[:top_k]
