"""Vector store: in-memory cosine similarity index with metadata filtering.

Production note (from the article's vector-database section): HNSW
(Milvus/pgvector/Weaviate's default graph index, M=30/efConstruction=360
in Milvus) or DiskANN for on-disk billion-scale search are the real
answers at scale. This project uses an exact brute-force numpy index —
correct, dependency-light, and fast enough for a demo corpus — behind
the *same* `VectorStore` interface an HNSW-backed implementation would
expose, so swapping in `hnswlib`/Milvus later touches one class, not the
retrieval pipeline built on top of it.

Filtering strategy: metadata (tenant_id, access-control tags) is applied
as a **pre-filter** on the candidate id set before the similarity search
runs. The article flags that pre-filtering can miss results when the
filtered set is small relative to the requested k, and that
ACORN-style predicate-aware traversal (Weaviate's default HNSW filter
strategy since v1.34) is how production systems avoid that at scale.
Brute-force search sidesteps the problem entirely (we always scan every
surviving candidate), so it's called out here rather than silently
"solved" — an HNSW-backed swap-in would need to make the same
ACORN-vs-pre-filter tradeoff explicitly.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from ..types import Chunk
from .base import BaseVectorStore


@dataclass
class _Entry:
    chunk: Chunk
    vector: np.ndarray


class VectorStore(BaseVectorStore):
    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors must have the same length")
        for chunk, vector in zip(chunks, vectors):
            self._entries[chunk.chunk_id] = _Entry(chunk=chunk, vector=vector)

    def delete(self, chunk_ids: list[str]) -> int:
        removed = 0
        for cid in chunk_ids:
            if self._entries.pop(cid, None) is not None:
                removed += 1
        return removed

    def delete_by_doc(self, doc_id: str) -> int:
        ids = [cid for cid, e in self._entries.items() if e.chunk.doc_id == doc_id]
        return self.delete(ids)

    def __len__(self) -> int:
        return len(self._entries)

    def get_vectors(self, chunk_ids: list[str]) -> dict[str, np.ndarray]:
        return {cid: self._entries[cid].vector for cid in chunk_ids if cid in self._entries}

    def count_for_tenant(self, tenant_id: str) -> int:
        return sum(1 for e in self._entries.values() if e.chunk.tenant_id == tenant_id)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        metadata_filter: Callable[[Chunk], bool] | None = None,
        *,
        tenant_id: str | None = None,
        categories: Iterable[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not self._entries:
            return []
        candidates = list(self._entries.values())
        if tenant_id is not None:
            candidates = [e for e in candidates if e.chunk.tenant_id == tenant_id]
        if categories:
            wanted = set(categories)
            candidates = [e for e in candidates if e.chunk.metadata.get("category") in wanted]
        if metadata_filter is not None:
            candidates = [e for e in candidates if metadata_filter(e.chunk)]
        if not candidates:
            return []
        matrix = np.stack([e.vector for e in candidates])
        scores = matrix @ query_vector  # vectors are pre-normalized -> cosine similarity
        order = np.argsort(-scores)[:top_k]
        return [(candidates[i].chunk, float(scores[i])) for i in order]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._entries, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self._entries = pickle.load(f)
