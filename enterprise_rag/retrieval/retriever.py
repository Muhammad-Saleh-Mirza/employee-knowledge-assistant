"""Retriever: ties encoder, vector store, sparse index, fusion, MMR and
autocut together behind one call, and fans dense + sparse search out
concurrently.

Latency-budget note from the article: "Queries can fan out to multiple
indexes at once ... so the cost is the slowest index, not the sum of
all of them." Dense and sparse search are independent I/O-bound calls
here, so `retrieve()` runs them with `asyncio.gather` instead of
sequentially — the pipeline (see pipeline.py) awaits the max of the two,
not their sum.

Access control: identity's tenant_id is applied as a **pre-filter**
before scoring, i.e. a document belonging to another tenant is never
even scored, let alone returned — this is the "identity becomes the
metadata filter" pattern, enforced at the lowest layer rather than
trusted to a prompt instruction.
"""
from __future__ import annotations

import asyncio


from ..config import SETTINGS
from ..encoders.base import BaseEncoder
from ..types import Chunk, Identity, ScoredChunk
from .autocut import autocut
from .hybrid import fuse
from .mmr import mmr_select
from ..store.base import BaseSparseIndex, BaseVectorStore


class Retriever:
    def __init__(self, encoder: BaseEncoder, vector_store: BaseVectorStore, sparse_index: BaseSparseIndex):
        self.encoder = encoder
        self.vector_store = vector_store
        self.sparse_index = sparse_index

    def register_vectors(self, chunk_ids: list[str], vectors) -> None:
        """Deprecated no-op kept for API compatibility: MMR now reads vectors
        from the vector store itself (`get_vectors`), so retrieval is correct
        after a restart and across processes - an in-memory side map was not."""
        return None

    async def retrieve(
        self,
        query: str,
        identity: Identity,
        use_mmr: bool = True,
        use_autocut: bool = False,
        category_filter: set[str] | None = None,
    ) -> list[ScoredChunk]:
        cfg = SETTINGS.retrieval

        def tenant_filter(chunk: Chunk) -> bool:
            if chunk.tenant_id != identity.tenant_id:
                return False
            if category_filter and chunk.metadata.get("category") not in category_filter:
                return False
            return True

        query_vector = self.encoder.encode_query([query])[0]

        # `tenant_id` / `categories` are passed as structured arguments so SQL-backed
        # stores can filter in the WHERE clause; `tenant_filter` stays as a second,
        # defence-in-depth check applied to whatever comes back.
        dense_task = asyncio.to_thread(
            self.vector_store.search, query_vector, cfg.top_k_dense, tenant_filter,
            tenant_id=identity.tenant_id, categories=category_filter,
        )
        sparse_task = asyncio.to_thread(
            self.sparse_index.search, query, cfg.top_k_sparse, tenant_filter,
            tenant_id=identity.tenant_id, categories=category_filter,
        )
        dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)

        fused = fuse(dense_results, sparse_results, alpha=cfg.fusion_alpha)

        if use_mmr and fused:
            vectors = await asyncio.to_thread(
                self.vector_store.get_vectors, [sc.chunk.chunk_id for sc in fused]
            )
            fused = mmr_select(
                fused, vectors, k=min(len(fused), cfg.max_context_chunks * 2), lambda_mult=cfg.mmr_lambda
            )
        if use_autocut and fused:
            fused = autocut(fused, jumps=cfg.autocut_jumps)

        return fused
