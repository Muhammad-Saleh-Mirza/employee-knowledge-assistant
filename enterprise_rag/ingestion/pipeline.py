"""Ingestion pipeline: load -> chunk -> embed -> index, writing to every
store the indexer is responsible for (per the article's "indexer maps
chunks to locations and handles creation, updates, and deletion"):
object store for source documents, vector store + sparse index for
retrieval, and the compliance manager's user/tenant ownership map for
GDPR cascades.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..compliance import ComplianceManager
from ..encoders.base import BaseEncoder
from ..retrieval.retriever import Retriever
from ..retrieval.sparse_index import SparseIndex
from ..store.object_store import DocumentObjectStore
from ..store.vector_store import VectorStore
from ..types import Chunk, Document
from .chunking import paragraph_chunk


@dataclass
class IngestionReport:
    documents_ingested: int
    chunks_created: int


class IngestionPipeline:
    def __init__(
        self,
        encoder: BaseEncoder,
        vector_store: VectorStore,
        sparse_index: SparseIndex,
        object_store: DocumentObjectStore,
        retriever: Retriever | None = None,
        compliance: ComplianceManager | None = None,
    ):
        self.encoder = encoder
        self.vector_store = vector_store
        self.sparse_index = sparse_index
        self.object_store = object_store
        self.retriever = retriever
        self.compliance = compliance
        self._encoder_fitted = False

    def ingest(self, documents: list[Document], owner_user_id: str | None = None) -> IngestionReport:
        all_chunks: list[Chunk] = []
        for doc in documents:
            self.object_store.put(doc)
            chunks = paragraph_chunk(doc)
            all_chunks.extend(chunks)
            if self.compliance is not None and owner_user_id:
                self.compliance.record_ownership(owner_user_id, doc.doc_id)

        if not all_chunks:
            return IngestionReport(documents_ingested=len(documents), chunks_created=0)

        embedding_texts = [c.embedding_text for c in all_chunks]

        # The TF-IDF/SVD encoder needs a corpus to fit its vocabulary and
        # projection; API-backed encoders no-op `fit`. Fitting happens once,
        # on the first ingest call, so later incremental ingests reuse the
        # same vector space instead of silently drifting it.
        if not self._encoder_fitted:
            self.encoder.fit(embedding_texts)
            self._encoder_fitted = True

        vectors = self.encoder.encode(embedding_texts)
        self.vector_store.upsert(all_chunks, vectors)
        self.sparse_index.add(all_chunks)

        if self.retriever is not None:
            self.retriever.register_vectors([c.chunk_id for c in all_chunks], vectors)

        return IngestionReport(documents_ingested=len(documents), chunks_created=len(all_chunks))
