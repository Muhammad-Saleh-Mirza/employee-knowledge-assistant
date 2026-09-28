"""Multi-tenancy and GDPR compliance helpers.

Per the article: "Attach tenant identity to metadata at ingestion and
filter on it at query time. Keep a user-to-chunk mapping so a GDPR
Article 17 erasure cascades through embeddings, cache, and indexes,
with Article 20 export alongside."

Tenant filtering itself lives at the retrieval layer (every search call
takes a tenant predicate — see retrieval/retriever.py); this module
covers the two things that layer alone doesn't give you: (1) a
user-to-document mapping so an erasure request can find every chunk a
user is entitled to have removed, even though chunks aren't indexed by
user, and (2) cascading that erasure through every store that holds a
copy of the data (object store, vector store, sparse index, cache,
conversation history) rather than just one of them.
"""
from __future__ import annotations

from dataclasses import dataclass

from .cache import SemanticCache
from .retrieval.sparse_index import SparseIndex
from .store.history_store import HistoryStore
from .store.object_store import DocumentObjectStore
from .store.vector_store import VectorStore


@dataclass
class ErasureReport:
    user_id: str
    documents_removed: int
    chunks_removed: int
    history_rows_removed: int
    cache_cleared: bool


class ComplianceManager:
    """Owns the user->document mapping and performs cascading erasure."""

    def __init__(
        self,
        object_store: DocumentObjectStore,
        vector_store: VectorStore,
        sparse_index: SparseIndex,
        history_store: HistoryStore,
        cache: SemanticCache | None = None,
    ):
        self.object_store = object_store
        self.vector_store = vector_store
        self.sparse_index = sparse_index
        self.history_store = history_store
        self.cache = cache
        self._user_to_docs: dict[str, set[str]] = {}

    def record_ownership(self, user_id: str, doc_id: str) -> None:
        self._user_to_docs.setdefault(user_id, set()).add(doc_id)

    def erase_user(self, user_id: str) -> ErasureReport:
        doc_ids = self._user_to_docs.pop(user_id, set())
        chunks_removed = 0
        for doc_id in doc_ids:
            chunks_removed += self.vector_store.delete_by_doc(doc_id)
            self.sparse_index.remove_by_doc(doc_id)
            self.object_store.delete(doc_id)

        history_rows_removed = self.history_store.erase_user(user_id)

        cache_cleared = False
        if self.cache is not None:
            self.cache.clear()  # a real system would scope this per-user, not flush globally
            cache_cleared = True

        return ErasureReport(
            user_id=user_id,
            documents_removed=len(doc_ids),
            chunks_removed=chunks_removed,
            history_rows_removed=history_rows_removed,
            cache_cleared=cache_cleared,
        )

    def export_user(self, user_id: str) -> dict:
        doc_ids = self._user_to_docs.get(user_id, set())
        documents = [self.object_store.get(d) for d in doc_ids]
        return {
            "user_id": user_id,
            "documents": [d.__dict__ for d in documents if d is not None],
            "conversation_history": self.history_store.export_user(user_id),
        }
