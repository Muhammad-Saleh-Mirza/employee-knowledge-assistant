"""Multi-tenancy and GDPR compliance helpers.

Per the article: "Attach tenant identity to metadata at ingestion and
filter on it at query time. Keep a user-to-chunk mapping so a GDPR
Article 17 erasure cascades through embeddings, cache, and indexes,
with Article 20 export alongside."

Tenant filtering itself lives at the retrieval layer (every search call
takes a tenant id - see retrieval/retriever.py); this module covers what
that layer alone doesn't give you: (1) a durable (tenant, user) -> document
ownership map so an erasure request can find every chunk a user is entitled
to have removed, and (2) cascading that erasure through every store that
holds a copy of the data (object store, vector store, sparse index, cache,
conversation history) rather than just one of them.

Properties worth stating precisely:
  * **Tenant-scoped.** When a `tenant_id` is given, ownership, history and
    cache clearing are all restricted to it, so one tenant's admin cannot
    erase a same-named user belonging to another tenant.
  * **Retry-safe.** Ownership is forgotten *last*. If a step fails midway the
    request can simply be repeated; with the old order the map was dropped
    first and a partial failure left data that could no longer be found.
  * **Idempotent.** Erasing an unknown or already-erased user is a no-op.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .cache import SemanticCache
from .store.base import BaseSparseIndex, BaseVectorStore
from .store.history_store import HistoryStore
from .store.object_store import DocumentObjectStore


class OwnershipStore(Protocol):
    def record(self, user_id: str, doc_id: str, tenant_id: str = "") -> None: ...
    def docs_for(self, user_id: str, tenant_id: str | None = None) -> set[str]: ...
    def forget_user(self, user_id: str, tenant_id: str | None = None) -> int: ...


class InMemoryOwnershipStore:
    """Process-local ownership map (default for the in-memory backend)."""

    def __init__(self) -> None:
        self._owned: dict[tuple[str, str], set[str]] = {}

    def record(self, user_id: str, doc_id: str, tenant_id: str = "") -> None:
        self._owned.setdefault((tenant_id, user_id), set()).add(doc_id)

    def docs_for(self, user_id: str, tenant_id: str | None = None) -> set[str]:
        docs: set[str] = set()
        for (t, u), ids in self._owned.items():
            if u == user_id and (tenant_id is None or t == tenant_id):
                docs |= ids
        return docs

    def forget_user(self, user_id: str, tenant_id: str | None = None) -> int:
        keys = [k for k in self._owned if k[1] == user_id and (tenant_id is None or k[0] == tenant_id)]
        removed = sum(len(self._owned.pop(k)) for k in keys)
        return removed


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
        vector_store: BaseVectorStore,
        sparse_index: BaseSparseIndex,
        history_store: HistoryStore,
        cache: SemanticCache | None = None,
        ownership: OwnershipStore | None = None,
    ):
        self.object_store = object_store
        self.vector_store = vector_store
        self.sparse_index = sparse_index
        self.history_store = history_store
        self.cache = cache
        self.ownership: OwnershipStore = ownership or InMemoryOwnershipStore()

    def record_ownership(self, user_id: str, doc_id: str, tenant_id: str = "") -> None:
        self.ownership.record(user_id, doc_id, tenant_id)

    def erase_user(self, user_id: str, tenant_id: str | None = None) -> ErasureReport:
        doc_ids = self.ownership.docs_for(user_id, tenant_id)
        chunks_removed = 0
        for doc_id in doc_ids:
            chunks_removed += self.vector_store.delete_by_doc(doc_id)
            self.sparse_index.remove_by_doc(doc_id)  # idempotent; no-op when it shares the vector table
            self.object_store.delete(doc_id)

        history_rows_removed = self.history_store.erase_user(user_id, tenant_id)

        cache_cleared = False
        if self.cache is not None:
            # A cached answer may quote erased content. Scope the flush to the tenant when
            # we know it; otherwise flush everything (safe, just less precise).
            if tenant_id is not None:
                self.cache.clear_namespace(tenant_id)
            else:
                self.cache.clear()
            cache_cleared = True

        # Forget ownership only after every store above succeeded, so a failure can be retried.
        self.ownership.forget_user(user_id, tenant_id)

        return ErasureReport(
            user_id=user_id,
            documents_removed=len(doc_ids),
            chunks_removed=chunks_removed,
            history_rows_removed=history_rows_removed,
            cache_cleared=cache_cleared,
        )

    def export_user(self, user_id: str, tenant_id: str | None = None) -> dict:
        doc_ids = self.ownership.docs_for(user_id, tenant_id)
        documents = [self.object_store.get(d) for d in doc_ids]
        return {
            "user_id": user_id,
            "documents": [d.__dict__ for d in documents if d is not None],
            "conversation_history": self.history_store.export_user(user_id, tenant_id),
        }
