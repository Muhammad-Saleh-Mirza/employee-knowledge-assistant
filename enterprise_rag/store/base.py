"""Storage interfaces.

The retrieval pipeline only ever talks to these two interfaces, so the
in-memory implementations (zero-dependency, used by tests and the default
`docker compose` profile) and the Postgres/pgvector implementations
(durable, indexed, multi-process safe) are interchangeable.

Filtering contract
------------------
Tenant isolation is the one filter that must never be skipped, so it is a
first-class argument (`tenant_id`) rather than something buried in a Python
callable. SQL-backed stores push `tenant_id` / `categories` into the WHERE
clause so another tenant's rows are never scored at all. The legacy
`metadata_filter` callable is still honoured by every store as a second,
defence-in-depth check on whatever comes back.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from typing import Callable, Iterable

import numpy as np

from ..types import Chunk

MetadataFilter = Callable[[Chunk], bool]


class BaseVectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def delete(self, chunk_ids: list[str]) -> int: ...

    @abstractmethod
    def delete_by_doc(self, doc_id: str) -> int: ...

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        metadata_filter: MetadataFilter | None = None,
        *,
        tenant_id: str | None = None,
        categories: Iterable[str] | None = None,
    ) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def get_vectors(self, chunk_ids: list[str]) -> dict[str, np.ndarray]:
        """Stored vectors for the given chunks (MMR needs them to measure
        redundancy between candidates). Unknown ids are simply absent."""

    @abstractmethod
    def __len__(self) -> int: ...

    def count_for_tenant(self, tenant_id: str) -> int:
        """Number of chunks a tenant owns. Used to make demo seeding idempotent."""
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - optional hook
        return None


class BaseSparseIndex(ABC):
    @abstractmethod
    def add(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def remove_by_doc(self, doc_id: str) -> None: ...

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 20,
        metadata_filter: MetadataFilter | None = None,
        *,
        tenant_id: str | None = None,
        categories: Iterable[str] | None = None,
    ) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def vocabulary(self, tenant_id: str) -> Counter:
        """Term frequencies for one tenant (used for spelling correction)."""
