"""Query cache: exact-match + semantic (cosine-similarity) cache.

Per the article: OpenAI's prompt caching automatically cuts input cost
up to 90% above a 1,024-token minimum (that's an API-side mechanism,
nothing to build), and GPTCache handles semantic caching but its
maintainers "no longer add support for new API or models." So this is a
small, maintained-by-us semantic cache: encode the query, and if a past
query is within `similarity_threshold` cosine similarity, serve its
answer instead of re-running retrieval + generation. TTL and an LRU
entry cap bound memory.

Tenant scoping matters here as much as it does in the vector store: a
cache keyed only on query text would happily serve tenant A's cached
answer to an identical or near-identical query from tenant B, which is
exactly the kind of cross-tenant leak the access-control layer is
supposed to prevent. Every entry therefore carries a `namespace` (the
tenant_id) and both the exact-match and similarity lookups are scoped
to it — a semantic cache is a second copy of the answer, and a second
copy is still subject to the same access control as the first.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .config import SETTINGS


@dataclass
class CacheEntry:
    query: str
    namespace: str
    vector: np.ndarray
    response: object
    created_at: float


class SemanticCache:
    def __init__(
        self,
        similarity_threshold: float | None = None,
        max_entries: int | None = None,
        ttl_seconds: int | None = None,
    ):
        self.similarity_threshold = similarity_threshold or SETTINGS.cache_similarity_threshold
        self.max_entries = max_entries or SETTINGS.cache_max_entries
        self.ttl_seconds = ttl_seconds or SETTINGS.cache_ttl_seconds
        self._entries: OrderedDict[tuple[str, str], CacheEntry] = OrderedDict()

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, e in self._entries.items() if now - e.created_at > self.ttl_seconds]
        for k in expired:
            del self._entries[k]

    def get(self, query: str, query_vector: np.ndarray, namespace: str) -> object | None:
        self._evict_expired()
        key = (namespace, query)
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key].response
        best_score, best_entry = 0.0, None
        for entry in self._entries.values():
            if entry.namespace != namespace:
                continue
            score = float(np.dot(entry.vector, query_vector))
            if score > best_score:
                best_score, best_entry = score, entry
        if best_entry is not None and best_score >= self.similarity_threshold:
            return best_entry.response
        return None

    def put(self, query: str, query_vector: np.ndarray, response: object, namespace: str) -> None:
        key = (namespace, query)
        self._entries[key] = CacheEntry(
            query=query, namespace=namespace, vector=query_vector, response=response, created_at=time.time()
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def clear_namespace(self, namespace: str) -> int:
        keys = [k for k in self._entries if k[0] == namespace]
        for k in keys:
            del self._entries[k]
        return len(keys)
