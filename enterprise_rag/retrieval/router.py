"""Query routing across multiple named indexes.

Per the article: "Route each query to the relevant index before
searching," and later, in the latency section: "Queries can fan out to
multiple indexes at once ... so the cost is the slowest index, not the
sum of all of them." `Retriever` (see retriever.py) fans out across the
indexes this router selects, concurrently.

Routing here is a lightweight keyword-overlap classifier against each
index's declared topic keywords — enough to demonstrate the pattern
without a training pipeline. Swap in an embedding-similarity or
LLM-based router for production.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class IndexProfile:
    name: str
    keywords: tuple[str, ...]


class QueryRouter:
    def __init__(self, profiles: list[IndexProfile]):
        self._profiles = profiles

    def route(self, query: str, top_n: int | None = None) -> list[str]:
        q = query.lower()
        if not self._profiles:
            return []
        scored = []
        for profile in self._profiles:
            score = sum(1 for kw in profile.keywords if kw in q)
            scored.append((profile.name, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        # If nothing matched a keyword, fan out to everything rather than
        # guessing wrong and silently returning nothing.
        if all(score == 0 for _, score in scored):
            names = [name for name, _ in scored]
        else:
            names = [name for name, score in scored if score > 0]
        return names[:top_n] if top_n else names
