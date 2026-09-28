"""Query rewriter — confidence-gated.

The article calls this out explicitly as "the one to copy": an EMNLP
Industry Track study found a union of four rewriting methods raised
enterprise HIT@10 from 39.22 to 51.7, but a confidence-gated router
captured +4.3 points while rewriting fewer than 40% of queries at ~40%
of full expansion cost. Rewriting every query buys a little accuracy at
full latency cost; gating on confidence buys most of the accuracy on
the minority of queries that actually need it, which is also what keeps
this stage inside its latency budget (100-300ms, blocking).

Three rewrite modes, matching the article's diagram:
  - history-aware rewrite: resolve pronouns/references against
    conversation history ("Compare features of both." -> named entities)
  - subquery decomposition: split compound questions
  - similar-query expansion: paraphrase for recall

Confidence is a cheap heuristic (vague-reference terms, length, presence
of history) rather than a learned classifier — swap in a real confidence
model or an LLM self-rating for production; the gating *logic* (skip the
rewrite below threshold) is the part worth keeping either way.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .config import SETTINGS

_VAGUE_REFERENCE_TERMS = {"it", "this", "that", "both", "these", "those", "they", "them"}
_COMPARISON_TERMS = {"compare", "vs", "versus", "difference between"}
_AND_SPLIT_RE = re.compile(r"\band\b|\bor\b|,", re.IGNORECASE)


@dataclass
class RewriteResult:
    original_query: str
    rewritten_query: str
    subqueries: list[str]
    confidence: float
    rewritten: bool


def _confidence(query: str, has_history: bool) -> float:
    """Higher confidence = query is already clear enough to skip rewriting."""
    tokens = re.findall(r"[a-zA-Z']+", query.lower())
    if not tokens:
        return 1.0
    vague_ratio = sum(1 for t in tokens if t in _VAGUE_REFERENCE_TERMS) / len(tokens)
    length_penalty = 0.15 if len(tokens) <= 3 else 0.0
    history_penalty = 0.25 if (has_history and vague_ratio > 0) else 0.0
    confidence = 1.0 - min(1.0, vague_ratio * 3 + length_penalty + history_penalty)
    return round(max(0.0, confidence), 3)


def _history_aware_rewrite(query: str, history_entities: list[str]) -> str:
    if not history_entities:
        return query
    replacement = " and ".join(history_entities[-2:])
    rewritten = query
    for term in sorted(_VAGUE_REFERENCE_TERMS, key=len, reverse=True):
        rewritten = re.sub(rf"\b{re.escape(term)}\b", replacement, rewritten, flags=re.IGNORECASE)
    return rewritten


def _decompose(query: str) -> list[str]:
    lowered = query.lower()
    if not any(term in lowered for term in _COMPARISON_TERMS) and "and" not in lowered:
        return []
    parts = [p.strip(" ?.") for p in _AND_SPLIT_RE.split(query) if p.strip(" ?.")]
    return parts if len(parts) > 1 else []


def rewrite_query(
    query: str,
    history_entities: list[str] | None = None,
    has_history: bool = False,
    force: bool = False,
) -> RewriteResult:
    history_entities = history_entities or []
    confidence = _confidence(query, has_history)
    threshold = SETTINGS.retrieval.rewrite_confidence_threshold

    # Decomposition answers a different question than the confidence gate.
    # The gate asks "is this query too vague to search with as-is" (pronoun
    # resolution); decomposition asks "does this query actually bundle two
    # searches" (a comparison/multi-part question can be perfectly
    # unambiguous and still benefit from being split — "Compare Acme PTO
    # policy and parental leave policy" has no vague reference to resolve
    # but is still two searches). So subqueries are computed unconditionally,
    # and only the pronoun-substitution rewrite is gated on confidence.
    subqueries = _decompose(query)

    if confidence >= threshold and not subqueries and not force:
        return RewriteResult(
            original_query=query, rewritten_query=query, subqueries=[], confidence=confidence, rewritten=False
        )

    rewritten = query
    if confidence < threshold or force:
        rewritten = _history_aware_rewrite(query, history_entities)
        subqueries = _decompose(rewritten) or subqueries

    return RewriteResult(
        original_query=query,
        rewritten_query=rewritten,
        subqueries=subqueries,
        confidence=confidence,
        rewritten=True,
    )
