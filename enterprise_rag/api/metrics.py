"""Prometheus metrics (scraped from `GET /metrics`).

Labels are deliberately low-cardinality (stage names, outcomes): no user
ids, tenant ids or query text, so metrics are safe to ship to a shared
monitoring stack and cannot blow up the time-series count.
"""
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter(
    "rag_requests_total", "Query requests by outcome.", ["outcome"]  # answered | abstained | blocked | cached
)
STAGE_SECONDS = Histogram(
    "rag_stage_duration_seconds",
    "Per-stage wall time of the RAG pipeline.",
    ["stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0, 6.0),
)
OVER_BUDGET = Counter("rag_stage_over_budget_total", "Stages that exceeded their latency budget.", ["stage"])
TOTAL_SECONDS = Histogram(
    "rag_request_duration_seconds",
    "End-to-end pipeline time for query requests.",
    buckets=(0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
)
GENERATION_FALLBACKS = Counter(
    "rag_generation_fallback_total", "Answers served by the extractive fallback because the LLM call failed."
)
RATE_LIMITED = Counter("rag_rate_limited_total", "Requests rejected by the rate limiter.")


def record_query(response) -> None:
    """Record one finished `RagResponse`."""
    if response.guardrail_blocked:
        outcome = "blocked"
    elif getattr(response, "cached", False):
        outcome = "cached"
    elif getattr(response, "abstained", False):
        outcome = "abstained"
    else:
        outcome = "answered"
    REQUESTS.labels(outcome).inc()
    if getattr(response, "degraded", False):
        GENERATION_FALLBACKS.inc()
    TOTAL_SECONDS.observe(response.total_latency_ms / 1000.0)
    if outcome == "cached":
        return  # timings belong to the original request; don't double count them
    for t in response.stage_timings:
        STAGE_SECONDS.labels(t.name).observe(t.duration_ms / 1000.0)
        if t.over_budget:
            OVER_BUDGET.labels(t.name).inc()


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
