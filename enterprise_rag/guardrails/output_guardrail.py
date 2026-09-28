"""Output guardrail.

Per the article: "The output guardrail catches hallucinations,
competitor mentions, and brand damage." NeMo Guardrails supports input,
dialog, retrieval, execution and output rails in one configuration —
noted here as the production reference; this module implements the
same *rail* concept (a chain of independent checks, each of which can
block) with dependency-light heuristics so it runs standalone.

Latency note: only the checks marked `blocking=True` sit in the
critical path (per the latency budget table, blocking rails get
50-150ms); non-blocking checks (e.g. a fuller LLM-judge hallucination
score) should run off the critical path — see
`observability/evaluators.py` for where that scoring actually happens,
asynchronously, after the response has already streamed.
"""
from __future__ import annotations

import re

from ..types import GuardrailResult

_DEFAULT_COMPETITORS = {"rivalcorp", "megacompetitor inc"}
_DEFAULT_BRAND_UNSAFE = {"class action", "we are being sued", "our product is defective"}


def _word_overlap_ratio(answer: str, context: str) -> float:
    answer_words = set(re.findall(r"[a-z0-9]+", answer.lower()))
    context_words = set(re.findall(r"[a-z0-9]+", context.lower()))
    if not answer_words:
        return 1.0
    return len(answer_words & context_words) / len(answer_words)


class OutputGuardrail:
    def __init__(
        self,
        competitors: set[str] | None = None,
        brand_unsafe_phrases: set[str] | None = None,
        min_context_adherence: float = 0.25,
    ):
        self.competitors = competitors or _DEFAULT_COMPETITORS
        self.brand_unsafe_phrases = brand_unsafe_phrases or _DEFAULT_BRAND_UNSAFE
        self.min_context_adherence = min_context_adherence

    def check(self, answer: str, context: str) -> GuardrailResult:
        reasons: list[str] = []
        lowered = answer.lower()

        if any(name in lowered for name in self.competitors):
            reasons.append("competitor_mention")
        if any(phrase in lowered for phrase in self.brand_unsafe_phrases):
            reasons.append("brand_risk_phrase")

        adherence = _word_overlap_ratio(answer, context)
        if adherence < self.min_context_adherence:
            reasons.append(f"low_context_adherence({adherence:.2f})")

        allowed = len(reasons) == 0
        return GuardrailResult(allowed=allowed, reasons=reasons)
