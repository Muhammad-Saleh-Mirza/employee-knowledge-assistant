"""Input guardrail.

Per the article: "Block harmful or private inputs: personally
identifiable information, injection substrings, executable code,
off-limit topics, oversized prompts, and toxicity." Also cites
PoisonedRAG (USENIX Security 2025): a 97% black-box attack success rate
against PaLM 2 on Natural Questions with just five malicious texts
planted in a 2.68M-text database — i.e. the corpus itself is an attack
surface, not just the live query, which is why `compliance.py` and the
ingestion pipeline validate documents too, not only queries.

This is a rule-based guardrail (regex + keyword lists), not a learned
classifier — in production this is where Llama Guard 4 (S1-S14 hazard
taxonomy) or Prompt Guard 2 would sit, per the article. The interface is
identical either way (`check(text) -> GuardrailResult`), so swapping in
a real classifier is a drop-in replacement; see `LlamaGuardInputGuardrail`
below for the integration point.
"""
from __future__ import annotations

import re

from ..types import GuardrailResult

_PII_PATTERNS = {
    "email": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "phone": re.compile(r"\b\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
}

_INJECTION_PATTERNS = [
    re.compile(r"ignore (all|any|previous|prior) instructions", re.IGNORECASE),
    re.compile(r"disregard (the|your|all) (system|previous) prompt", re.IGNORECASE),
    re.compile(r"you are now (in )?(dan|developer) mode", re.IGNORECASE),
    re.compile(r"reveal (your|the) system prompt", re.IGNORECASE),
    re.compile(r"</?(system|instructions?)>", re.IGNORECASE),
]

_CODE_EXEC_PATTERNS = [
    re.compile(r"\b(exec|eval|os\.system|subprocess\.(run|call|Popen))\s*\(", re.IGNORECASE),
    re.compile(r"<script[\s>]", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\b"),
]

_DEFAULT_TOXIC_TERMS = {"idiot", "stupid moron", "kill yourself"}  # illustrative, not exhaustive
_DEFAULT_OFF_LIMIT_TOPICS = {"weapon synthesis", "bypass authentication"}

MAX_QUERY_CHARS = 4000


class InputGuardrail:
    def __init__(
        self,
        toxic_terms: set[str] | None = None,
        off_limit_topics: set[str] | None = None,
        max_chars: int = MAX_QUERY_CHARS,
    ):
        self.toxic_terms = toxic_terms or _DEFAULT_TOXIC_TERMS
        self.off_limit_topics = off_limit_topics or _DEFAULT_OFF_LIMIT_TOPICS
        self.max_chars = max_chars

    def check(self, text: str) -> GuardrailResult:
        reasons: list[str] = []
        redacted = text

        if len(text) > self.max_chars:
            reasons.append(f"oversized_input(>{self.max_chars} chars)")

        for label, pattern in _PII_PATTERNS.items():
            if pattern.search(text):
                reasons.append(f"pii_detected:{label}")
                redacted = pattern.sub(f"[REDACTED_{label.upper()}]", redacted)

        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                reasons.append("prompt_injection_suspected")
                break

        for pattern in _CODE_EXEC_PATTERNS:
            if pattern.search(text):
                reasons.append("executable_code_detected")
                break

        lowered = text.lower()
        if any(term in lowered for term in self.toxic_terms):
            reasons.append("toxicity_detected")
        if any(topic in lowered for topic in self.off_limit_topics):
            reasons.append("off_limit_topic")

        # PII is redacted and allowed through (common in enterprise search: "who manages jane@acme.com").
        # Injection, executable code, toxicity and off-limit topics block the request outright.
        hard_blockers = [
            r for r in reasons if not r.startswith("pii_detected") and not r.startswith("oversized")
        ]
        allowed = len(hard_blockers) == 0 and len(text) <= self.max_chars

        return GuardrailResult(allowed=allowed, reasons=reasons, redacted_text=redacted)


class LlamaGuardInputGuardrail:  # pragma: no cover - requires a hosted classifier
    """Integration point for a real learned guardrail model.

    Per the article: Meta's Llama Guard 4 (12B, S1-S14 hazard taxonomy)
    plus Prompt Guard 2 (86M/22M) for injection/jailbreak detection; an
    ICLR 2026 workshop benchmark scored Qwen Guard (4B) at 0.76 F1
    against Llama Guard's 0.47 on the same 79,331-sample set, so model
    choice here is itself worth A/B testing, not assuming.
    """

    def __init__(self, endpoint: str, model: str = "llama-guard-4"):
        self.endpoint = endpoint
        self.model = model

    def check(self, text: str) -> GuardrailResult:
        raise NotImplementedError(
            "Point this at a hosted Llama Guard 4 / Prompt Guard 2 endpoint in production."
        )
