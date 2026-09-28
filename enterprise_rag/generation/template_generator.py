"""Extractive, LLM-free generator.

This is the default backend so the full pipeline — including generation
— runs end-to-end offline, deterministically, with no API key. It is
intentionally simple: rank the sentences across the retrieved context by
lexical overlap with the query and return the best-supported ones,
verbatim. That "verbatim, from context, or say so" property is exactly
what the output guardrail's context-adherence check verifies, and it
means this backend cannot hallucinate — a useful property for CI and
for reproducible eval runs. Swap to `AnthropicGenerator` for real
free-form synthesis; see generation/__init__.py.
"""
from __future__ import annotations

import re
from collections.abc import Iterator

from .base import BaseGenerator

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


class TemplateGenerator(BaseGenerator):
    name = "template"

    def __init__(self, max_sentences: int = 4):
        self.max_sentences = max_sentences

    def _extract(self, prompt: str) -> str:
        context_match = re.search(r"Context:\n(.*?)\n\nQuestion: (.*?)\n\nAnswer:", prompt, re.DOTALL)
        if not context_match:
            return "I don't have enough context to answer that."
        context, query = context_match.group(1), context_match.group(2)

        if context.strip() == "(no relevant context found)":
            return "I couldn't find anything in the knowledge base that answers this question."

        # Retrieved chunks are joined with a "---" separator, and
        # sentence-window retrieval deliberately returns overlapping
        # neighbor text for adjacent chunks — both can leave separator
        # artifacts or the same sentence appearing more than once in the
        # raw context. Strip separators before splitting, then dedupe by
        # normalized text so the answer doesn't repeat itself.
        cleaned = re.sub(r"\n{2,}-{3,}\n{2,}", " ", context)
        query_words = set(_WORD_RE.findall(query.lower()))
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]

        scored, seen_normalized = [], set()
        for sent in sentences:
            sent_words = set(_WORD_RE.findall(sent.lower()))
            if not sent_words:
                continue  # drops stray punctuation/separator fragments
            normalized = " ".join(sorted(_WORD_RE.findall(sent.lower())))
            if normalized in seen_normalized:
                continue  # dedupe sentences repeated via overlapping windows
            seen_normalized.add(normalized)
            overlap = len(query_words & sent_words) / max(1, len(query_words))
            scored.append((overlap, sent))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        top = [s for score, s in scored if score > 0][: self.max_sentences]
        if not top:
            return "The retrieved context doesn't directly answer this question."
        return " ".join(top)

    def generate(self, prompt: str) -> str:
        return self._extract(prompt)

    def stream(self, prompt: str) -> Iterator[str]:
        answer = self._extract(prompt)
        for word in answer.split(" "):
            yield word + " "
