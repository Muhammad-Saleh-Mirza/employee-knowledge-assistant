"""RAG trace evaluators.

Implements the five metrics the article attributes to Splunk Agent
Observability, split the same way — retrieval quality vs. generation
quality, scored independently on the same trace:

  - Chunk Relevance: binary, per chunk (Relevant / Not Relevant).
  - Context Relevance: does the retrieved context, as a whole, contain
    enough to answer the query?
  - Context Precision / Precision@K: the relevant share of context,
    weighted by rank position.
  - Context Adherence: did the response stay inside the given context
    (closed-domain hallucination check)?
  - Completeness: how much of the relevant context did the response
    actually use? (Adherence is precision; Completeness is recall.)

Production note from the article: these run on fine-tuned "Luna"
classifier models at <200ms and up to 96% cheaper than a frontier
LLM-as-judge. This module ships two interchangeable scorers behind the
same functions:

  - a lexical-overlap heuristic (default; no API key, deterministic,
    fast enough to run inline in tests and the eval harness)
  - an LLM-judge scorer (`LLMJudge`, opt-in) that asks a configured
    generator to rate relevance/adherence directly, closer to what a
    real Luna-style classifier does

and, per the article's explicit warning about `enable_evaluators`
replacing the whole metric set on every call, `EvaluatorSuite.run` takes
the full metric list every time rather than letting callers add one
metric at a time.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from ..generation.base import BaseGenerator
from ..types import ScoredChunk

_WORD_RE = re.compile(r"[a-z0-9]+")

# Every chunk in a tenant's corpus tends to share the tenant/company name
# (it's in the title, and thus in every chunk's context prefix — see
# ingestion/chunking.py), so a naive stopword-free overlap ratio flags
# "Does Acme offer X?" as relevant to nearly every chunk in the Acme
# corpus on the strength of the word "Acme" alone. Filtering standard
# English stopwords isn't enough by itself (company names aren't
# stopwords), so relevance below also requires a minimum absolute count
# of overlapping *content* words, not just a ratio — one shared token
# should never be enough to call a chunk relevant.
_EXTRA_STOPWORDS = {
    "does", "did", "doing", "has", "having", "had", "is", "are", "was", "were",
    "can", "could", "would", "should", "will", "shall", "may", "might",
}
_STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | _EXTRA_STOPWORDS


def _normalize_word(word: str) -> str:
    """Strip common inflectional suffixes so "password"/"passwords" and
    "policy"/"policies" count as the same term. Deliberately crude
    (no real stemmer dependency) — good enough to close the most common
    singular/plural mismatch without a library.
    """
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _words(text: str, extra_stopwords: frozenset[str] = frozenset()) -> set[str]:
    return {
        _normalize_word(w)
        for w in _WORD_RE.findall(text.lower())
        if w not in _STOPWORDS and w not in extra_stopwords
    }


def _fuzzy_overlap(query_terms: set[str], chunk_terms: set[str]) -> set[str]:
    """Exact match on normalized terms, plus a same-family fallback for
    terms that share a long enough prefix (e.g. "admin" / "administrative")
    — inflectional stemming alone won't unify a derivational pair like
    that, and a >=5-char shared prefix is specific enough not to trigger
    on short, coincidentally-overlapping words.
    """
    exact = query_terms & chunk_terms
    remaining_q = query_terms - exact
    if not remaining_q:
        return exact
    remaining_c = chunk_terms - exact
    fuzzy = {
        qt
        for qt in remaining_q
        if len(qt) >= 5
        and any(len(ct) >= 5 and (ct.startswith(qt) or qt.startswith(ct)) for ct in remaining_c)
    }
    return exact | fuzzy


class ChunkVerdict(str, Enum):
    RELEVANT = "Relevant"
    NOT_RELEVANT = "Not Relevant"


@dataclass
class TraceEvaluation:
    query: str
    chunk_relevance: list[ChunkVerdict] = field(default_factory=list)
    context_relevance: float = 0.0
    context_precision: float = 0.0
    precision_at_k: dict[int, float] = field(default_factory=dict)
    context_adherence: float = 0.0
    completeness: float = 0.0

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "chunk_relevance": [v.value for v in self.chunk_relevance],
            "context_relevance": round(self.context_relevance, 3),
            "context_precision": round(self.context_precision, 3),
            "precision_at_k": {str(k): round(v, 3) for k, v in self.precision_at_k.items()},
            "context_adherence": round(self.context_adherence, 3),
            "completeness": round(self.completeness, 3),
        }


def _chunk_relevance_heuristic(
    query: str,
    chunk_text: str,
    ratio_threshold: float = 0.2,
    min_overlap: int = 2,
    extra_stopwords: frozenset[str] = frozenset(),
) -> ChunkVerdict:
    q, c = _words(query, extra_stopwords), _words(chunk_text, extra_stopwords)
    if not q or not c:
        return ChunkVerdict.NOT_RELEVANT
    overlap_terms = _fuzzy_overlap(q, c)
    ratio = len(overlap_terms) / len(q)
    is_relevant = len(overlap_terms) >= min(min_overlap, len(q)) and ratio >= ratio_threshold
    return ChunkVerdict.RELEVANT if is_relevant else ChunkVerdict.NOT_RELEVANT


def score_chunk_relevance(
    query: str,
    chunks: list[ScoredChunk],
    ratio_threshold: float = 0.2,
    min_overlap: int = 2,
    extra_stopwords: frozenset[str] = frozenset(),
) -> list[ChunkVerdict]:
    """`extra_stopwords` matters more here than a generic stopword list
    can capture: in a single-tenant corpus the tenant/company name shows
    up in nearly every chunk (see ingestion/chunking.py's context
    prefix, and plenty of organic mentions in the body text too), so on
    its own it satisfies a naive overlap count without telling you
    anything — pass the tenant name in to keep it from padding every
    chunk's score. Pipeline.py does this for both the strict, diagnostic
    call and the (still separately lenient) live abstention gate.
    """
    return [
        _chunk_relevance_heuristic(
            query, sc.chunk.text, ratio_threshold=ratio_threshold, min_overlap=min_overlap,
            extra_stopwords=extra_stopwords,
        )
        for sc in chunks
    ]


def score_context_relevance(query: str, chunks: list[ScoredChunk], extra_stopwords: frozenset[str] = frozenset()) -> float:
    """Does the union of retrieved context contain enough to answer?
    Heuristic: fraction of query terms covered anywhere across all chunks.
    """
    q = _words(query, extra_stopwords)
    if not q:
        return 0.0
    covered: set[str] = set()
    for sc in chunks:
        covered |= _words(sc.chunk.text, extra_stopwords)
    return len(_fuzzy_overlap(q, covered)) / len(q)


def score_context_precision(
    query: str, chunks: list[ScoredChunk], extra_stopwords: frozenset[str] = frozenset()
) -> float:
    """Rank-weighted relevant share: relevant chunks near the top count
    more than relevant chunks buried at the bottom.
    """
    if not chunks:
        return 0.0
    verdicts = score_chunk_relevance(query, chunks, extra_stopwords=extra_stopwords)
    weights = [1.0 / (i + 1) for i in range(len(chunks))]
    relevant_weight = sum(w for w, v in zip(weights, verdicts) if v == ChunkVerdict.RELEVANT)
    return relevant_weight / sum(weights)


def score_precision_at_k(
    query: str, chunks: list[ScoredChunk], ks: list[int], extra_stopwords: frozenset[str] = frozenset()
) -> dict[int, float]:
    verdicts = score_chunk_relevance(query, chunks, extra_stopwords=extra_stopwords)
    out = {}
    for k in ks:
        top_k = verdicts[:k]
        out[k] = (sum(1 for v in top_k if v == ChunkVerdict.RELEVANT) / len(top_k)) if top_k else 0.0
    return out


def score_context_adherence(
    answer: str, chunks: list[ScoredChunk], extra_stopwords: frozenset[str] = frozenset()
) -> float:
    """Precision: of the words in the answer, how many are grounded in
    the retrieved context? Low score = closed-domain hallucination.
    """
    answer_words = _words(answer, extra_stopwords)
    if not answer_words:
        return 1.0
    context_words: set[str] = set()
    for sc in chunks:
        context_words |= _words(sc.chunk.text, extra_stopwords)
    return len(_fuzzy_overlap(answer_words, context_words)) / len(answer_words)


def score_completeness(
    query: str, answer: str, chunks: list[ScoredChunk], extra_stopwords: frozenset[str] = frozenset()
) -> float:
    """Recall: of the *relevant* context available, how much did the
    answer actually surface? Only counts chunks judged Relevant, so a
    long answer padded with irrelevant chunk text doesn't inflate the
    score.
    """
    verdicts = score_chunk_relevance(query, chunks, extra_stopwords=extra_stopwords)
    relevant_words: set[str] = set()
    for sc, verdict in zip(chunks, verdicts):
        if verdict == ChunkVerdict.RELEVANT:
            relevant_words |= _words(sc.chunk.text, extra_stopwords)
    if not relevant_words:
        return 0.0
    answer_words = _words(answer, extra_stopwords)
    return len(_fuzzy_overlap(answer_words, relevant_words)) / len(relevant_words)


class EvaluatorSuite:
    """Runs the full metric set against one (query, retrieved, answer)
    trace. Off the critical path by design — call this from a background
    task/queue after the response has been returned, per the latency
    budget table's "Evaluation and logging: No / off the critical path".
    """

    def __init__(self, precision_ks: list[int] | None = None, extra_stopwords: frozenset[str] = frozenset()):
        self.precision_ks = precision_ks or [1, 3, 5]
        self.extra_stopwords = extra_stopwords

    def run(
        self, query: str, chunks: list[ScoredChunk], answer: str, extra_stopwords: frozenset[str] | None = None
    ) -> TraceEvaluation:
        sw = extra_stopwords if extra_stopwords is not None else self.extra_stopwords
        return TraceEvaluation(
            query=query,
            chunk_relevance=score_chunk_relevance(query, chunks, extra_stopwords=sw),
            context_relevance=score_context_relevance(query, chunks, extra_stopwords=sw),
            context_precision=score_context_precision(query, chunks, extra_stopwords=sw),
            precision_at_k=score_precision_at_k(query, chunks, self.precision_ks, extra_stopwords=sw),
            context_adherence=score_context_adherence(answer, chunks, extra_stopwords=sw),
            completeness=score_completeness(query, answer, chunks, extra_stopwords=sw),
        )


class LLMJudge:
    """Opt-in LLM-as-judge scorer, closer in spirit to a real Luna-style
    classifier than the lexical heuristics above, at the cost the
    article warns about: extra LLM calls, which is exactly why this
    class is never called inline — only from the async eval path.
    """

    def __init__(self, generator: BaseGenerator):
        self.generator = generator

    def judge_relevance(self, query: str, chunk_text: str) -> ChunkVerdict:
        prompt = (
            "Judge whether the CHUNK is relevant to answering the QUERY. "
            "Reply with exactly one word: Relevant or Not_Relevant.\n\n"
            f"QUERY: {query}\nCHUNK: {chunk_text}\n\nAnswer:"
        )
        result = self.generator.generate(prompt).strip().lower()
        return ChunkVerdict.RELEVANT if result.startswith("relevant") else ChunkVerdict.NOT_RELEVANT
