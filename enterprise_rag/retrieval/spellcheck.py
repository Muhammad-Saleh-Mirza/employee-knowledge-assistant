"""Query spelling correction against the tenant's own corpus vocabulary.

Why this exists: the default offline retriever (TF-IDF/LSA dense + BM25
sparse) is word-exact, so a misspelled query term ("vacatoin") is an
out-of-vocabulary token that contributes nothing to either index, and the
remaining common words ("days", "get") can pull in an unrelated chunk. A
real embedding model (sentence-transformers / OpenAI) is typo-tolerant on
its own; this step makes the dependency-free default behave sensibly too.

A word is only corrected when it is absent from the tenant's vocabulary,
is not an English stopword, is long enough that a near-match is
meaningful, and has a close match (difflib ratio >= `cutoff`). Everything
else is left untouched, so out-of-corpus words ("France") are not forced
onto an unrelated corpus term. The vocabulary is per tenant, so a
correction can never surface another tenant's terms.

Brute-force difflib over the vocabulary is fine at demo scale; at
production scale swap in a SymSpell / BK-tree index.
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD_RE = re.compile(r"[A-Za-z]+")
MIN_WORD_LEN = 5
# Short words have few characters to disambiguate, and many are valid words
# that merely happen to be absent from the corpus ("reset" vs "rest"), so
# they need a near-exact match before being rewritten.
SHORT_WORD_LEN = 5
SHORT_WORD_CUTOFF = 0.9


def _best_match(word: str, vocab: Counter, cutoff: float) -> str | None:
    best: tuple[float, int, str] | None = None
    for candidate, freq in vocab.items():
        if abs(len(candidate) - len(word)) > 2 or candidate[0] != word[0]:
            continue
        ratio = SequenceMatcher(None, word, candidate).ratio()
        if ratio >= cutoff and (best is None or (ratio, freq) > best[:2]):
            best = (ratio, freq, candidate)
    return best[2] if best else None


def correct_query(query: str, vocab: Counter, cutoff: float = 0.8) -> tuple[str, dict[str, str]]:
    """Return (corrected_query, {original_word: replacement})."""
    corrections: dict[str, str] = {}

    def fix(match: re.Match) -> str:
        word = match.group(0)
        lowered = word.lower()
        if len(lowered) < MIN_WORD_LEN or lowered in vocab or lowered in ENGLISH_STOP_WORDS:
            return word
        word_cutoff = max(cutoff, SHORT_WORD_CUTOFF) if len(lowered) <= SHORT_WORD_LEN else cutoff
        replacement = _best_match(lowered, vocab, word_cutoff)
        if replacement is None:
            return word
        corrections[word] = replacement
        return replacement

    return _WORD_RE.sub(fix, query), corrections
