"""Chunking strategy.

Design decision, straight from the article's cited research: a NAACL
study found fixed-size chunking beat semantic chunking on 3/5 datasets,
while a 36-strategy benchmark put paragraph grouping at ~0.46 mean
nDCG@5 vs ~0.24 for fixed character splits. Read together: the
sophistication of the boundary-detection algorithm (semantic vs. fixed)
matters less than whether the boundary respects the document's own
structure. So `paragraph_chunk` groups on the document's real paragraph
breaks (falling back to sentence packing only when a paragraph is too
long), rather than either naive fixed-width windows or an embedding-
based semantic splitter.

Each chunk also gets a short context prefix (doc title + preceding
heading), a lightweight version of Anthropic's contextual retrieval,
which the article credits with cutting top-20 retrieval failures by
35% alone. We generate the prefix deterministically from document
structure (cheap, no LLM call) rather than the LLM-generated summary
Anthropic describes — see `generation/contextualizer.py` for the
optional LLM-backed version when a generator is configured.
"""
from __future__ import annotations

import re

from ..config import SETTINGS
from ..types import Chunk, Document, new_id

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown-ish text into (heading, body) sections."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]
    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, body))
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.insert(0, ("", preamble))
    return sections


def _split_paragraphs(body: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    return paragraphs or [body.strip()]


def _split_oversized(text: str, hard_max: int) -> list[str]:
    """Split text with no usable sentence punctuation (common in PDF/OCR
    extractions) at word boundaries so every piece is <= `hard_max` chars.
    A single token longer than `hard_max` (a base64 blob, a long URL) is
    hard-cut by characters, since there is no boundary to respect.
    """
    pieces: list[str] = []
    current = ""
    for word in text.split():
        if len(word) > hard_max:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(word[i : i + hard_max] for i in range(0, len(word), hard_max))
        elif current and len(current) + len(word) + 1 > hard_max:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def _pack_paragraphs(paragraphs: list[str], target: int, hard_max: int) -> list[str]:
    """Greedily pack whole paragraphs up to `target` chars; split any single
    paragraph that alone exceeds `hard_max` on sentence boundaries so no
    chunk silently exceeds the model's usable context.
    """
    chunks: list[str] = []
    buffer = ""
    for para in paragraphs:
        if len(para) > hard_max:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            sentences = []
            for sent in _SENTENCE_SPLIT_RE.split(para):
                if len(sent) > hard_max:
                    sentences.extend(_split_oversized(sent, hard_max))
                else:
                    sentences.append(sent)
            sbuf = ""
            for sent in sentences:
                if sbuf and len(sbuf) + len(sent) + 1 > hard_max:
                    chunks.append(sbuf)
                    sbuf = sent
                else:
                    sbuf = f"{sbuf} {sent}".strip()
            if sbuf:
                chunks.append(sbuf)
            continue

        candidate = f"{buffer}\n\n{para}".strip() if buffer else para
        if len(candidate) > target and buffer:
            chunks.append(buffer)
            buffer = para
        else:
            buffer = candidate
    if buffer:
        chunks.append(buffer)
    return chunks


def paragraph_chunk(document: Document) -> list[Chunk]:
    cfg = SETTINGS.chunking
    sections = _split_into_sections(document.text)
    chunks: list[Chunk] = []
    position = 0
    for heading, body in sections:
        paragraphs = _split_paragraphs(body)
        packed = _pack_paragraphs(paragraphs, cfg.target_chunk_chars, cfg.max_chunk_chars)
        for text in packed:
            prefix = ""
            if cfg.add_context_prefix:
                prefix = document.title if not heading else f"{document.title} — {heading}"
            chunks.append(
                Chunk(
                    chunk_id=new_id("chunk"),
                    doc_id=document.doc_id,
                    tenant_id=document.tenant_id,
                    text=text,
                    context_prefix=prefix,
                    position=position,
                    metadata={**document.metadata, "section": heading, "source_path": document.source_path},
                )
            )
            position += 1

    _attach_sentence_windows(chunks)
    return chunks


def _attach_sentence_windows(chunks: list[Chunk]) -> None:
    """Small-to-big / sentence-window retrieval support: each chunk carries
    a reference to its immediate neighbors' text as `parent_window`, so the
    retriever can embed the tight chunk but return the wider window to the
    generator (LlamaIndex's RecursiveRetriever / SentenceWindowNodeParser
    pattern) — isolated chunks lose their referents otherwise.
    """
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    for doc_chunks in by_doc.values():
        doc_chunks.sort(key=lambda c: c.position)
        for i, chunk in enumerate(doc_chunks):
            before = doc_chunks[i - 1].text if i > 0 else ""
            after = doc_chunks[i + 1].text if i + 1 < len(doc_chunks) else ""
            chunk.parent_window = "\n\n".join(t for t in (before, chunk.text, after) if t)
