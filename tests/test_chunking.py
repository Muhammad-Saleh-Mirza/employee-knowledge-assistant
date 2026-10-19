from __future__ import annotations

from enterprise_rag.config import SETTINGS
from enterprise_rag.ingestion.chunking import paragraph_chunk
from enterprise_rag.types import Document


def _doc(text: str) -> Document:
    return Document(doc_id="d1", tenant_id="acme", title="Test Doc", text=text, source_path="x.md")


def test_chunks_respect_paragraph_boundaries():
    text = "# Title\n\n## Section A\n\nPara one.\n\nPara two.\n\n## Section B\n\nPara three."
    chunks = paragraph_chunk(_doc(text))
    assert len(chunks) >= 2
    # no chunk should straddle a heading boundary
    assert not any("Section A" in c.text and "Section B" in c.text for c in chunks)


def test_long_paragraph_is_split_on_sentence_boundaries():
    long_para = "This is a sentence. " * 200  # forces > max_chunk_chars
    text = f"# Title\n\n## S\n\n{long_para}"
    chunks = paragraph_chunk(_doc(text))
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 1600  # allow small slack over hard max


def test_context_prefix_present():
    text = "# My Doc\n\n## Intro\n\nSome content here."
    chunks = paragraph_chunk(_doc(text))
    assert chunks[0].context_prefix.startswith("Test Doc")


def test_sentence_window_links_neighbors():
    # Each paragraph is padded past the 900-char target on its own so the
    # packer is forced to give each one its own chunk (short paragraphs
    # legitimately get packed together — that's tested separately).
    p1 = "First paragraph is here with enough text to form its own chunk boundary nicely. " * 12
    p2 = "Second paragraph continues the story in a new block of its own. " * 12
    p3 = "Third paragraph wraps things up with a final thought. " * 12
    text = f"# T\n\n## S\n\n{p1}\n\n{p2}\n\n{p3}"
    chunks = paragraph_chunk(_doc(text))
    assert len(chunks) >= 3
    middle = chunks[1]
    assert middle.parent_window is not None
    assert chunks[0].text[:20] in middle.parent_window
    assert chunks[2].text[:20] in middle.parent_window


def test_no_chunk_is_empty():
    text = "# T\n\n\n\n## S\n\n\n\nReal content."
    chunks = paragraph_chunk(_doc(text))
    assert all(c.text.strip() for c in chunks)


def test_unpunctuated_text_is_split_at_word_boundaries():
    words = [f"word{i}" for i in range(40000)]  # ~300k characters, no punctuation
    text = "# T\n\n## S\n\n" + " ".join(words)
    chunks = paragraph_chunk(_doc(text))
    limit = SETTINGS.chunking.max_chunk_chars
    assert len(chunks) > 1
    assert all(len(c.text) <= limit for c in chunks)
    assert " ".join(c.text for c in chunks).split() == words


def test_single_token_longer_than_limit_is_hard_cut():
    limit = SETTINGS.chunking.max_chunk_chars
    token = "x" * (limit * 3 + 17)
    chunks = paragraph_chunk(_doc(f"# T\n\n## S\n\n{token}"))
    assert all(len(c.text) <= limit for c in chunks)
    assert "".join(c.text for c in chunks) == token
