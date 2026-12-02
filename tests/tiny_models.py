"""Build tiny, randomly initialised sentence-transformers models on disk.

They exist to exercise the *code paths* of `SentenceTransformerEncoder` and
`CrossEncoderReranker` against the real library (loading, batching, pooling,
prediction shapes) with no network access and in under a second. Their
embeddings carry no semantic meaning, so tests built on them must assert
mechanics (shapes, normalisation, prefixes, ordering by score), never quality.
"""
from __future__ import annotations

import string
from pathlib import Path


def _write_vocab(path: Path) -> Path:
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    chars = list(string.ascii_lowercase + string.digits)
    words = ["the", "leave", "policy", "expense", "report", "days", "paid", "query", "passage", "represent"]
    vocab = specials + chars + [f"##{c}" for c in chars] + words
    vocab_file = path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab), encoding="utf-8")
    return vocab_file


def _tiny_bert_config(vocab_size: int, **extra):
    from transformers import BertConfig

    return BertConfig(
        vocab_size=vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=128, **extra,
    )


def build_tiny_bi_encoder(path: Path) -> Path:
    from sentence_transformers import SentenceTransformer
    from transformers import BertModel, BertTokenizerFast

    try:  # sentence-transformers >= 6 moved the building blocks
        from sentence_transformers.sentence_transformer import modules as models
    except ImportError:  # pragma: no cover - older releases
        from sentence_transformers import models

    path.mkdir(parents=True, exist_ok=True)
    hf_dir = path / "hf"
    hf_dir.mkdir(exist_ok=True)
    vocab_file = _write_vocab(hf_dir)
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    tokenizer.save_pretrained(hf_dir)
    BertModel(_tiny_bert_config(tokenizer.vocab_size)).save_pretrained(hf_dir)

    transformer = models.Transformer(str(hf_dir), max_seq_length=64)
    get_dim = getattr(transformer, "get_embedding_dimension", None) or transformer.get_word_embedding_dimension
    pooling = models.Pooling(get_dim(), pooling_mode="mean")
    out = path / "bi"
    SentenceTransformer(modules=[transformer, pooling]).save(str(out))
    return out


def build_tiny_cross_encoder(path: Path) -> Path:
    from transformers import BertForSequenceClassification, BertTokenizerFast

    path.mkdir(parents=True, exist_ok=True)
    out = path / "cross"
    out.mkdir(exist_ok=True)
    vocab_file = _write_vocab(out)
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    tokenizer.save_pretrained(out)
    BertForSequenceClassification(_tiny_bert_config(tokenizer.vocab_size, num_labels=1)).save_pretrained(out)
    return out
