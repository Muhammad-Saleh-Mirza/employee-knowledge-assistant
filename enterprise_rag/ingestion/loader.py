"""Document loading.

In production, this is where IBM's Docling would sit — it handles PDF,
Office documents, HTML and images with layout analysis and table
structure recognition (96.75% TEDS on PubTabNet). This sandbox's sample
corpus is markdown, so we parse it directly (`docs.md_loader`) and keep
a `load_with_docling` stub with the integration point clearly marked, so
swapping in real Docling for PDFs/Office docs is a one-function change,
not a rearchitecture.
"""
from __future__ import annotations

from pathlib import Path

from ..types import Document, new_id


def load_markdown_corpus(root: Path, tenant_id: str) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(root.glob("**/*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("#").strip() if text.strip() else path.stem
        documents.append(
            Document(
                doc_id=new_id("doc"),
                tenant_id=tenant_id,
                title=title,
                text=text,
                source_path=str(path),
                metadata={"tenant_id": tenant_id, "filename": path.name},
            )
        )
    return documents


def load_with_docling(path: Path, tenant_id: str) -> Document:  # pragma: no cover
    """Integration point for production PDF/Office ingestion.

    from docling.document_converter import DocumentConverter
    result = DocumentConverter().convert(str(path))
    text = result.document.export_to_markdown()
    """
    raise NotImplementedError(
        "Docling is not bundled in this sandbox. Install `docling` and swap in "
        "the code in this function's docstring to ingest PDFs/Office documents."
    )
