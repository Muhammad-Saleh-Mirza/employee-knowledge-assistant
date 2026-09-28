"""Document store — stands in for object storage (S3/GCS in production).

Per the article's indexer section: "Store embeddings in the vector
database, documents in object storage, and chat history in a relational
or NoSQL table to avoid recomputation during reindexing." Keeping these
separate means changing the embedding model or vector index never
requires re-fetching or re-parsing the source documents.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..types import Document


class DocumentObjectStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, document: Document) -> None:
        path = self.root / f"{document.doc_id}.json"
        path.write_text(
            json.dumps(
                {
                    "doc_id": document.doc_id,
                    "tenant_id": document.tenant_id,
                    "title": document.title,
                    "text": document.text,
                    "source_path": document.source_path,
                    "metadata": document.metadata,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def put_many(self, documents: list[Document]) -> None:
        for doc in documents:
            self.put(doc)

    def get(self, doc_id: str) -> Document | None:
        path = self.root / f"{doc_id}.json"
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return Document(**payload)

    def delete(self, doc_id: str) -> bool:
        path = self.root / f"{doc_id}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    def all_ids(self) -> list[str]:
        return [p.stem for p in self.root.glob("*.json")]
