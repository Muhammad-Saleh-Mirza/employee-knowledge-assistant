"""Chat history store — a small SQLite table standing in for a
relational/NoSQL store, kept separate from the vector index per the
article's storage-separation guidance. Also backs the GDPR
user-to-chunk / user-to-conversation mapping used by `compliance.py`.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class HistoryStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turns (
                trace_id TEXT PRIMARY KEY,
                user_id TEXT,
                tenant_id TEXT,
                query TEXT,
                answer TEXT,
                metadata TEXT,
                created_at REAL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def add_turn(
        self, trace_id: str, user_id: str, tenant_id: str, query: str, answer: str, metadata: dict[str, Any]
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO turns VALUES (?, ?, ?, ?, ?, ?, ?)",
            (trace_id, user_id, tenant_id, query, answer, json.dumps(metadata), time.time()),
        )
        self._conn.commit()

    def history_for_user(self, user_id: str, limit: int = 5) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT trace_id, query, answer, created_at FROM turns "
            "WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [
            {"trace_id": r[0], "query": r[1], "answer": r[2], "created_at": r[3]}
            for r in reversed(rows)
        ]

    def erase_user(self, user_id: str, tenant_id: str | None = None) -> int:
        """GDPR Article 17 (right to erasure) support for the history table.

        With `tenant_id`, only that tenant's rows are touched, so an admin of one
        tenant can never delete a same-named user's history in another tenant."""
        if tenant_id is None:
            cur = self._conn.execute("DELETE FROM turns WHERE user_id = ?", (user_id,))
        else:
            cur = self._conn.execute("DELETE FROM turns WHERE user_id = ? AND tenant_id = ?", (user_id, tenant_id))
        self._conn.commit()
        return cur.rowcount

    def export_user(self, user_id: str, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """GDPR Article 20 (data portability) support."""
        sql = "SELECT trace_id, query, answer, metadata, created_at FROM turns WHERE user_id = ?"
        params: tuple = (user_id,)
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params = (user_id, tenant_id)
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {"trace_id": r[0], "query": r[1], "answer": r[2], "metadata": json.loads(r[3]), "created_at": r[4]}
            for r in rows
        ]
