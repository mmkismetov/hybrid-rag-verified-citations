from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sqlite3
import threading
from typing import Iterable


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    doc_id: str
    title: str
    content: str
    acl_role: str
    version: str
    content_hash: str


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    text: str
    start_offset: int
    end_offset: int
    acl_role: str
    version: str
    content_hash: str


def compute_content_hash(content: str, acl_role: str, version: str) -> str:
    """Deterministic SHA-256 hash over content, ACL role, and version."""
    hasher = hashlib.sha256()
    hasher.update(content.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(acl_role.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(version.encode("utf-8"))
    return hasher.hexdigest()


class DocumentStore:
    """SQLite persistence for original documents and exact-offset chunks."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self.init_schema()

    def init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    acl_role TEXT NOT NULL,
                    version TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    start_offset INTEGER NOT NULL,
                    end_offset INTEGER NOT NULL,
                    acl_role TEXT NOT NULL,
                    version TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_acl_role ON chunks(acl_role)"
            )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT doc_id, title, content, acl_role, version, content_hash
                FROM documents
                WHERE doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
        if row is None:
            return None
        return DocumentRecord(
            doc_id=row["doc_id"],
            title=row["title"],
            content=row["content"],
            acl_role=row["acl_role"],
            version=row["version"],
            content_hash=row["content_hash"],
        )

    def upsert_document_and_chunks(
        self,
        doc: DocumentRecord,
        chunks: Iterable[ChunkRecord],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        chunk_rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.text,
                c.start_offset,
                c.end_offset,
                c.acl_role,
                c.version,
                c.content_hash,
            )
            for c in chunks
        ]
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO documents (doc_id, title, content, acl_role, version, content_hash, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    acl_role = excluded.acl_role,
                    version = excluded.version,
                    content_hash = excluded.content_hash,
                    updated_at = excluded.updated_at
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.content,
                    doc.acl_role,
                    doc.version,
                    doc.content_hash,
                    now,
                ),
            )
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
            self._conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, text, start_offset, end_offset, acl_role, version, content_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )

    def get_chunks_by_doc(self, doc_id: str) -> list[ChunkRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT chunk_id, doc_id, text, start_offset, end_offset, acl_role, version, content_hash
                FROM chunks
                WHERE doc_id = ?
                ORDER BY start_offset ASC
                """,
                (doc_id,),
            ).fetchall()
        return [
            ChunkRecord(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                text=r["text"],
                start_offset=r["start_offset"],
                end_offset=r["end_offset"],
                acl_role=r["acl_role"],
                version=r["version"],
                content_hash=r["content_hash"],
            )
            for r in rows
        ]

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT chunk_id, doc_id, text, start_offset, end_offset, acl_role, version, content_hash
                FROM chunks
                WHERE chunk_id = ?
                """,
                (chunk_id,),
            ).fetchone()
        if row is None:
            return None
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            text=row["text"],
            start_offset=row["start_offset"],
            end_offset=row["end_offset"],
            acl_role=row["acl_role"],
            version=row["version"],
            content_hash=row["content_hash"],
        )

    def list_chunks(self, acl_roles: Iterable[str] | None = None) -> list[ChunkRecord]:
        with self._lock:
            if acl_roles is None:
                rows = self._conn.execute(
                    """
                    SELECT chunk_id, doc_id, text, start_offset, end_offset, acl_role, version, content_hash
                    FROM chunks
                    ORDER BY doc_id ASC, start_offset ASC
                    """
                ).fetchall()
            else:
                roles = sorted(set(acl_roles))
                if not roles:
                    return []
                placeholders = ", ".join("?" for _ in roles)
                rows = self._conn.execute(
                    f"""
                    SELECT chunk_id, doc_id, text, start_offset, end_offset, acl_role, version, content_hash
                    FROM chunks
                    WHERE acl_role IN ({placeholders})
                    ORDER BY doc_id ASC, start_offset ASC
                    """,
                    roles,
                ).fetchall()
        return [
            ChunkRecord(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                text=r["text"],
                start_offset=r["start_offset"],
                end_offset=r["end_offset"],
                acl_role=r["acl_role"],
                version=r["version"],
                content_hash=r["content_hash"],
            )
            for r in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
