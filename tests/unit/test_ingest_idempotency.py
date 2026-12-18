from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from qdrant_client import QdrantClient

from app.ingestion.ingest import ingest_document, ingest_manifest
from app.ingestion.store import DocumentStore

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
COLLECTION_NAME = "test_rag_chunks"


class FakeEmbedder:
    """Deterministic offline embedder that tracks how many texts were embedded."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.embed_calls = 0

    def embed(self, text: str) -> list[float]:
        self.embed_calls += 1
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[i] / 255.0 for i in range(self.dim)]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def test_manifest_ingestion_is_idempotent_and_stores_exact_payloads(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "rag.db")
    embedder = FakeEmbedder(dim=8)
    qdrant = QdrantClient(":memory:")

    try:
        first_results = ingest_manifest(
            manifest_path=MANIFEST_PATH,
            base_dir=REPO_ROOT,
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )

        assert len(first_results) == 6
        assert all(r.status == "indexed" for r in first_results)
        total_chunks = sum(r.chunks_created for r in first_results)
        assert total_chunks >= 6
        assert embedder.embed_calls == total_chunks

        # Verify Qdrant point count and payloads
        qdrant_count = qdrant.count(collection_name=COLLECTION_NAME).count
        assert qdrant_count == total_chunks

        points, _ = qdrant.scroll(collection_name=COLLECTION_NAME, limit=100, with_payload=True)
        assert len(points) == total_chunks
        for point in points:
            payload = point.payload or {}
            assert {"doc_id", "chunk_id", "acl_role", "version"}.issubset(payload.keys())
            stored_chunk = store.get_chunk(payload["chunk_id"])
            assert stored_chunk is not None
            stored_doc = store.get_document(payload["doc_id"])
            assert stored_doc is not None
            assert (
                stored_doc.content[stored_chunk.start_offset : stored_chunk.end_offset]
                == stored_chunk.text
            )

        # Second run with unchanged manifest/docs must be a complete no-op
        calls_before_second_run = embedder.embed_calls
        second_results = ingest_manifest(
            manifest_path=MANIFEST_PATH,
            base_dir=REPO_ROOT,
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )

        assert len(second_results) == 6
        assert all(r.status == "skipped_duplicate" for r in second_results)
        assert all(r.chunks_created == 0 for r in second_results)
        assert embedder.embed_calls == calls_before_second_run
        assert qdrant.count(collection_name=COLLECTION_NAME).count == total_chunks
    finally:
        store.close()


def test_document_update_replaces_stale_chunks_in_sqlite_and_qdrant(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "rag.db")
    embedder = FakeEmbedder(dim=8)
    qdrant = QdrantClient(":memory:")

    try:
        v1_content = "# Policy\n\n## Section A\n\nOld text A.\n\n## Section B\n\nOld text B.\n"
        res_v1 = ingest_document(
            doc_id="doc-upd-001",
            title="Policy",
            content=v1_content,
            acl_role="employee",
            version="1.0",
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )
        assert res_v1.status == "indexed"
        assert res_v1.chunks_created == 3
        assert qdrant.count(collection_name=COLLECTION_NAME).count == 3

        # Re-ingest with fewer sections & updated version: old extra chunks must be removed
        v2_content = "# Policy\n\nConsolidated single section text.\n"
        res_v2 = ingest_document(
            doc_id="doc-upd-001",
            title="Policy",
            content=v2_content,
            acl_role="employee",
            version="2.0",
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )
        assert res_v2.status == "updated"
        assert res_v2.chunks_created == 1
        assert res_v2.content_hash != res_v1.content_hash

        # Both SQLite and Qdrant should now contain only the 1 new chunk
        stored_chunks = store.get_chunks_by_doc("doc-upd-001")
        assert len(stored_chunks) == 1
        assert stored_chunks[0].version == "2.0"
        assert v2_content[stored_chunks[0].start_offset : stored_chunks[0].end_offset] == (
            stored_chunks[0].text
        )
        assert qdrant.count(collection_name=COLLECTION_NAME).count == 1
    finally:
        store.close()
