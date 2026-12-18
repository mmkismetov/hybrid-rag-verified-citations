from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.clients.ollama import Embedder, OllamaEmbeddingClient
from app.config import get_settings
from app.ingestion.chunker import chunk_markdown
from app.ingestion.store import ChunkRecord, DocumentRecord, DocumentStore, compute_content_hash


@dataclass(frozen=True, slots=True)
class IngestResult:
    doc_id: str
    status: Literal["indexed", "updated", "skipped_duplicate"]
    chunks_created: int
    content_hash: str


def _chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"hybrid-rag:{chunk_id}"))


def _ensure_collection(qdrant: QdrantClient, collection_name: str, vector_size: int) -> None:
    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def ingest_document(
    *,
    doc_id: str,
    title: str,
    content: str,
    acl_role: str,
    version: str,
    store: DocumentStore,
    embedder: Embedder,
    qdrant: QdrantClient,
    collection_name: str,
    max_chars: int = 800,
    overlap_chars: int = 100,
) -> IngestResult:
    """Idempotently ingest a single document into SQLite and Qdrant."""
    content_hash = compute_content_hash(content, acl_role, version)
    existing = store.get_document(doc_id)

    if existing is not None and existing.content_hash == content_hash:
        return IngestResult(
            doc_id=doc_id,
            status="skipped_duplicate",
            chunks_created=0,
            content_hash=content_hash,
        )

    chunks = chunk_markdown(
        doc_id=doc_id,
        content=content,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    if not chunks:
        raise ValueError(f"Document '{doc_id}' produced zero chunks")

    vectors = embedder.embed_batch([c.text for c in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
        )

    _ensure_collection(qdrant, collection_name, vector_size=len(vectors[0]))

    if existing is not None:
        qdrant.delete(
            collection_name=collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )

    points = [
        PointStruct(
            id=_chunk_point_id(chunk.chunk_id),
            vector=vector,
            payload={
                "doc_id": doc_id,
                "chunk_id": chunk.chunk_id,
                "acl_role": acl_role,
                "version": version,
                "start_offset": chunk.start_offset,
                "end_offset": chunk.end_offset,
            },
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    qdrant.upsert(collection_name=collection_name, points=points)

    doc_record = DocumentRecord(
        doc_id=doc_id,
        title=title,
        content=content,
        acl_role=acl_role,
        version=version,
        content_hash=content_hash,
    )
    chunk_records = [
        ChunkRecord(
            chunk_id=c.chunk_id,
            doc_id=doc_id,
            text=c.text,
            start_offset=c.start_offset,
            end_offset=c.end_offset,
            acl_role=acl_role,
            version=version,
            content_hash=content_hash,
        )
        for c in chunks
    ]
    store.upsert_document_and_chunks(doc_record, chunk_records)

    status: Literal["indexed", "updated"] = "updated" if existing is not None else "indexed"
    return IngestResult(
        doc_id=doc_id,
        status=status,
        chunks_created=len(chunk_records),
        content_hash=content_hash,
    )


def ingest_manifest(
    manifest_path: str | Path = "data/manifest.json",
    *,
    base_dir: str | Path | None = None,
    store: DocumentStore,
    embedder: Embedder,
    qdrant: QdrantClient,
    collection_name: str,
    max_chars: int = 800,
    overlap_chars: int = 100,
) -> list[IngestResult]:
    """Read manifest.json and idempotently ingest all listed documents."""
    manifest_file = Path(manifest_path)
    root = Path(base_dir) if base_dir is not None else manifest_file.resolve().parents[1]
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))

    results: list[IngestResult] = []
    for entry in manifest_data.get("documents", []):
        doc_path = root / entry["file"]
        content = doc_path.read_text(encoding="utf-8")
        result = ingest_document(
            doc_id=entry["doc_id"],
            title=entry.get("title", entry["doc_id"]),
            content=content,
            acl_role=entry["acl_role"],
            version=str(entry["version"]),
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=collection_name,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        results.append(result)
    return results


def main() -> None:
    settings = get_settings()
    store = DocumentStore(settings.sqlite_path)
    embedder = OllamaEmbeddingClient(
        base_url=settings.ollama_url,
        embed_model=settings.embed_model,
    )
    qdrant = QdrantClient(url=settings.qdrant_url)
    try:
        results = ingest_manifest(
            manifest_path="data/manifest.json",
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=settings.collection_name,
        )
        for res in results:
            print(
                f"{res.doc_id}: {res.status} "
                f"(chunks={res.chunks_created}, hash={res.content_hash[:12]})"
            )
    finally:
        store.close()


if __name__ == "__main__":
    main()
