from __future__ import annotations

from pathlib import Path
from typing import Sequence
import uuid

from qdrant_client import QdrantClient

from app.clients.ollama import Embedder, TextGenerator
from app.generation.grounded_qa import generate_grounded_answer
from app.ingestion.ingest import ingest_manifest
from app.ingestion.store import DocumentStore
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever, resolve_allowed_roles
from app.schemas import (
    Citation,
    HealthResponse,
    IngestDocumentResult,
    IngestResponse,
    QueryResponse,
)
from app.verification.verifier import SAFE_REFUSAL_MESSAGE, verify_citations


def resolve_user_roles(user_roles: Sequence[str]) -> frozenset[str]:
    """Resolve one or more caller roles into allowed document ACL roles (fail-closed)."""
    allowed: set[str] = set()
    for role in user_roles:
        allowed.update(resolve_allowed_roles(role))
    return frozenset(allowed)


class RAGService:
    """Orchestrates ingestion, ACL-filtered hybrid retrieval, grounded QA, and citation verification."""

    def __init__(
        self,
        *,
        store: DocumentStore,
        embedder: Embedder,
        generator: TextGenerator,
        qdrant: QdrantClient,
        collection_name: str,
        manifest_path: str | Path = "data/manifest.json",
        base_dir: str | Path | None = None,
        rrf_k: int = 60,
        min_rrf_score: float = 0.0,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._generator = generator
        self._qdrant = qdrant
        self._collection_name = collection_name
        self._manifest_path = Path(manifest_path)
        self._base_dir = Path(base_dir) if base_dir is not None else None
        self._bm25 = BM25Retriever(store)
        self._retriever = HybridRetriever(
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=collection_name,
            bm25=self._bm25,
            rrf_k=rrf_k,
            min_rrf_score=min_rrf_score,
        )

    def check_health(self) -> HealthResponse:
        services: dict[str, str] = {}
        try:
            self._store.list_chunks(acl_roles=())
            services["sqlite"] = "ok"
        except Exception:
            services["sqlite"] = "error"

        try:
            self._qdrant.get_collections()
            services["qdrant"] = "ok"
        except Exception:
            services["qdrant"] = "error"

        overall = "ok" if all(v == "ok" for v in services.values()) else "degraded"
        return HealthResponse(status=overall, services=services)

    def ingest(self, manifest_path: str | Path | None = None) -> IngestResponse:
        target_manifest = Path(manifest_path) if manifest_path is not None else self._manifest_path
        raw_results = ingest_manifest(
            manifest_path=target_manifest,
            base_dir=self._base_dir,
            store=self._store,
            embedder=self._embedder,
            qdrant=self._qdrant,
            collection_name=self._collection_name,
        )
        self._retriever.reload_bm25()

        results = [
            IngestDocumentResult(
                doc_id=r.doc_id,
                status=r.status,
                chunks_created=r.chunks_created,
                content_hash=r.content_hash,
            )
            for r in raw_results
        ]
        return IngestResponse(
            total_documents=len(results),
            indexed=sum(1 for r in results if r.status == "indexed"),
            updated=sum(1 for r in results if r.status == "updated"),
            skipped_duplicate=sum(1 for r in results if r.status == "skipped_duplicate"),
            results=results,
        )

    def query(
        self,
        *,
        query: str,
        user_roles: Sequence[str],
        top_k: int = 5,
    ) -> QueryResponse:
        trace_id = uuid.uuid4().hex
        allowed_roles = resolve_user_roles(user_roles)
        if not allowed_roles:
            return QueryResponse(
                answer=SAFE_REFUSAL_MESSAGE,
                abstained=True,
                citations=[],
                debug_trace_id=trace_id,
            )

        try:
            retrieved_chunks = self._retriever.retrieve_for_roles(
                query=query,
                allowed_roles=allowed_roles,
                top_k=top_k,
            )
            generation = generate_grounded_answer(
                query=query,
                chunks=retrieved_chunks,
                generator=self._generator,
            )
            verified = verify_citations(
                generation=generation,
                retrieved_chunks=retrieved_chunks,
                store=self._store,
                allowed_acl_roles=allowed_roles,
            )
        except Exception:
            return QueryResponse(
                answer=SAFE_REFUSAL_MESSAGE,
                abstained=True,
                citations=[],
                debug_trace_id=trace_id,
            )

        return QueryResponse(
            answer=verified.answer,
            abstained=verified.abstained,
            citations=[
                Citation(
                    doc_id=c.doc_id,
                    chunk_id=c.chunk_id,
                    start_offset=c.start_offset,
                    end_offset=c.end_offset,
                    quote=c.quote,
                )
                for c in verified.citations
            ],
            debug_trace_id=trace_id,
        )

    def close(self) -> None:
        self._store.close()
