from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny

from app.clients.ollama import Embedder
from app.ingestion.store import DocumentStore
from app.retrieval.bm25 import BM25Retriever

ROLE_ACCESS_MATRIX: dict[str, frozenset[str]] = {
    "public": frozenset({"public"}),
    "employee": frozenset({"public", "employee"}),
    "admin": frozenset({"public", "employee", "admin"}),
    "finance": frozenset({"public", "employee", "finance"}),
}


def resolve_allowed_roles(caller_role: str) -> frozenset[str]:
    """Fail-closed ACL resolution: unknown or blank roles receive zero access."""
    if not caller_role or not caller_role.strip():
        return frozenset()
    return ROLE_ACCESS_MATRIX.get(caller_role.strip().lower(), frozenset())


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    doc_id: str
    chunk_id: str
    text: str
    start_offset: int
    end_offset: int
    acl_role: str
    dense_rank: int | None
    bm25_rank: int | None
    rrf_score: float


class HybridRetriever:
    """Combines Qdrant dense search and BM25 sparse search using Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        *,
        store: DocumentStore,
        embedder: Embedder,
        qdrant: QdrantClient,
        collection_name: str,
        bm25: BM25Retriever | None = None,
        rrf_k: int = 60,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        min_rrf_score: float = 0.0,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self._store = store
        self._embedder = embedder
        self._qdrant = qdrant
        self._collection_name = collection_name
        self._bm25 = bm25 if bm25 is not None else BM25Retriever(store)
        self.rrf_k = rrf_k
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.min_rrf_score = min_rrf_score

    def reload_bm25(self) -> None:
        self._bm25.reload()

    def _dense_search(
        self,
        query: str,
        allowed_roles: frozenset[str],
        limit: int,
    ) -> list[tuple[str, int]]:
        if limit <= 0 or not self._qdrant.collection_exists(self._collection_name):
            return []

        query_vector = self._embedder.embed(query)
        acl_filter = Filter(
            must=[
                FieldCondition(
                    key="acl_role",
                    match=MatchAny(any=sorted(allowed_roles)),
                )
            ]
        )
        response = self._qdrant.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            query_filter=acl_filter,
            limit=limit,
            with_payload=True,
        )

        dense_ranks: list[tuple[str, int]] = []
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            chunk_id = payload.get("chunk_id")
            acl_role = payload.get("acl_role")
            if isinstance(chunk_id, str) and acl_role in allowed_roles:
                dense_ranks.append((chunk_id, rank))
        return dense_ranks

    def retrieve(
        self,
        query: str,
        acl_role: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Run ACL-filtered dense + BM25 search for a single caller role."""
        return self.retrieve_for_roles(
            query=query,
            allowed_roles=resolve_allowed_roles(acl_role),
            top_k=top_k,
        )

    def retrieve_for_roles(
        self,
        query: str,
        allowed_roles: frozenset[str],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Run ACL-filtered dense + BM25 search and merge via Reciprocal Rank Fusion."""
        if top_k <= 0 or not query or not query.strip():
            return []

        if not allowed_roles:
            return []

        dense_limit = 0 if self.dense_top_k <= 0 else max(self.dense_top_k, top_k)
        bm25_limit = 0 if self.bm25_top_k <= 0 else max(self.bm25_top_k, top_k)

        dense_hits = self._dense_search(query, allowed_roles, limit=dense_limit)
        bm25_hits = self._bm25.search(
            query,
            allowed_acl_roles=allowed_roles,
            top_k=bm25_limit,
        )

        dense_rank_map: dict[str, int] = {chunk_id: rank for chunk_id, rank in dense_hits}
        bm25_rank_map: dict[str, int] = {hit.chunk.chunk_id: hit.rank for hit in bm25_hits}

        candidate_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
        if not candidate_ids:
            return []

        fused: list[RetrievedChunk] = []
        for chunk_id in candidate_ids:
            chunk = self._store.get_chunk(chunk_id)
            # Defense-in-depth fail-closed ACL verification
            if chunk is None or chunk.acl_role not in allowed_roles:
                continue

            d_rank = dense_rank_map.get(chunk_id)
            b_rank = bm25_rank_map.get(chunk_id)

            rrf_score = 0.0
            if d_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + d_rank)
            if b_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + b_rank)

            if rrf_score < self.min_rrf_score:
                continue

            fused.append(
                RetrievedChunk(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    start_offset=chunk.start_offset,
                    end_offset=chunk.end_offset,
                    acl_role=chunk.acl_role,
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                    rrf_score=rrf_score,
                )
            )

        fused.sort(key=lambda item: (-item.rrf_score, item.chunk_id))
        return fused[:top_k]
