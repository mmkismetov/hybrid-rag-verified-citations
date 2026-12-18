from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import re

from rank_bm25 import BM25Okapi

from app.ingestion.store import ChunkRecord, DocumentStore

TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9_.-]*")


@dataclass(frozen=True, slots=True)
class BM25Hit:
    chunk: ChunkRecord
    score: float
    rank: int


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving technical codes like ERR_VPN_403 and HR-WFO-204."""
    raw_tokens = TOKEN_PATTERN.findall(text.lower())
    return [tok.rstrip(".-") for tok in raw_tokens if tok.rstrip(".-")]


class BM25Retriever:
    """Lexical BM25 retriever backed by SQLite chunks with strict pre-ranking ACL filtering."""

    def __init__(self, store: DocumentStore) -> None:
        self._store = store
        self._all_chunks: list[ChunkRecord] = []
        self._tokenized_by_chunk_id: dict[str, list[str]] = {}
        self._role_index_cache: dict[
            frozenset[str], tuple[list[ChunkRecord], BM25Okapi]
        ] = {}
        self.reload()

    def reload(self) -> None:
        """Reload all chunks from SQLite and invalidate cached per-ACL BM25 indexes."""
        self._all_chunks = self._store.list_chunks()
        self._tokenized_by_chunk_id = {
            chunk.chunk_id: tokenize(chunk.text) for chunk in self._all_chunks
        }
        self._role_index_cache.clear()

    def _get_or_build_role_index(
        self, allowed_roles: frozenset[str]
    ) -> tuple[list[ChunkRecord], BM25Okapi | None]:
        cached = self._role_index_cache.get(allowed_roles)
        if cached is not None:
            return cached

        # Strict pre-ranking ACL filter: restricted chunks never enter the BM25 corpus.
        allowed_chunks = [c for c in self._all_chunks if c.acl_role in allowed_roles]
        if not allowed_chunks:
            return [], None

        corpus_tokens = [self._tokenized_by_chunk_id[c.chunk_id] for c in allowed_chunks]
        bm25 = BM25Okapi(corpus_tokens)
        self._role_index_cache[allowed_roles] = (allowed_chunks, bm25)
        return allowed_chunks, bm25

    def search(
        self,
        query: str,
        allowed_acl_roles: Collection[str],
        top_k: int = 10,
    ) -> list[BM25Hit]:
        """Search only chunks matching allowed_acl_roles before scoring/ranking."""
        if top_k <= 0 or not query or not query.strip():
            return []

        allowed_roles = frozenset(r for r in allowed_acl_roles if r and r.strip())
        if not allowed_roles:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        allowed_chunks, bm25 = self._get_or_build_role_index(allowed_roles)
        if bm25 is None or not allowed_chunks:
            return []

        scores = bm25.get_scores(query_tokens)
        query_token_set = set(query_tokens)

        scored: list[tuple[float, ChunkRecord]] = []
        for chunk, raw_score in zip(allowed_chunks, scores, strict=True):
            score = float(raw_score)
            chunk_tokens = self._tokenized_by_chunk_id[chunk.chunk_id]
            overlap_count = sum(1 for tok in chunk_tokens if tok in query_token_set)
            if overlap_count == 0:
                continue
            # Guard against BM25 IDF==0 in tiny 1-2 chunk filtered corpora
            if score <= 0.0:
                score = float(overlap_count) / max(1, len(chunk_tokens))
            scored.append((score, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))

        return [
            BM25Hit(chunk=chunk, score=score, rank=idx)
            for idx, (score, chunk) in enumerate(scored[:top_k], start=1)
        ]
