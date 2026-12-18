from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import pytest
from qdrant_client import QdrantClient

from app.ingestion.ingest import ingest_document, ingest_manifest
from app.ingestion.store import DocumentStore
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
COLLECTION_NAME = "test_hybrid_chunks"


class KeywordBiasEmbedder:
    """Deterministic offline embedder allowing controlled dense similarity in tests."""

    def __init__(self, topic_vectors: dict[str, list[float]] | None = None) -> None:
        self._topic_vectors = topic_vectors or {}
        self.embed_calls = 0

    def embed(self, text: str) -> list[float]:
        self.embed_calls += 1
        lowered = text.lower()
        for keyword, vector in self._topic_vectors.items():
            if keyword in lowered:
                return list(vector)
        digest = hashlib.sha256(lowered.encode("utf-8")).digest()
        return [digest[i] / 255.0 for i in range(4)]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def test_rrf_fusion_beats_single_retriever_on_exact_code_and_semantic_query(
    tmp_path: Path,
) -> None:
    store = DocumentStore(tmp_path / "rag.db")
    qdrant = QdrantClient(":memory:")

    # Dense vectors engineered so:
    # - Query vector is [1.0, 0.0, 0.0, 0.0]
    # - Doc A (semantic decoy, no error code) is closest in dense space [0.99, 0.14, 0, 0] -> dense rank #1
    # - Doc B (exact code ERR_VPN_403 + VPN context) is second in dense space [0.90, 0.43, 0, 0] -> dense rank #2, BM25 rank #1
    # - Doc C (unrelated) is orthogonal [0.0, 0.0, 1.0, 0.0]
    embedder = KeywordBiasEmbedder(
        topic_vectors={
            "fix err_vpn_403": [1.0, 0.0, 0.0, 0.0],
            "decoy_marker": [0.99, 0.14, 0.0, 0.0],
            "err_vpn_403": [0.90, 0.43, 0.0, 0.0],
            "cafeteria": [0.0, 0.0, 1.0, 0.0],
        }
    )

    try:
        ingest_document(
            doc_id="doc-decoy",
            title="General Networking",
            content="DECOY_MARKER General networking guidance for corporate laptops and SSO.",
            acl_role="employee",
            version="1.0",
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )
        ingest_document(
            doc_id="doc-exact",
            title="VPN Error Codes",
            content="ERR_VPN_403 indicates an expired device certificate. Run it-cert-renew --force.",
            acl_role="employee",
            version="1.0",
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )
        ingest_document(
            doc_id="doc-other",
            title="Cafeteria Menu",
            content="Cafeteria lunch hours are 12:00 to 14:00 daily.",
            acl_role="employee",
            version="1.0",
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )

        retriever = HybridRetriever(
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
            rrf_k=60,
        )

        # Query matches dense #1=doc-decoy, dense #2=doc-exact, BM25 #1=doc-exact
        results = retriever.retrieve("fix ERR_VPN_403", acl_role="employee", top_k=3)

        assert len(results) >= 2
        top_hit = results[0]
        second_hit = results[1]

        # Hybrid RRF must rank doc-exact #1 ahead of dense-only #1 doc-decoy
        assert top_hit.doc_id == "doc-exact"
        assert top_hit.dense_rank == 2
        assert top_hit.bm25_rank == 1
        assert top_hit.rrf_score == pytest.approx((1.0 / 62.0) + (1.0 / 61.0))

        assert second_hit.doc_id == "doc-decoy"
        assert second_hit.dense_rank == 1
        assert second_hit.bm25_rank is None
        assert second_hit.rrf_score == pytest.approx(1.0 / 61.0)
        assert top_hit.rrf_score > second_hit.rrf_score

        # Verify exact offsets on returned chunk
        stored_doc = store.get_document(top_hit.doc_id)
        assert stored_doc is not None
        assert stored_doc.content[top_hit.start_offset : top_hit.end_offset] == top_hit.text
    finally:
        store.close()


def test_acl_filtering_blocks_restricted_docs_before_ranking(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "rag.db")
    qdrant = QdrantClient(":memory:")
    embedder = KeywordBiasEmbedder()

    try:
        ingest_manifest(
            manifest_path=MANIFEST_PATH,
            base_dir=REPO_ROOT,
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )

        bm25 = BM25Retriever(store)
        retriever = HybridRetriever(
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
            bm25=bm25,
        )

        # 1. Employee queries admin-only break-glass terms -> zero admin/finance leakage
        emp_admin_hits = retriever.retrieve(
            "BG-APPROVAL-2026 bastion-prod-01.internal siem-prod-audit",
            acl_role="employee",
            top_k=10,
        )
        assert all(hit.acl_role in {"public", "employee"} for hit in emp_admin_hits)
        assert all(hit.doc_id != "doc-adm-db-005" for hit in emp_admin_hits)
        assert bm25.search("BG-APPROVAL-2026", allowed_acl_roles={"public", "employee"}) == []

        # 2. Employee queries finance-only budget/wire terms -> zero finance leakage
        emp_fin_hits = retriever.retrieve(
            "CC-FIN-9040 ERP-WIRE-77 CFO countersignature",
            acl_role="employee",
            top_k=10,
        )
        assert all(hit.acl_role in {"public", "employee"} for hit in emp_fin_hits)
        assert all(hit.doc_id != "doc-fin-q4-006" for hit in emp_fin_hits)
        assert bm25.search("ERP-WIRE-77", allowed_acl_roles={"public", "employee"}) == []

        # 3. Admin can retrieve admin doc, but still cannot see finance doc
        admin_hits = retriever.retrieve(
            "BG-APPROVAL-2026 bastion-prod-01.internal",
            acl_role="admin",
            top_k=5,
        )
        assert any(hit.doc_id == "doc-adm-db-005" for hit in admin_hits)
        assert all(hit.acl_role != "finance" for hit in admin_hits)

        admin_fin_hits = retriever.retrieve("ERP-WIRE-77 CC-FIN-9040", acl_role="admin", top_k=10)
        assert all(hit.doc_id != "doc-fin-q4-006" for hit in admin_fin_hits)

        # 4. Finance can retrieve finance doc, but cannot see admin doc
        finance_hits = retriever.retrieve(
            "ERP-WIRE-77 CC-FIN-9040",
            acl_role="finance",
            top_k=5,
        )
        assert any(hit.doc_id == "doc-fin-q4-006" for hit in finance_hits)
        assert all(hit.acl_role != "admin" for hit in finance_hits)
    finally:
        store.close()


def test_empty_index_unknown_acl_and_blank_query_return_empty_cleanly(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "rag.db")
    qdrant = QdrantClient(":memory:")
    embedder = KeywordBiasEmbedder()

    try:
        retriever = HybridRetriever(
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )

        # Empty index returns [] cleanly
        assert retriever.retrieve("WireGuard VPN", acl_role="employee", top_k=5) == []

        # Populate index, then test fail-closed unknown/blank ACL roles
        ingest_manifest(
            manifest_path=MANIFEST_PATH,
            base_dir=REPO_ROOT,
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=COLLECTION_NAME,
        )
        retriever.reload_bm25()

        calls_before = embedder.embed_calls
        assert retriever.retrieve("ERR_VPN_403", acl_role="unknown_role", top_k=5) == []
        assert retriever.retrieve("ERR_VPN_403", acl_role="", top_k=5) == []
        assert retriever.retrieve("   ", acl_role="employee", top_k=5) == []
        assert retriever.retrieve("ERR_VPN_403", acl_role="employee", top_k=0) == []
        # Fail-closed short-circuit should not even invoke the embedder
        assert embedder.embed_calls == calls_before
    finally:
        store.close()
