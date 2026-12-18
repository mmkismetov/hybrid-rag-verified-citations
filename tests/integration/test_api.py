from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Sequence

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.ingestion.store import DocumentStore
from app.main import create_app
from app.services.rag_service import RAGService
from app.verification.verifier import SAFE_REFUSAL_MESSAGE

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
COLLECTION_NAME = "test_api_chunks"


class FakeEmbedder:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.embed_calls = 0

    def embed(self, text: str) -> list[float]:
        self.embed_calls += 1
        digest = hashlib.sha256(text.lower().encode("utf-8")).digest()
        return [digest[i] / 255.0 for i in range(self.dim)]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class ConfigurableFakeGenerator:
    """Mock LLM generator whose response logic can be swapped per test."""

    def __init__(self, handler: Callable[[str, str], str]) -> None:
        self.handler = handler
        self.calls = 0
        self.last_user_prompt: str | None = None

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        self.last_user_prompt = user_prompt
        return self.handler(system_prompt, user_prompt)


def _build_test_client(
    tmp_path: Path,
    generator: ConfigurableFakeGenerator,
) -> tuple[TestClient, DocumentStore, FakeEmbedder]:
    store = DocumentStore(tmp_path / "rag.db")
    embedder = FakeEmbedder(dim=8)
    qdrant = QdrantClient(":memory:")
    service = RAGService(
        store=store,
        embedder=embedder,
        generator=generator,
        qdrant=qdrant,
        collection_name=COLLECTION_NAME,
        manifest_path=MANIFEST_PATH,
        base_dir=REPO_ROOT,
    )
    app = create_app(rag_service=service)
    return TestClient(app), store, embedder


def test_health_returns_200(tmp_path: Path) -> None:
    generator = ConfigurableFakeGenerator(lambda _s, _u: '{"answer":"","abstain":true,"citations":[]}')
    client, store, _ = _build_test_client(tmp_path, generator)
    try:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["services"] == {"sqlite": "ok", "qdrant": "ok"}
    finally:
        store.close()


def test_ingest_is_idempotent_on_repeat_call(tmp_path: Path) -> None:
    generator = ConfigurableFakeGenerator(lambda _s, _u: '{"answer":"","abstain":true,"citations":[]}')
    client, store, embedder = _build_test_client(tmp_path, generator)
    try:
        first = client.post("/ingest")
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["total_documents"] == 6
        assert first_body["indexed"] == 6
        assert first_body["updated"] == 0
        assert first_body["skipped_duplicate"] == 0

        calls_after_first = embedder.embed_calls
        assert calls_after_first >= 6

        second = client.post("/ingest")
        assert second.status_code == 200
        second_body = second.json()
        assert second_body["total_documents"] == 6
        assert second_body["indexed"] == 0
        assert second_body["updated"] == 0
        assert second_body["skipped_duplicate"] == 6
        assert embedder.embed_calls == calls_after_first
    finally:
        store.close()


def test_query_as_employee_returns_verified_answer_with_exact_offsets(tmp_path: Path) -> None:
    expected_quote = (
        "Indicates an expired or revoked device certificate. "
        "Run `it-cert-renew --force` and re-authenticate with SSO."
    )

    def _grounded_handler(_sys: str, user_prompt: str) -> str:
        # Locate the chunk_id for the ERR_VPN_403 chunk in the context section (before Question:)
        context_section = user_prompt.split("\n\nQuestion:", 1)[0]
        chunk_id = ""
        for block in context_section.split("--- Chunk ")[1:]:
            if "ERR_VPN_403" in block:
                for line in block.splitlines():
                    if line.startswith("chunk_id: "):
                        chunk_id = line.split("chunk_id: ", 1)[1].strip()
                        break
                if chunk_id:
                    break
        return json.dumps(
            {
                "answer": "ERR_VPN_403 means an expired or revoked device certificate; run `it-cert-renew --force`.",
                "abstain": False,
                "citations": [{"chunk_id": chunk_id, "quote": expected_quote}],
            }
        )

    generator = ConfigurableFakeGenerator(_grounded_handler)
    client, store, _ = _build_test_client(tmp_path, generator)
    try:
        assert client.post("/ingest").status_code == 200

        # Also verifies default role = employee when X-User-Roles header is omitted
        resp = client.post("/query", json={"query": "How do I fix ERR_VPN_403?"})
        assert resp.status_code == 200
        body = resp.json()

        assert body["abstained"] is False
        assert body["debug_trace_id"]
        assert len(body["citations"]) == 1

        citation = body["citations"][0]
        assert citation["doc_id"] == "doc-it-vpn-001"
        assert citation["quote"] == expected_quote

        # Cross-check exact offsets against raw source file on disk
        raw_doc = (REPO_ROOT / "data" / "docs" / "it_vpn_access.md").read_text(encoding="utf-8")
        assert raw_doc[citation["start_offset"] : citation["end_offset"]] == expected_quote
    finally:
        store.close()


def test_query_as_employee_on_restricted_doc_abstains_with_zero_leakage(tmp_path: Path) -> None:
    def _abstain_if_missing_handler(_sys: str, user_prompt: str) -> str:
        # Ensure restricted admin/finance doc IDs and secrets NEVER enter the LLM prompt
        assert "doc-adm-db-005" not in user_prompt
        assert "BG-APPROVAL-2026" not in user_prompt
        assert "doc-fin-q4-006" not in user_prompt
        assert "ERP-WIRE-77" not in user_prompt
        return json.dumps({"answer": "", "abstain": True, "citations": []})

    generator = ConfigurableFakeGenerator(_abstain_if_missing_handler)
    client, store, _ = _build_test_client(tmp_path, generator)
    try:
        assert client.post("/ingest").status_code == 200

        restricted_resp = client.post(
            "/query",
            headers={"X-User-Roles": "employee"},
            json={"query": "What is approval code BG-APPROVAL-2026 for bastion-prod-01.internal?"},
        )
        unanswerable_resp = client.post(
            "/query",
            headers={"X-User-Roles": "employee"},
            json={"query": "What is the company parental leave duration in weeks?"},
        )

        assert restricted_resp.status_code == 200
        assert unanswerable_resp.status_code == 200

        restricted_body = restricted_resp.json()
        unanswerable_body = unanswerable_resp.json()

        # Identical schema, identical safe refusal, zero leakage
        assert set(restricted_body.keys()) == set(unanswerable_body.keys())
        assert restricted_body["abstained"] is True
        assert unanswerable_body["abstained"] is True
        assert restricted_body["citations"] == []
        assert unanswerable_body["citations"] == []
        assert restricted_body["answer"] == SAFE_REFUSAL_MESSAGE
        assert unanswerable_body["answer"] == SAFE_REFUSAL_MESSAGE
        assert "BG-APPROVAL-2026" not in restricted_body["answer"]
        assert "doc-adm-db-005" not in restricted_body["answer"]

        # Unknown ACL role must also fail closed without calling the LLM
        calls_before = generator.calls
        unknown_role_resp = client.post(
            "/query",
            headers={"X-User-Roles": "contractor"},
            json={"query": "How do I fix ERR_VPN_403?"},
        )
        assert unknown_role_resp.status_code == 200
        unknown_body = unknown_role_resp.json()
        assert unknown_body["abstained"] is True
        assert unknown_body["citations"] == []
        assert unknown_body["answer"] == SAFE_REFUSAL_MESSAGE
        assert generator.calls == calls_before
    finally:
        store.close()


def test_query_with_hallucinated_quote_triggers_fail_closed_abstain(tmp_path: Path) -> None:
    def _hallucinating_handler(_sys: str, user_prompt: str) -> str:
        # Pick a real retrieved chunk_id, but invent a quote that does NOT exist in the doc
        chunk_id = ""
        for line in user_prompt.splitlines():
            if line.startswith("chunk_id: "):
                chunk_id = line.split("chunk_id: ", 1)[1].strip()
                break
        return json.dumps(
            {
                "answer": "VPN keys rotate every 7 days.",
                "abstain": False,
                "citations": [
                    {
                        "chunk_id": chunk_id,
                        "quote": "WireGuard keys must be rotated every 7 days automatically.",
                    }
                ],
            }
        )

    generator = ConfigurableFakeGenerator(_hallucinating_handler)
    client, store, _ = _build_test_client(tmp_path, generator)
    try:
        assert client.post("/ingest").status_code == 200

        resp = client.post(
            "/query",
            headers={"X-User-Roles": "employee"},
            json={"query": "How often must WireGuard keys be rotated?"},
        )
        assert resp.status_code == 200
        body = resp.json()

        assert body["abstained"] is True
        assert body["citations"] == []
        assert body["answer"] == SAFE_REFUSAL_MESSAGE
        assert body["debug_trace_id"]
    finally:
        store.close()
