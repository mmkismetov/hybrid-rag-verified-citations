from __future__ import annotations

import json
from pathlib import Path

from app.generation.grounded_qa import generate_grounded_answer
from app.ingestion.chunker import chunk_markdown
from app.ingestion.store import ChunkRecord, DocumentRecord, DocumentStore, compute_content_hash
from app.retrieval.hybrid import RetrievedChunk
from app.verification.verifier import SAFE_REFUSAL_MESSAGE, verify_citations

SAMPLE_DOC_CONTENT = (
    "# Corporate VPN & IT Access Policy\n\n"
    "## VPN Client & Key Rotation\n\n"
    "WireGuard client keys must be rotated every 90 days via the Self-Service IT Portal.\n\n"
    "## Troubleshooting Error Codes\n\n"
    "- **ERR_VPN_403**: Indicates an expired or revoked device certificate. "
    "Run `it-cert-renew --force` and re-authenticate with SSO.\n"
)


class FakeGenerator:
    def __init__(self, response: str | Exception) -> None:
        self._response = response
        self.calls = 0

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _seed_store_and_chunks(tmp_path: Path) -> tuple[DocumentStore, list[RetrievedChunk]]:
    store = DocumentStore(tmp_path / "rag.db")
    doc_id = "doc-it-vpn-001"
    acl_role = "employee"
    version = "1.2"
    content_hash = compute_content_hash(SAMPLE_DOC_CONTENT, acl_role, version)

    chunks = chunk_markdown(doc_id, SAMPLE_DOC_CONTENT, max_chars=400, overlap_chars=50)
    store.upsert_document_and_chunks(
        DocumentRecord(
            doc_id=doc_id,
            title="Corporate VPN & IT Access Policy",
            content=SAMPLE_DOC_CONTENT,
            acl_role=acl_role,
            version=version,
            content_hash=content_hash,
        ),
        [
            ChunkRecord(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                text=c.text,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
                acl_role=acl_role,
                version=version,
                content_hash=content_hash,
            )
            for c in chunks
        ],
    )

    retrieved = [
        RetrievedChunk(
            doc_id=c.doc_id,
            chunk_id=c.chunk_id,
            text=c.text,
            start_offset=c.start_offset,
            end_offset=c.end_offset,
            acl_role=acl_role,
            dense_rank=idx,
            bm25_rank=idx,
            rrf_score=2.0 / (60 + idx),
        )
        for idx, c in enumerate(chunks, start=1)
    ]
    return store, retrieved


def test_valid_quote_passes_and_computes_exact_document_offsets(tmp_path: Path) -> None:
    store, retrieved = _seed_store_and_chunks(tmp_path)
    try:
        target_chunk = next(c for c in retrieved if "ERR_VPN_403" in c.text)
        quote = (
            "Indicates an expired or revoked device certificate. "
            "Run `it-cert-renew --force` and re-authenticate with SSO."
        )
        llm_payload = json.dumps(
            {
                "answer": "ERR_VPN_403 means your device certificate is expired or revoked; run `it-cert-renew --force`.",
                "abstain": False,
                "citations": [{"chunk_id": target_chunk.chunk_id, "quote": quote}],
            }
        )

        gen = generate_grounded_answer(
            query="How do I fix ERR_VPN_403?",
            chunks=retrieved,
            generator=FakeGenerator(llm_payload),
        )
        verified = verify_citations(
            generation=gen,
            retrieved_chunks=retrieved,
            store=store,
            allowed_acl_roles={"public", "employee"},
        )

        assert verified.abstained is False
        assert verified.abstention_reason is None
        assert len(verified.citations) == 1

        citation = verified.citations[0]
        assert citation.doc_id == "doc-it-vpn-001"
        assert citation.chunk_id == target_chunk.chunk_id
        assert citation.quote == quote
        assert SAMPLE_DOC_CONTENT[citation.start_offset : citation.end_offset] == quote
        assert citation.start_offset == SAMPLE_DOC_CONTENT.index(quote)
        assert citation.end_offset == citation.start_offset + len(quote)
    finally:
        store.close()


def test_valid_quote_with_normalized_whitespace_resolves_exact_offsets(tmp_path: Path) -> None:
    store, retrieved = _seed_store_and_chunks(tmp_path)
    try:
        target_chunk = next(c for c in retrieved if "90 days" in c.text)
        # Extra whitespace/newline compared to original chunk text
        ws_quote = "WireGuard client keys   must be rotated\nevery 90 days"
        llm_payload = json.dumps(
            {
                "answer": "Keys must be rotated every 90 days.",
                "abstain": False,
                "citations": [{"chunk_id": target_chunk.chunk_id, "quote": ws_quote}],
            }
        )

        gen = generate_grounded_answer(
            query="How often are WireGuard keys rotated?",
            chunks=retrieved,
            generator=FakeGenerator(llm_payload),
        )
        verified = verify_citations(generation=gen, retrieved_chunks=retrieved, store=store)

        assert verified.abstained is False
        assert len(verified.citations) == 1
        citation = verified.citations[0]
        assert SAMPLE_DOC_CONTENT[citation.start_offset : citation.end_offset] == citation.quote
        assert citation.quote == "WireGuard client keys must be rotated every 90 days"
    finally:
        store.close()


def test_hallucinated_chunk_id_triggers_fail_closed_abstain(tmp_path: Path) -> None:
    store, retrieved = _seed_store_and_chunks(tmp_path)
    try:
        llm_payload = json.dumps(
            {
                "answer": "Keys rotate every 90 days.",
                "abstain": False,
                "citations": [
                    {
                        "chunk_id": "doc-it-vpn-001::chunk_999",
                        "quote": "WireGuard client keys must be rotated every 90 days",
                    }
                ],
            }
        )

        gen = generate_grounded_answer(
            query="How often are WireGuard keys rotated?",
            chunks=retrieved,
            generator=FakeGenerator(llm_payload),
        )
        verified = verify_citations(generation=gen, retrieved_chunks=retrieved, store=store)

        assert verified.abstained is True
        assert verified.abstention_reason == "citation_verification_failed"
        assert verified.answer == SAFE_REFUSAL_MESSAGE
        assert verified.citations == []
    finally:
        store.close()


def test_altered_or_nonexistent_quote_triggers_fail_closed_abstain(tmp_path: Path) -> None:
    store, retrieved = _seed_store_and_chunks(tmp_path)
    try:
        target_chunk = next(c for c in retrieved if "90 days" in c.text)
        # Paraphrased / altered quote (60 days instead of 90 days)
        llm_payload = json.dumps(
            {
                "answer": "Keys rotate every 60 days.",
                "abstain": False,
                "citations": [
                    {
                        "chunk_id": target_chunk.chunk_id,
                        "quote": "WireGuard client keys must be rotated every 60 days",
                    }
                ],
            }
        )

        gen = generate_grounded_answer(
            query="How often are WireGuard keys rotated?",
            chunks=retrieved,
            generator=FakeGenerator(llm_payload),
        )
        verified = verify_citations(generation=gen, retrieved_chunks=retrieved, store=store)

        assert verified.abstained is True
        assert verified.abstention_reason == "citation_verification_failed"
        assert verified.answer == SAFE_REFUSAL_MESSAGE
        assert verified.citations == []
    finally:
        store.close()


def test_malformed_llm_json_and_ollama_error_trigger_fail_closed_abstain(tmp_path: Path) -> None:
    store, retrieved = _seed_store_and_chunks(tmp_path)
    try:
        # 1. Malformed non-JSON output
        gen_bad_json = generate_grounded_answer(
            query="What is ERR_VPN_403?",
            chunks=retrieved,
            generator=FakeGenerator("Sure! Here is the answer: {not valid json"),
        )
        verified_bad_json = verify_citations(
            generation=gen_bad_json, retrieved_chunks=retrieved, store=store
        )
        assert verified_bad_json.abstained is True
        assert verified_bad_json.abstention_reason == "malformed_llm_output"
        assert verified_bad_json.answer == SAFE_REFUSAL_MESSAGE
        assert verified_bad_json.citations == []

        # 2. Ollama network / HTTP exception
        gen_err = generate_grounded_answer(
            query="What is ERR_VPN_403?",
            chunks=retrieved,
            generator=FakeGenerator(RuntimeError("Connection refused")),
        )
        verified_err = verify_citations(
            generation=gen_err, retrieved_chunks=retrieved, store=store
        )
        assert verified_err.abstained is True
        assert verified_err.abstention_reason == "llm_error"
        assert verified_err.answer == SAFE_REFUSAL_MESSAGE
        assert verified_err.citations == []
    finally:
        store.close()


def test_empty_citations_when_abstain_false_triggers_fail_closed_abstain(tmp_path: Path) -> None:
    store, retrieved = _seed_store_and_chunks(tmp_path)
    try:
        llm_payload = json.dumps(
            {
                "answer": "Keys rotate every 90 days.",
                "abstain": False,
                "citations": [],
            }
        )

        gen = generate_grounded_answer(
            query="How often are WireGuard keys rotated?",
            chunks=retrieved,
            generator=FakeGenerator(llm_payload),
        )
        verified = verify_citations(generation=gen, retrieved_chunks=retrieved, store=store)

        assert verified.abstained is True
        assert verified.abstention_reason == "citation_verification_failed"
        assert verified.answer == SAFE_REFUSAL_MESSAGE
        assert verified.citations == []
    finally:
        store.close()
