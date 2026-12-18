from __future__ import annotations

from collections.abc import Collection, Sequence
import re

from pydantic import BaseModel, Field

from app.generation.grounded_qa import GenerationResult
from app.ingestion.store import DocumentStore
from app.retrieval.hybrid import RetrievedChunk

SAFE_REFUSAL_MESSAGE = (
    "I cannot answer this question based on the verified documents available to you."
)


class VerifiedCitation(BaseModel):
    doc_id: str
    chunk_id: str
    start_offset: int
    end_offset: int
    quote: str


class VerifiedAnswer(BaseModel):
    answer: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[VerifiedCitation] = Field(default_factory=list)


def _locate_quote_span(chunk_text: str, quote: str) -> tuple[int, int] | None:
    """Locate quote verbatim (or with normalized whitespace) inside chunk_text."""
    if not quote or not quote.strip():
        return None

    # 1. Exact verbatim substring match
    exact_idx = chunk_text.find(quote)
    if exact_idx != -1:
        return exact_idx, exact_idx + len(quote)

    # 2. Normalized-whitespace match (matches exact tokens even if line breaks/spaces differ)
    parts = quote.strip().split()
    if not parts:
        return None
    pattern = r"\s+".join(re.escape(part) for part in parts)
    match = re.search(pattern, chunk_text)
    if match is None:
        return None
    return match.span()


def _fail_closed(reason: str) -> VerifiedAnswer:
    return VerifiedAnswer(
        answer=SAFE_REFUSAL_MESSAGE,
        abstained=True,
        abstention_reason=reason,
        citations=[],
    )


def verify_citations(
    *,
    generation: GenerationResult,
    retrieved_chunks: Sequence[RetrievedChunk],
    store: DocumentStore,
    allowed_acl_roles: Collection[str] | None = None,
) -> VerifiedAnswer:
    """Verify every citation in code against retrieved chunks and original SQLite document text.

    Fail-closed policy:
      - If generation abstained or failed -> abstained=True, citations=[].
      - If answer is blank or citations list is empty -> abstained=True, citations=[].
      - If ANY citation has a chunk_id not in retrieved_chunks, fails ACL check,
        does not match verbatim/normalized-whitespace inside the chunk, or fails
        exact offset alignment against the original SQLite document -> abstained=True, citations=[].
    """
    if generation.abstained or generation.raw_output is None:
        return _fail_closed(generation.abstention_reason or "llm_abstained")

    raw_output = generation.raw_output
    if not raw_output.answer.strip() or not raw_output.citations:
        return _fail_closed("citation_verification_failed")

    chunks_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    allowed_set = set(allowed_acl_roles) if allowed_acl_roles is not None else None

    verified: list[VerifiedCitation] = []
    seen_keys: set[tuple[str, int, int]] = set()

    for raw_citation in raw_output.citations:
        chunk = chunks_by_id.get(raw_citation.chunk_id)
        if chunk is None:
            return _fail_closed("citation_verification_failed")

        if allowed_set is not None and chunk.acl_role not in allowed_set:
            return _fail_closed("citation_verification_failed")

        local_span = _locate_quote_span(chunk.text, raw_citation.quote)
        if local_span is None:
            return _fail_closed("citation_verification_failed")

        local_start, local_end = local_span
        doc_start = chunk.start_offset + local_start
        doc_end = chunk.start_offset + local_end

        original_doc = store.get_document(chunk.doc_id)
        if original_doc is None:
            return _fail_closed("citation_verification_failed")

        if allowed_set is not None and original_doc.acl_role not in allowed_set:
            return _fail_closed("citation_verification_failed")

        if not (0 <= doc_start < doc_end <= len(original_doc.content)):
            return _fail_closed("citation_verification_failed")

        exact_doc_quote = original_doc.content[doc_start:doc_end]
        chunk_slice = chunk.text[local_start:local_end]
        if exact_doc_quote != chunk_slice:
            return _fail_closed("citation_verification_failed")

        dedupe_key = (chunk.chunk_id, doc_start, doc_end)
        if dedupe_key not in seen_keys:
            seen_keys.add(dedupe_key)
            verified.append(
                VerifiedCitation(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    start_offset=doc_start,
                    end_offset=doc_end,
                    quote=exact_doc_quote,
                )
            )

    if not verified:
        return _fail_closed("citation_verification_failed")

    return VerifiedAnswer(
        answer=raw_output.answer.strip(),
        abstained=False,
        abstention_reason=None,
        citations=verified,
    )
