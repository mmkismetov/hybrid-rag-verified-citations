from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    services: dict[str, str]


class IngestRequest(BaseModel):
    manifest_path: str | None = None


class IngestDocumentResult(BaseModel):
    doc_id: str
    status: Literal["indexed", "updated", "skipped_duplicate"]
    chunks_created: int
    content_hash: str


class IngestResponse(BaseModel):
    total_documents: int
    indexed: int
    updated: int
    skipped_duplicate: int
    results: list[IngestDocumentResult]


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    start_offset: int
    end_offset: int
    quote: str


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[Citation] = Field(default_factory=list)
    debug_trace_id: str
