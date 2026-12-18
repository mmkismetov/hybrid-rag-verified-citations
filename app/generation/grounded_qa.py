from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Sequence

from pydantic import BaseModel, Field, ValidationError

from app.clients.ollama import TextGenerator
from app.retrieval.hybrid import RetrievedChunk

GROUNDED_SYSTEM_PROMPT = """You are a strict grounded question-answering assistant.
You must answer the user's question using ONLY the provided context chunks.

Return ONLY valid JSON matching this exact schema (no markdown, no extra text):
{
  "answer": "<concise answer grounded in the chunks, or empty string if abstaining>",
  "abstain": <true or false>,
  "citations": [
    {
      "chunk_id": "<exact chunk_id from the provided context>",
      "quote": "<exact verbatim substring copied from that chunk>"
    }
  ]
}

Rules:
1. Every claim in "answer" MUST be supported by at least one verbatim "quote" from the provided chunks.
2. Copy "chunk_id" and "quote" verbatim from the provided context. Never invent IDs or paraphrase quotes.
3. If the provided context does not contain enough information to answer the question, set "abstain": true, "answer": "", and "citations": [].
"""


class RawCitation(BaseModel):
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class LLMGenerationOutput(BaseModel):
    answer: str = ""
    abstain: bool
    citations: list[RawCitation] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class GenerationResult:
    raw_output: LLMGenerationOutput | None
    abstained: bool
    abstention_reason: str | None = None


def build_grounded_user_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    sections: list[str] = ["Context chunks:"]
    for idx, chunk in enumerate(chunks, start=1):
        sections.append(
            f"--- Chunk {idx} ---\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"doc_id: {chunk.doc_id}\n"
            f"text:\n{chunk.text}"
        )
    sections.append(f"\nQuestion: {query}\n\nRespond with ONLY valid JSON:")
    return "\n\n".join(sections)


def parse_llm_json(raw_text: str) -> LLMGenerationOutput | None:
    """Safely parse raw model text into LLMGenerationOutput, returning None on any error."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        payload = json.loads(cleaned)
        if not isinstance(payload, dict):
            return None
        return LLMGenerationOutput.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


def generate_grounded_answer(
    *,
    query: str,
    chunks: Sequence[RetrievedChunk],
    generator: TextGenerator,
) -> GenerationResult:
    """Build grounded prompt, call Ollama JSON generator, and fail closed on any error."""
    if not chunks:
        return GenerationResult(
            raw_output=None,
            abstained=True,
            abstention_reason="no_relevant_documents",
        )

    user_prompt = build_grounded_user_prompt(query, chunks)
    try:
        raw_response = generator.generate_json(GROUNDED_SYSTEM_PROMPT, user_prompt)
    except Exception:
        return GenerationResult(
            raw_output=None,
            abstained=True,
            abstention_reason="llm_error",
        )

    parsed = parse_llm_json(raw_response)
    if parsed is None:
        return GenerationResult(
            raw_output=None,
            abstained=True,
            abstention_reason="malformed_llm_output",
        )

    if parsed.abstain:
        return GenerationResult(
            raw_output=parsed,
            abstained=True,
            abstention_reason="llm_abstained",
        )

    return GenerationResult(
        raw_output=parsed,
        abstained=False,
        abstention_reason=None,
    )
