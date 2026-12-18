# PLAN: Hybrid RAG with Verified Citations (Zero-Budget MVP)

## Overview

- **Goal:** Build a production-style Retrieval-Augmented Generation (RAG) API where every answer is either backed by exact document citations (`doc_id`, `chunk_id`, `start_offset`, `end_offset`) verified in code against source text, or explicitly returns an abstention/refusal.
- **Zero-Budget Local Stack:**
  - **Runtime & API:** Python 3.12, FastAPI, Pydantic v2, Uvicorn
  - **Orchestration:** Docker Compose (local services, no paid APIs)
  - **Vector Search:** Qdrant (Docker)
  - **Lexical Search:** `rank-bm25`
  - **Embeddings & LLM:** Ollama (`nomic-embed-text` + `llama3.2:3b`)
  - **Testing:** `pytest` (unit + mocked integration + optional live smoke tests)

---

## 1. Inputs & Outputs

### 1.1 Health Check — `GET /health`

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "services": {
    "qdrant": "ok",
    "ollama": "ok"
  }
}
```

### 1.2 Document Ingestion — `POST /ingest`

**Request Payload:**
```json
{
  "doc_id": "policy-001",
  "title": "Refund Policy",
  "content": "Customers may request a full refund within 30 days of purchase if the item is unused.",
  "acl_role": "public",
  "metadata": {
    "source": "handbook"
  }
}
```

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `doc_id` | `str` | Yes | Non-empty unique document identifier. |
| `title` | `str` | Yes | Human-readable document title. |
| `content` | `str` | Yes | Non-empty raw text; character offsets are computed against this exact string. |
| `acl_role` | `str` | Yes | Access control role required to retrieve this document (e.g., `"public"`, `"engineering"`, `"admin"`). |
| `metadata` | `dict[str, str]` | No | Optional flat key-value metadata. Defaults to `{}`. |

**Response Payload (`200 OK` / `201 Created`):**
```json
{
  "doc_id": "policy-001",
  "status": "indexed",
  "chunks_created": 1,
  "content_hash": "e3b0c44298fc1c149afbf4c8996fb924..."
}
```

- `status`: `"indexed"` (new document), `"updated"` (existing `doc_id` with changed content), or `"skipped_duplicate"` (existing `doc_id` with identical `content_hash` and `acl_role`).

### 1.3 Query — `POST /query`

**Request Payload:**
```json
{
  "query": "What is the refund window?",
  "acl_role": "public",
  "top_k": 5
}
```

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `query` | `str` | Yes | Non-empty user question. |
| `acl_role` | `str` | Yes | Caller's access control role. |
| `top_k` | `int` | No | Number of fused chunks to pass to generation (`1 <= top_k <= 20`, default `5`). |

**Response Payload — Verified Answer (`200 OK`):**
```json
{
  "answer": "Customers can request a full refund within 30 days of purchase for unused items.",
  "abstained": false,
  "abstention_reason": null,
  "citations": [
    {
      "doc_id": "policy-001",
      "chunk_id": "policy-001::chunk_0",
      "start_offset": 0,
      "end_offset": 85,
      "quote": "Customers may request a full refund within 30 days of purchase if the item is unused."
    }
  ]
}
```

**Response Payload — Abstention / Refusal (`200 OK`):**
```json
{
  "answer": null,
  "abstained": true,
  "abstention_reason": "no_relevant_documents",
  "citations": []
}
```

**Citation Verification Invariant:**
For every object in `citations[]`:
1. `doc_id` and `chunk_id` exist in the retrieved, ACL-authorized chunk set.
2. `0 <= start_offset < end_offset <= len(original_content)`.
3. `original_content[start_offset:end_offset] == quote`.
4. If `abstained` is `false`, `len(citations) >= 1` and `answer` is non-empty.
5. If `abstained` is `true`, `citations == []` and `abstention_reason` is a non-empty enum value (`"no_relevant_documents"`, `"llm_abstained"`, `"citation_verification_failed"`, `"malformed_llm_output"`).

---

## 2. Edge Cases & Handling

| Edge Case | Risk | Required Behavior |
| --- | --- | --- |
| **No relevant documents** | Empty index, no lexical/vector hits, or all fused scores below threshold causing LLM hallucination. | Short-circuit before LLM generation and return `abstained: true`, `answer: null`, `citations: []`, `abstention_reason: "no_relevant_documents"`. |
| **Hallucinated `doc_id` / `chunk_id` / quote** | LLM invents a document ID, cites a non-retrieved chunk, paraphrases a quote, or returns invalid character offsets. | Run deterministic code-level verification on every citation. Check chunk membership in retrieved context, exact substring match, and exact `start_offset`/`end_offset` alignment. **Fail closed:** if any citation is invalid or zero valid citations remain, discard the LLM answer and return `abstained: true`, `citations: []`, `abstention_reason: "citation_verification_failed"`. |
| **Duplicate ingestion** | Re-ingesting the same document creates duplicate Qdrant points and skews BM25 term frequencies. | Compute deterministic `SHA-256(content + acl_role)`. If `doc_id` exists with the same hash, skip embedding/indexing and return `status: "skipped_duplicate"`. If `doc_id` exists with a different hash, atomically delete old chunks from Qdrant and the BM25 corpus before upserting new chunks (`status: "updated"`). |
| **ACL mismatch** | A user with `acl_role: "public"` queries content indexed under `acl_role: "admin"` and gets leaked snippets or metadata. | Enforce `acl_role` filtering **before** scoring/fusion in both Qdrant (payload filter) and BM25 (filtered document subset), and re-verify `acl_role` in the citation verifier. If only unauthorized docs match, return `abstained: true` with `abstention_reason: "no_relevant_documents"` (never reveal restricted doc existence). |
| **Malformed LLM JSON output** | Small local model (`llama3.2:3b`) outputs invalid JSON or omits required keys. | Parse with strict Pydantic schema validation; on parse/validation failure, fail closed with `abstained: true`, `citations: []`, `abstention_reason: "malformed_llm_output"`. |
| **Whitespace / empty inputs** | Blank `query` or `content` breaks chunking or embeddings. | Reject at API boundary with `422 Unprocessable Entity` via Pydantic validators. |

---

## 3. Step-by-Step Implementation Plan (6 Atomic Steps)

### Step 1: Project Scaffold, Config & Local Infrastructure
- Initialize `pyproject.toml` (Python 3.12, FastAPI, Pydantic v2, `qdrant-client`, `rank-bm25`, `httpx`, `pytest`).
- Create `docker-compose.yml` defining `qdrant` and `ollama` services (plus optional `api` service) with persistent volumes and health checks.
- Implement `app/config.py` (environment-driven settings) and `app/schemas.py` (strict request/response models and abstention reason enum).
- Create minimal `app/main.py` with `GET /health`.

### Step 2: Offset-Preserving Chunker & Deduplication Store
- Implement `app/ingestion/chunker.py` to split raw document `content` into overlapping chunks while preserving exact character offsets (`start_offset`, `end_offset`) relative to the original document string.
- Implement `app/ingestion/registry.py` for deterministic `content_hash` calculation (`SHA-256`) and duplicate/update detection per `doc_id`.
- Enforce the invariant: `doc.content[chunk.start_offset:chunk.end_offset] == chunk.text`.

### Step 3: Hybrid Retrieval Engine (Qdrant + BM25 + RRF + ACL)
- Implement `app/clients/ollama.py` embedding interface (`nomic-embed-text`) with an injectable protocol for deterministic unit testing.
- Implement `app/retrieval/vector_store.py` (Qdrant upsert, delete-by-`doc_id`, and `acl_role`-filtered vector search).
- Implement `app/retrieval/bm25_store.py` (`rank-bm25` index with `doc_id` upsert/delete and `acl_role` pre-filtering).
- Implement `app/retrieval/hybrid.py` combining vector and BM25 rankings via Reciprocal Rank Fusion (RRF) and applying a configurable minimum relevance threshold.

### Step 4: Code-Level Citation Verifier & Abstention Gate
- Implement `app/verification/verifier.py` as a pure, side-effect-free module.
- Given candidate LLM output (`answer`, `abstained`, `citations[]`) and the list of retrieved ACL-authorized chunks:
  - Verify `doc_id`, `chunk_id`, and `acl_role` match a retrieved chunk.
  - Resolve/validate exact `quote` substring match within the chunk and compute/verify exact document-level `start_offset` and `end_offset`.
  - Enforce fail-closed abstention if verification fails or if `abstained=False` has zero valid citations.

### Step 5: LLM Generation Pipeline (`llama3.2:3b`) & RAG Orchestrator
- Extend `app/clients/ollama.py` with structured JSON generation (`llama3.2:3b`, `temperature=0`, `format="json"`).
- Implement `app/generation/prompt.py` to format retrieved chunks with explicit `doc_id`, `chunk_id`, and text, instructing the model to quote verbatim or abstain.
- Implement `app/services/rag_service.py` orchestrating:
  1. Hybrid retrieval (ACL-filtered)
  2. Relevance gate (short-circuit abstain if no relevant chunks)
  3. LLM generation (with strict JSON parsing)
  4. Code-level citation verification

### Step 6: FastAPI Endpoints & End-to-End Integration Tests
- Wire `POST /ingest` and `POST /query` in `app/main.py` using FastAPI dependency injection (`app/dependencies.py`).
- Add comprehensive FastAPI `TestClient` integration tests covering the full pipeline with mocked Ollama/Qdrant adapters and an optional `@pytest.mark.live` smoke test for the Docker Compose stack.

---

## 4. TDD Acceptance Criteria & `pytest` Verification Commands

Every step follows Red → Green → Refactor: write failing tests first, implement the minimal code to pass, then run the step's verification command.

### Step 1 — Scaffold, Config & Schemas
- **Acceptance Criteria:**
  - `GET /health` returns `200 OK` with expected JSON shape.
  - Invalid `IngestRequest` (blank `content` or missing `acl_role`) and invalid `QueryRequest` (`top_k <= 0` or blank `query`) raise Pydantic `ValidationError` / `422`.
  - `QueryResponse` enforces schema invariants for `abstained` and `citations`.
- **Verification Command:**
  ```bash
  pytest tests/unit/test_schemas_and_health.py -v
  ```

### Step 2 — Offset-Preserving Chunker & Deduplication
- **Acceptance Criteria:**
  - Every chunk satisfies `content[chunk.start_offset:chunk.end_offset] == chunk.text`.
  - Overlapping chunks preserve exact character positions, including multi-line and Unicode text.
  - Re-ingesting identical `(doc_id, content, acl_role)` returns `"skipped_duplicate"`; updating content for an existing `doc_id` returns `"updated"`.
- **Verification Command:**
  ```bash
  pytest tests/unit/test_chunker.py tests/unit/test_registry.py -v
  ```

### Step 3 — Hybrid Retrieval (Qdrant + BM25 + RRF + ACL)
- **Acceptance Criteria:**
  - BM25 and vector results are fused via RRF; chunks appearing in both rank higher than single-source hits.
  - Chunks with `acl_role="admin"` are never returned when querying with `acl_role="public"`.
  - Updating or deleting a `doc_id` removes stale chunks from both vector and BM25 stores.
  - Queries with no hits above the relevance threshold return an empty list.
- **Verification Command:**
  ```bash
  pytest tests/unit/test_bm25_store.py tests/unit/test_hybrid_retrieval.py -v
  ```

### Step 4 — Code-Level Citation Verifier
- **Acceptance Criteria:**
  - Exact verbatim quote from a retrieved chunk passes verification with exact document-level `start_offset` and `end_offset`.
  - Hallucinated `doc_id` or `chunk_id` fails verification and forces `abstained=True`, `citations=[]`, `abstention_reason="citation_verification_failed"`.
  - Altered/paraphrased quote or mismatched offsets fail verification and force abstention.
  - Non-abstained answer with empty `citations` fails closed.
  - Citation referencing a chunk with mismatched `acl_role` is rejected.
- **Verification Command:**
  ```bash
  pytest tests/unit/test_verifier.py -v
  ```

### Step 5 — LLM Generation & RAG Orchestrator
- **Acceptance Criteria:**
  - When retrieval returns empty, LLM is **not** called and service returns `abstained=True` (`"no_relevant_documents"`).
  - When LLM returns malformed JSON, service fails closed with `abstained=True` (`"malformed_llm_output"`).
  - When LLM returns valid JSON with a verified quote, service returns `abstained=False` and verified `citations[]`.
  - When LLM returns `abstained=True`, service returns `abstained=True` (`"llm_abstained"`) and `citations=[]`.
- **Verification Command:**
  ```bash
  pytest tests/unit/test_rag_service.py -v
  ```

### Step 6 — FastAPI Endpoints & End-to-End Tests
- **Acceptance Criteria:**
  - `POST /ingest` followed by `POST /query` returns verified citations matching `original_content[start_offset:end_offset]`.
  - Duplicate `POST /ingest` returns `status: "skipped_duplicate"` without duplicating search results.
  - `POST /query` with mismatched `acl_role` returns `abstained: true` and leaks no restricted data.
  - Hallucinated LLM response in API integration test results in `200 OK` with `abstained: true` and `citations: []`.
- **Verification Commands:**
  ```bash
  pytest tests/integration/test_api.py -v
  pytest -m "not live" -v
  ```
  *(Optional live smoke test after `docker compose up -d` and pulling `nomic-embed-text` + `llama3.2:3b`):*
  ```bash
  pytest -m live -v
  ```

---

## 5. Target Repository Structure

```text
hybrid-rag-verified-citations/
├── PLAN.md
├── README.md
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app & routes (/health, /ingest, /query)
│   ├── config.py                # Pydantic Settings (URLs, model names, thresholds)
│   ├── schemas.py               # API & domain Pydantic models
│   ├── dependencies.py          # FastAPI DI wiring
│   ├── clients/
│   │   ├── __init__.py
│   │   └── ollama.py            # Embeddings (nomic-embed-text) & LLM (llama3.2:3b)
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py           # Exact character-offset chunking
│   │   └── registry.py          # Content hashing & duplicate/update tracking
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vector_store.py      # Qdrant wrapper with ACL payload filtering
│   │   ├── bm25_store.py        # rank-bm25 wrapper with ACL pre-filtering
│   │   └── hybrid.py            # Reciprocal Rank Fusion (RRF) + score gating
│   ├── generation/
│   │   ├── __init__.py
│   │   └── prompt.py            # Grounded citation prompt templates
│   ├── verification/
│   │   ├── __init__.py
│   │   └── verifier.py          # Deterministic citation & offset verifier
│   └── services/
│       ├── __init__.py
│       └── rag_service.py       # Ingest & Query orchestration
└── tests/
    ├── conftest.py              # Shared fixtures & fake/mock adapters
    ├── unit/
    │   ├── test_schemas_and_health.py
    │   ├── test_chunker.py
    │   ├── test_registry.py
    │   ├── test_bm25_store.py
    │   ├── test_hybrid_retrieval.py
    │   ├── test_verifier.py
    │   └── test_rag_service.py
    └── integration/
        ├── test_api.py          # FastAPI TestClient end-to-end tests
        └── test_live_smoke.py   # Optional live Docker Compose smoke test (@pytest.mark.live)
```
