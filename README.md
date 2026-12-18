# Hybrid RAG with Verified Citations

Production-style, zero-budget Retrieval-Augmented Generation (RAG) API built with **Python 3.12**, **FastAPI**, **Qdrant**, **BM25 (`rank-bm25`)**, **SQLite**, and **Ollama** (`nomic-embed-text` + `llama3.2:3b`).

Every non-abstained answer is backed by **code-verified citations** (`doc_id`, `chunk_id`, exact `start_offset`, `end_offset`, and verbatim `quote` aligned to the original source document). If evidence is missing, restricted by ACL, or fails verification, the API **fails closed** and abstains.

---

## Architecture

```text
Ingestion (POST /ingest)
  data/manifest.json + data/docs/*.md
        │
        ▼
  Heading-Aware Chunker (exact [start_offset:end_offset] slices)
        │  content_hash (SHA-256) idempotency check
        ├──► SQLite (documents + chunks + offsets + acl_role + version)
        ├──► Qdrant (nomic-embed-text vectors + ACL payload)
        └──► BM25 Index (rebuilt from SQLite chunks)

Query (POST /query + X-User-Roles header)
  Caller Roles ──► Fail-Closed ACL Resolution
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
  Qdrant Dense Search            BM25 Sparse Search
  (ACL payload filter)           (ACL pre-filtered corpus)
        └───────────────┬───────────────┘
                        ▼
           Reciprocal Rank Fusion (RRF, k=60)
                        │
                        ▼
        Grounded JSON QA (Ollama llama3.2:3b, temp=0)
                        │
                        ▼
         Deterministic Citation Verifier (Fail-Closed)
      (chunk membership + verbatim/ws quote + SQLite offsets)
                        │
                        ▼
         Verified Answer + Citations[]  OR  Safe Abstention
```

---

## Security & Verification Guarantees

- **Pre-Ranking ACL Enforcement:** Access control (`public`, `employee`, `admin`, `finance`) is applied **before** vector scoring (Qdrant `MatchAny` payload filter) and **before** BM25 corpus construction/IDF scoring, then re-checked during SQLite hydration and citation verification. Unknown or blank roles fail closed with zero retrieval.
- **Zero-Leakage Refusal:** Unauthorized queries return the exact same response shape and refusal message (`abstained: true`, `citations: []`) as out-of-scope queries — never leaking restricted `doc_id`s or existence.
- **Fail-Closed Citation Verification:** Model-supplied offsets are never trusted. Code locates each quote verbatim (or with normalized whitespace) inside the retrieved chunk, computes exact document-level `start_offset` and `end_offset`, and asserts `original_doc.content[start_offset:end_offset] == quote`. Any hallucinated `chunk_id`, altered quote, malformed JSON, or empty `citations[]` overrides the response to `abstained: true`, `citations: []`.
- **Idempotent Ingestion:** Documents are hashed (`SHA-256` over `content + acl_role + version`). Unchanged documents are skipped with zero re-embedding; updated documents replace stale chunks atomically in both SQLite and Qdrant.

---

## Quickstart

### 1. Start Qdrant (Docker Compose)
```bash
docker compose up -d qdrant
```

### 2. Pull Local Ollama Models (for Live Mode)
```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

### 3. Setup Python 3.12 Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 4. Run Tests (Fast, 100% Offline)
```powershell
pytest -v
```

### 5. Start the API
```powershell
uvicorn app.main:app --reload --port 8000
```

---

## API Examples

### Health Check
```bash
curl http://localhost:8000/health
```

### Ingest Corpus (`data/manifest.json`)
```bash
curl -X POST http://localhost:8000/ingest
```

### Query as `employee` (Allowed Document)
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -H "X-User-Roles: employee" \
  -d '{"query": "What does error code ERR_VPN_403 mean?", "top_k": 5}'
```

**Example Verified Response:**
```json
{
  "answer": "ERR_VPN_403 indicates an expired or revoked device certificate; run `it-cert-renew --force` and re-authenticate with SSO.",
  "abstained": false,
  "citations": [
    {
      "doc_id": "doc-it-vpn-001",
      "chunk_id": "doc-it-vpn-001::chunk_2",
      "start_offset": 405,
      "end_offset": 519,
      "quote": "Indicates an expired or revoked device certificate. Run `it-cert-renew --force` and re-authenticate with SSO."
    }
  ],
  "debug_trace_id": "a1b2c3d4e5f6..."
}
```

### Query as `employee` on Restricted `admin` Document (Fail-Closed Abstention)
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -H "X-User-Roles: employee" \
  -d '{"query": "What is the break-glass approval code for bastion-prod-01.internal?"}'
```

**Response:**
```json
{
  "answer": "I cannot answer this question based on the verified documents available to you.",
  "abstained": true,
  "citations": [],
  "debug_trace_id": "f6e5d4c3b2a1..."
}
```

---

## Evaluation (`eval/golden_set.json`)

Evaluated across 21 golden QA items (13 answerable, 4 out-of-scope unanswerable, 4 ACL-restricted).

> **Note:** The metrics below are measured using `--dry-run` offline mode (deterministic hash embedder + in-memory Qdrant + offline grounded generator). Run the live command below against Docker Qdrant + Ollama (`nomic-embed-text` + `llama3.2:3b`) to capture live model benchmarks.

| Mode | Recall@5 | Citation Verification | Abstain Accuracy | ACL Leaks | Mean (ms) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` (dry-run) | 100.0% | 100.0% | 100.0% | 0 | 3.34 | 3.24 | 5.62 |
| `bm25` (dry-run) | 100.0% | 100.0% | 100.0% | 0 | 1.69 | 1.68 | 2.80 |
| `hybrid` (dry-run) | 100.0% | 100.0% | 100.0% | 0 | 3.17 | 3.22 | 4.28 |

**Run evaluation:**
```powershell
# Offline dry-run comparison (no Ollama/Qdrant required)
python eval/run_eval.py --mode all --dry-run

# Live evaluation (requires running Qdrant + Ollama)
python eval/run_eval.py --mode all
```
