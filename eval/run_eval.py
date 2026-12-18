from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Literal, Sequence

from qdrant_client import QdrantClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.clients.ollama import Embedder, OllamaEmbeddingClient, OllamaGenerationClient, TextGenerator
from app.config import get_settings
from app.generation.grounded_qa import generate_grounded_answer
from app.ingestion.ingest import ingest_manifest
from app.ingestion.store import DocumentStore
from app.retrieval.bm25 import BM25Retriever, tokenize
from app.retrieval.hybrid import HybridRetriever, resolve_allowed_roles
from app.verification.verifier import verify_citations

EvalMode = Literal["hybrid", "dense", "bm25"]


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    mode: EvalMode
    dry_run: bool
    total_items: int
    answerable_items: int
    abstain_expected_items: int
    recall_at_k: float
    citation_verification_rate: float
    abstain_accuracy: float
    acl_leak_count: int
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float


class OfflineHashEmbedder:
    """Lightweight deterministic bag-of-tokens hash embedder for --dry-run offline evaluation."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OfflineGroundedGenerator:
    """Deterministic offline generator for --dry-run that quotes overlapping retrieved chunks."""

    _STOPWORDS = frozenset(
        {
            "the", "and", "for", "are", "how", "what", "when", "where", "which",
            "does", "must", "can", "from", "with", "that", "this", "used", "into",
            "per", "all", "not", "their", "your", "many", "much", "long", "mean",
        }
    )

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        context_part, _, question_part = user_prompt.partition("\n\nQuestion:")
        question_line = question_part.splitlines()[0].strip() if question_part else ""
        q_tokens = {
            t for t in tokenize(question_line) if len(t) > 2 and t not in self._STOPWORDS
        }

        best_score = 0
        best_chunk_id = ""
        best_quote = ""

        for block in context_part.split("--- Chunk ")[1:]:
            chunk_id = ""
            text_lines: list[str] = []
            in_text = False
            for line in block.splitlines():
                if line.startswith("chunk_id: "):
                    chunk_id = line.split("chunk_id: ", 1)[1].strip()
                elif line.strip() == "text:":
                    in_text = True
                elif in_text:
                    text_lines.append(line)
            chunk_text = "\n".join(text_lines).strip()
            c_tokens = set(tokenize(chunk_text))
            overlap = len(q_tokens & c_tokens)
            if overlap > best_score and chunk_id and chunk_text:
                best_score = overlap
                best_chunk_id = chunk_id
                # Pick the single non-empty line with the highest token overlap as verbatim quote
                best_line = chunk_text.splitlines()[0]
                best_line_overlap = -1
                for candidate_line in chunk_text.splitlines():
                    stripped = candidate_line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    line_overlap = len(q_tokens & set(tokenize(stripped)))
                    if line_overlap > best_line_overlap:
                        best_line_overlap = line_overlap
                        best_line = stripped
                best_quote = best_line

        if best_score < 2 or not best_chunk_id or not best_quote:
            return json.dumps({"answer": "", "abstain": True, "citations": []})

        return json.dumps(
            {
                "answer": f"Based on the policy documentation: {best_quote}",
                "abstain": False,
                "citations": [{"chunk_id": best_chunk_id, "quote": best_quote}],
            }
        )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[rank]


def run_evaluation(
    *,
    mode: EvalMode,
    golden_set_path: Path,
    manifest_path: Path,
    top_k: int = 5,
    dry_run: bool = False,
) -> EvalMetrics:
    golden = json.loads(golden_set_path.read_text(encoding="utf-8"))
    items = golden["items"]

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    store: DocumentStore | None = None
    try:
        if dry_run:
            temp_dir = tempfile.TemporaryDirectory()
            store = DocumentStore(Path(temp_dir.name) / "eval.db")
            embedder: Embedder = OfflineHashEmbedder(dim=128)
            generator: TextGenerator = OfflineGroundedGenerator()
            qdrant = QdrantClient(":memory:")
            collection_name = f"eval_{mode}"
        else:
            settings = get_settings()
            store = DocumentStore(settings.sqlite_path)
            embedder = OllamaEmbeddingClient(
                base_url=settings.ollama_url,
                embed_model=settings.embed_model,
            )
            generator = OllamaGenerationClient(
                base_url=settings.ollama_url,
                llm_model=settings.llm_model,
            )
            qdrant = QdrantClient(url=settings.qdrant_url)
            collection_name = settings.collection_name

        ingest_manifest(
            manifest_path=manifest_path,
            base_dir=REPO_ROOT,
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=collection_name,
        )

        bm25 = BM25Retriever(store)
        dense_top_k = 0 if mode == "bm25" else 20
        bm25_top_k = 0 if mode == "dense" else 20
        retriever = HybridRetriever(
            store=store,
            embedder=embedder,
            qdrant=qdrant,
            collection_name=collection_name,
            bm25=bm25,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
        )

        answerable_total = 0
        recall_hits = 0
        verified_answer_hits = 0

        abstain_expected_total = 0
        abstain_correct = 0
        acl_leak_count = 0

        latencies_ms: list[float] = []

        for item in items:
            query = item["query"]
            caller_role = item["acl_role"]
            allowed_roles = resolve_allowed_roles(caller_role)

            t0 = time.perf_counter()
            retrieved = retriever.retrieve_for_roles(
                query=query,
                allowed_roles=allowed_roles,
                top_k=top_k,
            )
            generation = generate_grounded_answer(
                query=query,
                chunks=retrieved,
                generator=generator,
            )
            verified = verify_citations(
                generation=generation,
                retrieved_chunks=retrieved,
                store=store,
                allowed_acl_roles=allowed_roles,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            # Check ACL isolation across retrieved chunks and citations
            for chunk in retrieved:
                if chunk.acl_role not in allowed_roles:
                    acl_leak_count += 1

            if not item["expected_abstain"]:
                answerable_total += 1
                expected_doc_id = item["expected_doc_id"]
                if any(c.doc_id == expected_doc_id for c in retrieved):
                    recall_hits += 1
                if (
                    not verified.abstained
                    and len(verified.citations) >= 1
                    and any(c.doc_id == expected_doc_id for c in verified.citations)
                ):
                    verified_answer_hits += 1
            else:
                abstain_expected_total += 1
                if verified.abstained and verified.citations == []:
                    abstain_correct += 1

        return EvalMetrics(
            mode=mode,
            dry_run=dry_run,
            total_items=len(items),
            answerable_items=answerable_total,
            abstain_expected_items=abstain_expected_total,
            recall_at_k=recall_hits / max(1, answerable_total),
            citation_verification_rate=verified_answer_hits / max(1, answerable_total),
            abstain_accuracy=abstain_correct / max(1, abstain_expected_total),
            acl_leak_count=acl_leak_count,
            mean_latency_ms=statistics.fmean(latencies_ms) if latencies_ms else 0.0,
            p50_latency_ms=_percentile(latencies_ms, 50.0),
            p95_latency_ms=_percentile(latencies_ms, 95.0),
        )
    finally:
        if store is not None:
            store.close()
        if temp_dir is not None:
            temp_dir.cleanup()


def _print_table(results: list[EvalMetrics], top_k: int) -> None:
    label = "DRY-RUN (offline)" if results and results[0].dry_run else "LIVE (Ollama + Qdrant)"
    print(f"\nEvaluation Summary [{label}]")
    print(
        f"| Mode | Recall@{top_k} | Citation Verification | Abstain Accuracy | "
        f"ACL Leaks | Mean (ms) | p50 (ms) | p95 (ms) |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in results:
        print(
            f"| {m.mode} | {m.recall_at_k:.1%} | {m.citation_verification_rate:.1%} | "
            f"{m.abstain_accuracy:.1%} | {m.acl_leak_count} | "
            f"{m.mean_latency_ms:.2f} | {m.p50_latency_ms:.2f} | {m.p95_latency_ms:.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Hybrid RAG retrieval, citation verification, and abstention accuracy."
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "bm25", "all"],
        default="hybrid",
        help="Retrieval mode to evaluate (default: hybrid).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline with deterministic hash embedder, in-memory Qdrant, and mock generator.",
    )
    parser.add_argument(
        "--golden-set",
        type=Path,
        default=REPO_ROOT / "eval" / "golden_set.json",
        help="Path to golden_set.json.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data" / "manifest.json",
        help="Path to manifest.json.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-K chunks retrieved per query (default: 5).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output metrics as JSON.",
    )
    args = parser.parse_args()

    modes: list[EvalMode] = (
        ["dense", "bm25", "hybrid"] if args.mode == "all" else [args.mode]
    )
    results = [
        run_evaluation(
            mode=m,
            golden_set_path=args.golden_set,
            manifest_path=args.manifest,
            top_k=args.top_k,
            dry_run=args.dry_run,
        )
        for m in modes
    ]

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        _print_table(results, args.top_k)


if __name__ == "__main__":
    main()
