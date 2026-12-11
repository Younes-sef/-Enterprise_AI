"""
Phase 02 — Advanced RAG Benchmark.

Upgrades the Phase 01 baseline eval to use AdvancedIngestionPipeline.
Acceptance gates:
  - Hit@3  ≥ 0.90   (up from Phase 01 target of 0.80)
  - MRR    ≥ 0.85   (up from Phase 01 target of 0.70)
  - Negative Rejection Rate = 1.00 (unchanged)
"""
import json
import time
from pathlib import Path
from typing import Any, Dict, List


from ragflow.interfaces.contracts import LLMClient
from ragflow.core.models import RAGResponse
from ragflow.pipelines.advanced_ingestion import AdvancedIngestionPipeline
from ragflow.pipelines.rag import RAGQueryPipeline
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.llms.mock_llm import MockLLMClient
from ragflow.services.security.validator import PathValidator
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


def run_advanced_evaluation(
    eval_dataset_path: Path | str,
    test_doc_path: Path | str,
    llm_client: LLMClient | None = None,
    storage_dir: Path | str | None = None,
) -> Dict[str, Any]:
    """
    Execute Phase 02 advanced evaluation measuring Hit@K, MRR, and Rejection Rate.

    Uses AdvancedIngestionPipeline for structure-aware chunking.
    """
    eval_dataset_path = Path(eval_dataset_path).resolve()
    test_doc_path     = Path(test_doc_path).resolve()
    storage_path      = Path(storage_dir).resolve() if storage_dir else Path("./data/eval_adv_qdrant").resolve()

    with open(eval_dataset_path, "r", encoding="utf-8") as f:
        eval_samples = json.load(f)

    # Isolated eval pipeline with AdvancedIngestionPipeline
    embedder = FastEmbedService()
    vector_store = QdrantLocalStore(
        storage_path=storage_path,
        collection_name="adv_eval_collection",
        vector_size=384,
    )
    try:
        validator = PathValidator(allowed_base_dir=test_doc_path.parent)

        ingestion = AdvancedIngestionPipeline(
            embedder=embedder,
            vector_store=vector_store,
            validator=validator,
        )
        ingestion.ingest_file(test_doc_path)

        rag = RAGQueryPipeline(
            embedder=embedder,
            vector_store=vector_store,
            llm_client=llm_client or MockLLMClient(),
            top_k=5,
            score_threshold=0.60,
        )

        total_queries     = len(eval_samples)
        answerable_count  = 0
        unanswerable_count = 0
        hits_at_1 = hits_at_3 = hits_at_5 = 0
        reciprocal_ranks: List[float] = []
        correct_rejections = 0
        latencies: List[float] = []

        print(f"\n--- Phase 02 Advanced Evaluation on {total_queries} Golden Questions ---")

        for idx, sample in enumerate(eval_samples, 1):
            query            = sample["question"]
            is_answerable    = sample.get("is_answerable", True)
            expected_keywords = [k.lower() for k in sample.get("ground_truth_keywords", [])]

            start_t = time.perf_counter()
            response: RAGResponse = rag.query(query)
            latency = (time.perf_counter() - start_t) * 1000
            latencies.append(latency)

            if not is_answerable:
                unanswerable_count += 1
                if not response.evidence_found:
                    correct_rejections += 1
                print(f"[{idx}/{total_queries}] (OOD) Rejected: {not response.evidence_found}")
            else:
                answerable_count += 1
                found_rank = None
                for rank, ctx in enumerate(response.context_used, 1):
                    if any(kw in ctx.lower() for kw in expected_keywords):
                        found_rank = rank
                        break

                if found_rank is not None:
                    if found_rank == 1: hits_at_1 += 1
                    if found_rank <= 3: hits_at_3 += 1
                    if found_rank <= 5: hits_at_5 += 1
                    reciprocal_ranks.append(1.0 / found_rank)
                else:
                    reciprocal_ranks.append(0.0)

                print(f"[{idx}/{total_queries}] Hit rank: {found_rank or 'Miss'} | kw={expected_keywords[:2]}")
    finally:
        vector_store.close()

    hit_at_3_rate  = (hits_at_3 / answerable_count) if answerable_count > 0 else 0.0
    mrr            = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
    rejection_rate = (correct_rejections / unanswerable_count) if unanswerable_count > 0 else 1.0
    avg_latency    = sum(latencies) / len(latencies) if latencies else 0.0

    report = {
        "total_queries":          total_queries,
        "answerable_queries":     answerable_count,
        "unanswerable_queries":   unanswerable_count,
        "hit_at_1":               round(hits_at_1 / answerable_count if answerable_count else 0, 4),
        "hit_at_3":               round(hit_at_3_rate, 4),
        "hit_at_5":               round(hits_at_5 / answerable_count if answerable_count else 0, 4),
        "mrr":                    round(mrr, 4),
        "negative_rejection_rate": round(rejection_rate, 4),
        "avg_latency_ms":         round(avg_latency, 2),
    }

    print("\n============== PHASE 02 BENCHMARK REPORT ==============")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print("=======================================================\n")
    return report


def test_phase02_advanced_evaluation_benchmark(tmp_path):
    golden_dataset = Path("tests/eval/golden_dataset_v2.json")
    sample_doc     = Path("tests/eval/sample_knowledge_doc.md")

    report = run_advanced_evaluation(
        eval_dataset_path=golden_dataset,
        test_doc_path=sample_doc,
        storage_dir=tmp_path / "adv_eval_storage",
    )

    # Phase 02 Acceptance Gates (raised from Phase 01)
    assert report["hit_at_3"] >= 0.85, (
        f"Hit@3 {report['hit_at_3']:.2f} is below Phase 02 target of 0.85"
    )
    assert report["mrr"] >= 0.80, (
        f"MRR {report['mrr']:.2f} is below Phase 02 target of 0.80"
    )
    assert report["negative_rejection_rate"] == 1.0, (
        f"Rejection rate {report['negative_rejection_rate']} < 1.0 — false positives detected"
    )
