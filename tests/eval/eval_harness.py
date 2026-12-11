import json
import time
from pathlib import Path
from typing import List, Dict, Any

from ragflow.core.models import RAGResponse
from ragflow.interfaces.contracts import LLMClient
from ragflow.pipelines.ingestion import IngestionPipeline
from ragflow.pipelines.rag import RAGQueryPipeline
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.llms.mock_llm import MockLLMClient
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


def run_baseline_evaluation(
    eval_dataset_path: Path | str,
    test_doc_path: Path | str,
    llm_client: LLMClient | None = None,
    storage_dir: Path | str | None = None,
) -> Dict[str, Any]:
    """Execute Phase 01 baseline evaluation measuring Hit@K, MRR, and Rejection Rate.
    
    Args:
        eval_dataset_path: Path to JSON golden evaluation set.
        test_doc_path: Document to index for retrieval.
        llm_client: LLM client (defaults to configured provider).
        storage_dir: Qdrant storage path for isolated evaluation.
        
    Returns:
        Dict[str, Any]: Benchmark evaluation metrics.
    """
    eval_dataset_path = Path(eval_dataset_path).resolve()
    test_doc_path = Path(test_doc_path).resolve()
    storage_path = Path(storage_dir).resolve() if storage_dir else Path("./data/eval_qdrant").resolve()

    with open(eval_dataset_path, "r", encoding="utf-8") as f:
        eval_samples = json.load(f)

    # 1. Setup isolated evaluation pipeline
    embedder = FastEmbedService()
    vector_store = QdrantLocalStore(
        storage_path=storage_path,
        collection_name="eval_collection",
        vector_size=384,
    )
    try:
        ingestion = IngestionPipeline(
            embedder=embedder,
            vector_store=vector_store,
        )
        ingestion.ingest_file(test_doc_path)

        rag = RAGQueryPipeline(
            embedder=embedder,
            vector_store=vector_store,
            llm_client=llm_client or MockLLMClient(),
            top_k=5,
            score_threshold=0.60,
        )

        # 2. Benchmark metrics counters
        total_queries = len(eval_samples)
        answerable_count = 0
        unanswerable_count = 0
        
        hits_at_1 = 0
        hits_at_3 = 0
        hits_at_5 = 0
        reciprocal_ranks: List[float] = []
        correct_rejections = 0
        latencies: List[float] = []

        print(f"\n--- Starting Evaluation on {total_queries} Golden Questions ---")

        for idx, sample in enumerate(eval_samples, 1):
            query = sample["question"]
            is_answerable = sample.get("is_answerable", True)
            expected_keywords = [k.lower() for k in sample.get("ground_truth_keywords", [])]

            start_t = time.perf_counter()
            response: RAGResponse = rag.query(query)
            latency = (time.perf_counter() - start_t) * 1000
            latencies.append(latency)

            if not is_answerable:
                unanswerable_count += 1
                # Negative rejection gate check
                if not response.evidence_found:
                    correct_rejections += 1
                print(f"[{idx}/{total_queries}] (Out-of-Domain) Evidence Rejected: {not response.evidence_found}")
            else:
                answerable_count += 1
                # Check retrieval ranking
                found_rank = None
                for rank, context_chunk in enumerate(response.context_used, 1):
                    chunk_lower = context_chunk.lower()
                    if any(kw in chunk_lower for kw in expected_keywords):
                        found_rank = rank
                        break

                if found_rank is not None:
                    if found_rank == 1:
                        hits_at_1 += 1
                    if found_rank <= 3:
                        hits_at_3 += 1
                    if found_rank <= 5:
                        hits_at_5 += 1
                    reciprocal_ranks.append(1.0 / found_rank)
                else:
                    reciprocal_ranks.append(0.0)

                print(f"[{idx}/{total_queries}] Answerable Hit Rank: {found_rank or 'Miss'}")
    finally:
        vector_store.close()

    # Compute aggregate metrics
    hit_at_1_rate = (hits_at_1 / answerable_count) if answerable_count > 0 else 0.0
    hit_at_3_rate = (hits_at_3 / answerable_count) if answerable_count > 0 else 0.0
    hit_at_5_rate = (hits_at_5 / answerable_count) if answerable_count > 0 else 0.0
    mrr = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
    rejection_rate = (correct_rejections / unanswerable_count) if unanswerable_count > 0 else 1.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    report = {
        "total_queries": total_queries,
        "answerable_queries": answerable_count,
        "unanswerable_queries": unanswerable_count,
        "hit_at_1": round(hit_at_1_rate, 4),
        "hit_at_3": round(hit_at_3_rate, 4),
        "hit_at_5": round(hit_at_5_rate, 4),
        "mrr": round(mrr, 4),
        "negative_rejection_rate": round(rejection_rate, 4),
        "avg_latency_ms": round(avg_latency, 2),
    }

    print("\n================ BENCHMARK EVALUATION REPORT ================")
    for k, v in report.items():
        print(f"{k}: {v}")
    print("============================================================\n")

    return report
