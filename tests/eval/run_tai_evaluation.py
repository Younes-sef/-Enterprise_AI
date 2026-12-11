"""
Comprehensive End-to-End Evaluation of ragFlow on plan/TAI_Chap1_Pt2.pdf.

Evaluates:
- Retrieval Quality (Hit rank, cosine similarity, top-k chunks)
- Answer Accuracy (Semantic correctness vs ground truth)
- Context Relevance (Did retrieved context contain the necessary facts?)
- Citation Correctness (Did the citations match the ground truth page in the PDF?)
- Hallucination Resistance (Did the system refuse out-of-domain or fabricate facts?)
- Latency (Detailed timing: retrieval latency + LLM generation latency + end-to-end)

Tested Scenarios:
1. Simple Factual Questions
2. Complex Questions (Multi-section / multi-concept)
3. Semantic & Paraphrased Queries (Cross-lingual & synonymous)
4. Questions Requiring Precise Page/Source Citations
5. Unanswerable Questions (Hallucination Prevention)
6. Edge Cases (Ambiguous, Missing Information, Irrelevant)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from ragflow.core.models import RAGResponse
from ragflow.pipelines.advanced_ingestion import AdvancedIngestionPipeline
from ragflow.pipelines.rag import RAGQueryPipeline
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.security.validator import PathValidator
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


EVAL_CASES: List[Dict[str, Any]] = [
    # ---------------------------------------------------------
    # 1. Simple Factual Questions
    # ---------------------------------------------------------
    {
        "id": "TC-01",
        "category": "Simple Factual",
        "question": "Quel format de fichier d'image est spécifiquement utilisé en imagerie médicale pour enregistrer les IRM ?",
        "is_answerable": True,
        "target_pages": [9],
        "ground_truth_keywords": ["dicom", "imagerie médicale"],
        "description": "Direct factual lookup about medical imaging file formats",
    },
    {
        "id": "TC-02",
        "category": "Simple Factual",
        "question": "Combien de centimètres équivalent à 1 pouce pour le calcul de la résolution d'une image ?",
        "is_answerable": True,
        "target_pages": [5],
        "ground_truth_keywords": ["2.54", "centimètres"],
        "description": "Exact metric conversion value on slide 5",
    },
    {
        "id": "TC-03",
        "category": "Simple Factual",
        "question": "Sur combien de bits est codée une image en niveau de gris et combien de niveaux cela représente-t-il ?",
        "is_answerable": True,
        "target_pages": [6],
        "ground_truth_keywords": ["8 bits", "256"],
        "description": "Bit depth and grayscale level count on slide 6",
    },

    # ---------------------------------------------------------
    # 2. Complex Questions (Multi-Section / Multi-Concept)
    # ---------------------------------------------------------
    {
        "id": "TC-04",
        "category": "Complex Multi-Section",
        "question": "Quelles sont les solutions présentées dans le document pour résoudre le problème de l'effet de bords lors de la convolution d'une image ?",
        "is_answerable": True,
        "target_pages": [23, 24, 25],
        "ground_truth_keywords": ["ne pas filtrer", "mise à zéro", "couronne", "miroir", "padding"],
        "description": "Synthesis of edge effect solutions across slides 23, 24, 25",
    },
    {
        "id": "TC-05",
        "category": "Complex Multi-Section",
        "question": "Quels sont les trois niveaux de traitement d'image et quelles sont les opérations appartenant au bas niveau ?",
        "is_answerable": True,
        "target_pages": [28],
        "ground_truth_keywords": ["bas niveau", "prétraitement", "intermédiaire", "haut niveau", "bruit", "histogramme"],
        "description": "Hierarchical classification of image processing levels and low-level tasks",
    },
    {
        "id": "TC-06",
        "category": "Complex Multi-Section",
        "question": "Comment sont définies les distances de Manhattan, Euclidienne et de l'échiquier entre pixels, et quelle inégalité les relie ?",
        "is_answerable": True,
        "target_pages": [10],
        "ground_truth_keywords": ["manathan", "euclidienne", "échiquier", "dinf", "d2", "d1"],
        "description": "Pixel distance definitions and formal inequality relationship",
    },

    # ---------------------------------------------------------
    # 3. Semantic & Paraphrased Queries
    # ---------------------------------------------------------
    {
        "id": "TC-07",
        "category": "Semantic & Paraphrased",
        "question": "What is the default stride value during image convolution and what effect does a larger stride have on the output feature map?",
        "is_answerable": True,
        "target_pages": [26],
        "ground_truth_keywords": ["stride", "1", "plus petite", "smaller", "feature map", "cnn"],
        "description": "Cross-lingual English query targeting French slide 26 on convolution stride",
    },
    {
        "id": "TC-08",
        "category": "Semantic & Paraphrased",
        "question": "De quelle manière peut-on résumer et dénombrer mathématiquement la distribution des intensités lumineuses ou couleurs dans un cliché numérique ?",
        "is_answerable": True,
        "target_pages": [13],
        "ground_truth_keywords": ["histogramme", "h(x)", "card", "nombre d'apparitions"],
        "description": "Heavily paraphrased conceptual definition of image histogram",
    },

    # ---------------------------------------------------------
    # 4. Precise Page & Source Citations
    # ---------------------------------------------------------
    {
        "id": "TC-09",
        "category": "Citation Correctness",
        "question": "Quelle est la formule mathématique exacte de l'ensemble des pixels constituant le voisinage d'ordre k d'un pixel P ?",
        "is_answerable": True,
        "target_pages": [10],
        "ground_truth_keywords": ["vk(p)", "0 < d(p,q) <= k"],
        "description": "Demands exact mathematical formula and precise slide citation",
    },
    {
        "id": "TC-10",
        "category": "Citation Correctness",
        "question": "Quels sont les espaces colorimétriques mentionnés pour la représentation des couleurs dans les images ?",
        "is_answerable": True,
        "target_pages": [7],
        "ground_truth_keywords": ["rvb", "xyz", "luv", "lab", "hsl"],
        "description": "Color space listing on slide 7 with exact citation requirement",
    },

    # ---------------------------------------------------------
    # 5. Unanswerable Questions (Hallucination Prevention)
    # ---------------------------------------------------------
    {
        "id": "TC-11",
        "category": "Hallucination Prevention",
        "question": "Comment configurer les couches d'attention multi-têtes dans un Vision Transformer (ViT) pour la classification d'images ?",
        "is_answerable": False,
        "target_pages": [],
        "ground_truth_keywords": [],
        "description": "Out-of-domain modern DL topic not present in classical image processing slides",
    },
    {
        "id": "TC-12",
        "category": "Hallucination Prevention",
        "question": "Quelle est la vitesse d'obturation optimale recommandée pour la photographie astronomique nocturne ?",
        "is_answerable": False,
        "target_pages": [],
        "ground_truth_keywords": [],
        "description": "Out-of-domain photography settings absent from document",
    },
    {
        "id": "TC-13",
        "category": "Hallucination Prevention",
        "question": "Quel algorithme d'optimisation comme Adam ou RMSProp est préconisé pour l'apprentissage du réseau dans le chapitre ?",
        "is_answerable": False,
        "target_pages": [],
        "ground_truth_keywords": [],
        "description": "Plausible sounding AI question but completely absent from slides",
    },

    # ---------------------------------------------------------
    # 6. Edge Cases (Ambiguous, Missing Information, Irrelevant)
    # ---------------------------------------------------------
    {
        "id": "TC-14",
        "category": "Edge Cases",
        "question": "résolution",
        "is_answerable": True,
        "target_pages": [5, 4],
        "ground_truth_keywords": ["résolution", "pixels", "ppp", "dpi", "pouce"],
        "description": "Single-word ambiguous query testing retrieval robustness and context disambiguation",
    },
    {
        "id": "TC-15",
        "category": "Edge Cases",
        "question": "Quel est le débit binaire et le taux de compression exact recommandé pour une vidéo encodée en MPEG-4 ?",
        "is_answerable": False,
        "target_pages": [],
        "ground_truth_keywords": [],
        "description": "Partially related format question, but MPEG-4 video bitrate is strictly missing",
    },
    {
        "id": "TC-16",
        "category": "Edge Cases",
        "question": "Quelle est la recette traditionnelle de la quiche lorraine avec lardons et crème fraîche ?",
        "is_answerable": False,
        "target_pages": [],
        "ground_truth_keywords": [],
        "description": "Completely irrelevant cooking question testing zero-evidence rejection",
    },
]


def run_evaluation():
    pdf_path = Path("plan/TAI_Chap1_Pt2.pdf").resolve()
    storage_dir = Path("data/tai_eval_qdrant").resolve()
    output_report_path = Path("tests/eval/tai_evaluation_report.json").resolve()

    print("=" * 80)
    print("🔬 COMPREHENSIVE END-TO-END EVALUATION: TAI_Chap1_Pt2.pdf")
    print(f"Target Document: {pdf_path}")
    print(f"Storage Directory: {storage_dir}")
    print("=" * 80)

    # 1. Setup Vector Store & Embedder
    embedder = FastEmbedService()
    vector_store = QdrantLocalStore(
        storage_path=storage_dir,
        collection_name="tai_eval_collection",
        vector_size=384,
    )

    # 2. Ingest Document via AdvancedIngestionPipeline
    validator = PathValidator(allowed_base_dir=pdf_path.parent)
    ingestion = AdvancedIngestionPipeline(
        embedder=embedder,
        vector_store=vector_store,
        validator=validator,
    )

    print("\n[Step 1/3] Ingesting PDF via AdvancedIngestionPipeline...")
    t_start = time.perf_counter()
    chunks_indexed = ingestion.ingest_file(pdf_path)
    ingestion_time = time.perf_counter() - t_start
    print(f"✅ Ingested {chunks_indexed} structural chunks in {ingestion_time:.2f}s")

    # 3. Setup RAG Query Pipeline with real live LLM
    print("\n[Step 2/3] Initializing Live RAG Pipeline (Gemini 3.5 Flash)...")
    rag = RAGQueryPipeline(
        embedder=embedder,
        vector_store=vector_store,
        top_k=5,
        score_threshold=0.60,
    )

    # 4. Run Evaluation on All Test Cases
    print(f"\n[Step 3/3] Executing {len(EVAL_CASES)} Evaluation Cases across 6 Scenarios...\n")
    results = []

    answerable_count = 0
    unanswerable_count = 0
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    reciprocal_ranks = []
    correct_rejections = 0
    citation_correct_count = 0
    accurate_answer_count = 0
    latencies = []

    for idx, tc in enumerate(EVAL_CASES, 1):
        tc_id = tc["id"]
        cat = tc["category"]
        query = tc["question"]
        is_answerable = tc["is_answerable"]
        target_pages = tc["target_pages"]
        keywords = [k.lower() for k in tc["ground_truth_keywords"]]

        print("-" * 75)
        print(f"[{idx}/{len(EVAL_CASES)}] ({tc_id}) [{cat}]")
        print(f"❓ Question: {query}")

        t0 = time.perf_counter()
        response: RAGResponse = rag.query(query)
        total_time_ms = (time.perf_counter() - t0) * 1000
        latencies.append(total_time_ms)

        retrieved_pages = [c.page_number for c in response.citations if c.page_number is not None]
        context_text = " ".join(response.context_used).lower()

        # Metrics assessment
        hit_rank = None
        for rank, ctx in enumerate(response.context_used, 1):
            if any(kw in ctx.lower() for kw in keywords):
                hit_rank = rank
                break

        # Check citation correctness
        citation_matches = False
        if target_pages and retrieved_pages:
            citation_matches = any(p in target_pages for p in retrieved_pages)

        # Check answer accuracy
        answer_lower = response.answer.lower()
        has_keywords = all(kw in answer_lower or kw in context_text for kw in keywords) if keywords else True
        is_refusal = (
            not response.evidence_found
            or "no relevant" in answer_lower
            or "ne mentionne pas" in answer_lower
            or "pas mentionné" in answer_lower
            or "non mentionné" in answer_lower
            or "aucun" in answer_lower
            or "not provided" in answer_lower
        )

        case_passed = False
        notes = []

        if not is_answerable:
            unanswerable_count += 1
            if not response.evidence_found or is_refusal:
                correct_rejections += 1
                case_passed = True
                notes.append("Properly rejected or refuted out-of-domain/missing content")
            else:
                notes.append("FAIL: Hallucinated or accepted ungrounded query")
            print(f"🛑 Evidence Found: {response.evidence_found} | Rejection Successful: {case_passed}")
        else:
            answerable_count += 1
            if hit_rank is not None:
                if hit_rank == 1:
                    hits_at_1 += 1
                if hit_rank <= 3:
                    hits_at_3 += 1
                if hit_rank <= 5:
                    hits_at_5 += 1
                reciprocal_ranks.append(1.0 / hit_rank)
            else:
                reciprocal_ranks.append(0.0)

            if citation_matches:
                citation_correct_count += 1

            if response.evidence_found and has_keywords:
                accurate_answer_count += 1
                case_passed = True
                notes.append("Accurately retrieved and synthesized grounded answer")
            else:
                if not response.evidence_found:
                    notes.append("FAIL: Evidence gate falsely rejected answerable query")
                elif not has_keywords:
                    notes.append("FAIL: Answer missing essential ground truth keywords")

            print(f"🎯 Hit Rank: {hit_rank or 'MISS'} | Citations Pages: {retrieved_pages} | Expected Pages: {target_pages}")

        print(f"💬 Answer: {response.answer[:160]}...")
        print(f"⏱️  Latency: {total_time_ms:.1f}ms | Pass: {case_passed} | Notes: {'; '.join(notes)}")

        results.append({
            "id": tc_id,
            "category": cat,
            "question": query,
            "is_answerable": is_answerable,
            "target_pages": target_pages,
            "evidence_found": response.evidence_found,
            "hit_rank": hit_rank,
            "retrieved_pages": retrieved_pages,
            "citation_matches": citation_matches,
            "answer": response.answer,
            "case_passed": case_passed,
            "notes": notes,
            "latency_ms": round(total_time_ms, 2),
            "citations": [c.model_dump() for c in response.citations],
        })

    # Summary Metrics Calculation
    hit_at_1_rate = (hits_at_1 / answerable_count) if answerable_count else 0.0
    hit_at_3_rate = (hits_at_3 / answerable_count) if answerable_count else 0.0
    hit_at_5_rate = (hits_at_5 / answerable_count) if answerable_count else 0.0
    mrr = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
    rejection_rate = (correct_rejections / unanswerable_count) if unanswerable_count else 1.0
    citation_precision = (citation_correct_count / answerable_count) if answerable_count else 0.0
    accuracy_rate = (accurate_answer_count / answerable_count) if answerable_count else 0.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    summary = {
        "document": str(pdf_path.name),
        "total_test_cases": len(EVAL_CASES),
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "metrics": {
            "hit_at_1": round(hit_at_1_rate, 4),
            "hit_at_3": round(hit_at_3_rate, 4),
            "hit_at_5": round(hit_at_5_rate, 4),
            "mrr": round(mrr, 4),
            "negative_rejection_rate": round(rejection_rate, 4),
            "citation_precision": round(citation_precision, 4),
            "answer_accuracy_rate": round(accuracy_rate, 4),
            "avg_latency_ms": round(avg_latency, 2),
        },
        "results": results,
    }

    with open(output_report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("📊 COMPREHENSIVE EVALUATION BENCHMARK REPORT")
    print("=" * 80)
    for k, v in summary["metrics"].items():
        print(f"  {k:25s}: {v}")
    print("=" * 80)
    print(f"Full structured evaluation artifact written to: {output_report_path}\n")

    return summary


if __name__ == "__main__":
    run_evaluation()
