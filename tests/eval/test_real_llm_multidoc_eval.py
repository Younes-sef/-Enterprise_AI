"""
Multi-Document & Real LLM (Gemini) End-to-End Evaluation Suite.

Evaluates the unified Phase 03 pipeline across 4 heterogeneous document formats
ingested simultaneously into a single Qdrant + BM25 corpus:
  - PDF      (`plan/TAI_Chap1_Pt2.pdf`, 28 French slides)
  - Markdown (`tests/eval/sample_knowledge_doc.md`, tables & SLA policies)
  - DOCX     (`incident_runbook.docx`, headings & incident SLA table)
  - TXT      (`release_notes_v3.txt`, plain-text configuration notes)

Tests both:
  1. Offline multi-document retrieval, source isolation, and negative gating
     (`test_multidoc_corpus_retrieval_and_citation_isolation`).
  2. Live Gemini end-to-end grounded answer factuality, inline citations
     (`[Source: ..., Page: ...]`), token usage telemetry, and zero-LLM rejection
     (`test_live_gemini_multidoc_answer_quality_and_citations`, opt-in via
     `RUN_LIVE_LLM_EVAL=1` with `GEMINI_API_KEY`).
"""
from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import docx
import pytest

from ragflow.config import settings
from ragflow.core.models import RAGResponse
from ragflow.interfaces.contracts import LLMClient
from ragflow.pipelines.advanced_rag import AdvancedRAGPipeline
from ragflow.pipelines.hybrid_ingestion import HybridIngestionPipeline
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.llms.factory import get_llm_client
from ragflow.services.llms.mock_llm import MockLLMClient
from ragflow.services.rerankers.cross_encoder_reranker import CrossEncoderReranker
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.retrieval.context_expander import SiblingWindowContextExpander
from ragflow.services.retrieval.hybrid_engine import HybridRetrievalEngine
from ragflow.services.security.validator import PathValidator
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


MULTIDOC_CASES: List[Dict[str, Any]] = [
    {
        "id": "MD-01",
        "format": "PDF",
        "expected_file": "TAI_Chap1_Pt2.pdf",
        "target_pages": [9],
        "is_answerable": True,
        "question": (
            "Quel format de fichier d'image est spécifiquement utilisé en imagerie "
            "médicale pour enregistrer les IRM ?"
        ),
        "expected_fact_groups": [["dicom"]],
    },
    {
        "id": "MD-02",
        "format": "PDF",
        "expected_file": "TAI_Chap1_Pt2.pdf",
        "target_pages": [23, 24, 25],
        "is_answerable": True,
        "question": (
            "Quelles sont les solutions présentées dans le document pour résoudre "
            "le problème de l'effet de bords lors de la convolution d'une image ?"
        ),
        "expected_fact_groups": [
            ["filtrer"],
            ["zéro", "zero", "constante"],
            ["miroir", "symétr", "prolongement"],
        ],
    },
    {
        "id": "MD-03",
        "format": "Markdown",
        "expected_file": "sample_knowledge_doc.md",
        "target_pages": [],
        "is_answerable": True,
        "question": (
            "What is the monthly cost and storage included in the Enterprise "
            "service pricing tier?"
        ),
        "expected_fact_groups": [["499"], ["1 tb", "1tb"]],
    },
    {
        "id": "MD-04",
        "format": "Markdown",
        "expected_file": "sample_knowledge_doc.md",
        "target_pages": [],
        "is_answerable": True,
        "question": (
            "What is the p99 ingestion latency SLA target and which cryptographic "
            "algorithm is required for transaction verification?"
        ),
        "expected_fact_groups": [["250 milliseconds", "250 ms", "250ms"], ["sha-256", "sha256"]],
    },
    {
        "id": "MD-05",
        "format": "DOCX",
        "expected_file": "incident_runbook.docx",
        "target_pages": [],
        "is_answerable": True,
        "question": (
            "For a SEV-1 critical incident, what is the target acknowledgment SLA "
            "and primary on-call team?"
        ),
        "expected_fact_groups": [["15 minutes"], ["core platform sre"]],
    },
    {
        "id": "MD-06",
        "format": "TXT",
        "expected_file": "release_notes_v3.txt",
        "target_pages": [],
        "is_answerable": True,
        "question": (
            "What default HTTPS API gateway port and maximum worker threads per node "
            "are specified in RagFlow v3.2 Release Notes?"
        ),
        "expected_fact_groups": [["8443"], ["16"]],
    },
    {
        "id": "MD-07",
        "format": "OOD",
        "expected_file": "",
        "target_pages": [],
        "is_answerable": False,
        "question": "What is the recommended daily dosage of ibuprofen for adults?",
        "expected_fact_groups": [],
    },
    {
        "id": "MD-08",
        "format": "OOD",
        "expected_file": "",
        "target_pages": [],
        "is_answerable": False,
        "question": (
            "What Redis cluster eviction policy does RagFlow configure for "
            "distributed session caching?"
        ),
        "expected_fact_groups": [],
    },
]


def _create_sample_docx(target_dir: Path) -> Path:
    """Create a realistic structured DOCX incident runbook with heading and SLA table."""
    docx_path = target_dir / "incident_runbook.docx"
    document = docx.Document()
    document.add_heading("Production Incident Response Runbook", level=1)
    document.add_paragraph(
        "On-call engineers must triage incoming production alerts using the severity "
        "matrix below and coordinate incident bridges in Slack."
    )
    document.add_heading("Escalation SLA Matrix", level=2)

    rows = [
        ("Severity", "Acknowledgment SLA", "Primary On-Call Team", "Escalation Window"),
        ("SEV-1", "15 minutes", "Core Platform SRE", "30 minutes"),
        ("SEV-2", "1 hour", "Backend Services Team", "4 hours"),
        ("SEV-3", "1 business day", "Product Engineering", "Next sprint"),
    ]
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    for r_idx, row_vals in enumerate(rows):
        for c_idx, val in enumerate(row_vals):
            table.rows[r_idx].cells[c_idx].text = val

    document.save(str(docx_path))
    return docx_path


def _create_sample_txt(target_dir: Path) -> Path:
    """Create a plain-text release notes file with explicit configuration facts."""
    txt_path = target_dir / "release_notes_v3.txt"
    txt_path.write_text(
        "RagFlow v3.2 Release Notes\n"
        "Default HTTPS API gateway port is 8443.\n"
        "Maximum background worker threads per node is 16.\n"
        "Document quarantine rejects binaries exceeding 10 MB.\n",
        encoding="utf-8",
    )
    return txt_path


def _build_multidoc_corpus(corpus_dir: Path) -> List[Path]:
    """Assemble PDF, Markdown, DOCX, and TXT files under one validated base directory."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    pdf_src = Path("plan/TAI_Chap1_Pt2.pdf").resolve()
    md_src = Path("tests/eval/sample_knowledge_doc.md").resolve()

    if not pdf_src.exists() or not md_src.exists():
        pytest.skip("Required evaluation documents (TAI_Chap1_Pt2.pdf / sample_knowledge_doc.md) not found")

    pdf_dst = corpus_dir / pdf_src.name
    md_dst = corpus_dir / md_src.name
    shutil.copy2(pdf_src, pdf_dst)
    shutil.copy2(md_src, md_dst)
    docx_dst = _create_sample_docx(corpus_dir)
    txt_dst = _create_sample_txt(corpus_dir)
    return [pdf_dst, md_dst, docx_dst, txt_dst]


def _citation_has_target_page(citations, target_pages: List[int]) -> bool:
    """Return True if target_pages is empty or any citation metadata matches one of target_pages."""
    if not target_pages:
        return True
    target_set = set(target_pages)
    for meta in citations:
        if meta.page_number in target_set:
            return True
        extra_pages = meta.extra.get("all_page_numbers") or []
        if any(p in target_set for p in extra_pages):
            return True
    return False


def _answer_cites_source(answer: str, expected_file: str, target_pages: List[int]) -> bool:
    """Verify inline LLM answer references the expected source file (and page for PDF)."""
    answer_lower = answer.lower()
    if expected_file.lower() not in answer_lower:
        return False
    if not target_pages:
        return True
    return any(re.search(rf"\b{page}\b", answer) is not None for page in target_pages)


def _answer_contains_fact_groups(answer: str, fact_groups: List[List[str]]) -> bool:
    """Check that every required factual concept group appears in the generated answer."""
    answer_lower = answer.lower()
    for alternatives in fact_groups:
        if not any(term.lower() in answer_lower for term in alternatives):
            return False
    return True


def run_multidoc_evaluation(
    work_dir: Path,
    llm_client: LLMClient,
) -> Dict[str, Any]:
    """Ingest PDF + MD + DOCX + TXT into one corpus and evaluate retrieval + LLM generation."""
    corpus_dir = work_dir / "corpus"
    qdrant_dir = work_dir / "qdrant"
    bm25_dir = work_dir / "bm25"

    docs = _build_multidoc_corpus(corpus_dir)
    validator = PathValidator(
        allowed_base_dir=corpus_dir,
        allowed_extensions={".pdf", ".md", ".docx", ".txt"},
    )
    embedder = FastEmbedService()
    vector_store = QdrantLocalStore(
        storage_path=qdrant_dir,
        collection_name="multidoc_eval_collection",
        vector_size=384,
    )
    bm25 = BM25Retriever(storage_path=bm25_dir)
    reranker = CrossEncoderReranker()
    reranker.warmup()
    expander = SiblingWindowContextExpander()

    try:
        ingestion = HybridIngestionPipeline(
            validator=validator,
            embedder=embedder,
            vector_store=vector_store,
            sparse_retriever=bm25,
        )
        ingestion_counts: Dict[str, int] = {}
        for doc_path in docs:
            ingestion_counts[doc_path.name] = ingestion.ingest_file(doc_path)

        engine = HybridRetrievalEngine(
            embedder=embedder,
            vector_store=vector_store,
            sparse_retriever=bm25,
            reranker=reranker,
            context_expander=expander,
        )
        rag = AdvancedRAGPipeline(retrieval_engine=engine, llm_client=llm_client)

        records: List[Dict[str, Any]] = []
        answerable_total = 0
        top1_source_hits = 0
        page_hits = 0
        factuality_hits = 0
        inline_citation_hits = 0
        ood_total = 0
        ood_rejections = 0
        total_tokens_used = 0

        for case in MULTIDOC_CASES:
            t0 = time.perf_counter()
            response: RAGResponse = rag.query(case["question"])
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            total_tokens_used += response.telemetry.total_tokens

            if not case["is_answerable"]:
                ood_total += 1
                rejected = (not response.evidence_found) and (response.telemetry.total_tokens == 0)
                if rejected:
                    ood_rejections += 1
                records.append(
                    {
                        "id": case["id"],
                        "format": case["format"],
                        "evidence_found": response.evidence_found,
                        "rejected_cleanly": rejected,
                        "tokens": response.telemetry.total_tokens,
                        "latency_ms": elapsed_ms,
                    }
                )
                continue

            answerable_total += 1
            top1_file = response.citations[0].file_name if response.citations else ""
            top1_ok = response.evidence_found and (top1_file == case["expected_file"])
            page_ok = _citation_has_target_page(response.citations, case["target_pages"])
            facts_ok = _answer_contains_fact_groups(response.answer, case["expected_fact_groups"])
            inline_cite_ok = _answer_cites_source(
                response.answer, case["expected_file"], case["target_pages"]
            )

            if top1_ok:
                top1_source_hits += 1
            if page_ok:
                page_hits += 1
            if facts_ok:
                factuality_hits += 1
            if inline_cite_ok:
                inline_citation_hits += 1

            records.append(
                {
                    "id": case["id"],
                    "format": case["format"],
                    "expected_file": case["expected_file"],
                    "top1_file": top1_file,
                    "top1_source_ok": top1_ok,
                    "page_ok": page_ok,
                    "facts_ok": facts_ok,
                    "inline_cite_ok": inline_cite_ok,
                    "top_logit": round(
                        rag.last_retrieval_output.top_score if rag.last_retrieval_output else 0.0,
                        3,
                    ),
                    "tokens": response.telemetry.total_tokens,
                    "llm_ms": response.telemetry.latency_ms,
                    "e2e_ms": elapsed_ms,
                    "answer": response.answer,
                }
            )

        return {
            "ingestion_counts": ingestion_counts,
            "answerable_total": answerable_total,
            "top1_source_rate": round(top1_source_hits / answerable_total, 4),
            "page_grounding_rate": round(page_hits / answerable_total, 4),
            "answer_factuality_rate": round(factuality_hits / answerable_total, 4),
            "inline_citation_rate": round(inline_citation_hits / answerable_total, 4),
            "ood_rejection_rate": round(ood_rejections / ood_total, 4) if ood_total else 1.0,
            "total_tokens_used": total_tokens_used,
            "records": records,
        }
    finally:
        vector_store.close()


def test_multidoc_corpus_retrieval_and_citation_isolation(tmp_path: Path):
    """Offline multi-format evaluation: PDF + MD + DOCX + TXT retrieval & OOD gating."""
    metrics = run_multidoc_evaluation(work_dir=tmp_path / "offline_multidoc", llm_client=MockLLMClient())

    assert all(count > 0 for count in metrics["ingestion_counts"].values())
    assert metrics["top1_source_rate"] == 1.0, f"Top-1 source drift: {metrics['records']}"
    assert metrics["page_grounding_rate"] == 1.0, f"Page citation drift: {metrics['records']}"
    assert metrics["ood_rejection_rate"] == 1.0, f"OOD gate leak: {metrics['records']}"


@pytest.mark.skipif(
    not (settings.GEMINI_API_KEY.strip() and os.getenv("RUN_LIVE_LLM_EVAL") == "1"),
    reason="Live Gemini eval requires GEMINI_API_KEY and RUN_LIVE_LLM_EVAL=1",
)
def test_live_gemini_multidoc_answer_quality_and_citations(tmp_path: Path):
    """Live Gemini evaluation measuring end-to-end grounded answer factuality and inline citations."""
    gemini = get_llm_client(provider="gemini")
    metrics = run_multidoc_evaluation(work_dir=tmp_path / "live_gemini_multidoc", llm_client=gemini)

    print("\n" + "=" * 78)
    print(f"LIVE GEMINI MULTI-DOC EVALUATION ({settings.LLM_MODEL_NAME})")
    print(f"Ingested corpus chunks: {metrics['ingestion_counts']}")
    print(f"Top-1 Source Precision  : {metrics['top1_source_rate'] * 100:.1f}%")
    print(f"Retrieval Page Grounding: {metrics['page_grounding_rate'] * 100:.1f}%")
    print(f"LLM Answer Factuality   : {metrics['answer_factuality_rate'] * 100:.1f}%")
    print(f"LLM Inline Citation Acc : {metrics['inline_citation_rate'] * 100:.1f}%")
    print(f"OOD Rejection (0 tokens): {metrics['ood_rejection_rate'] * 100:.1f}%")
    print(f"Total Gemini Tokens     : {metrics['total_tokens_used']}")
    print("-" * 78)
    for rec in metrics["records"]:
        if rec["format"] == "OOD":
            print(
                f"[{rec['id']} | OOD] rejected={rec['rejected_cleanly']} | "
                f"tokens={rec['tokens']} | {rec['latency_ms']}ms"
            )
        else:
            print(
                f"[{rec['id']} | {rec['format']:8}] top1={rec['top1_file']} | "
                f"facts={rec['facts_ok']} | cite={rec['inline_cite_ok']} | "
                f"logit={rec['top_logit']} | tokens={rec['tokens']} | {rec['e2e_ms']}ms"
            )
            print(f"  Answer: {rec['answer'].strip()}")
    print("=" * 78)

    assert metrics["top1_source_rate"] == 1.0
    assert metrics["page_grounding_rate"] == 1.0
    assert metrics["answer_factuality_rate"] == 1.0
    assert metrics["inline_citation_rate"] == 1.0
    assert metrics["ood_rejection_rate"] == 1.0


@pytest.mark.skipif(
    not (settings.GEMINI_API_KEY.strip() and os.getenv("RUN_LIVE_LLM_EVAL") == "1"),
    reason="Live Gemini eval requires GEMINI_API_KEY and RUN_LIVE_LLM_EVAL=1",
)
def test_live_gemini_overview_and_cross_lingual_followup(tmp_path: Path):
    """Live Phase A API eval: multi-doc overview, doc_ids scoping, and cross-lingual follow-up."""
    from fastapi.testclient import TestClient

    from ragflow.api import create_app
    from ragflow.config import Settings

    corpus_dir = tmp_path / "corpus"
    docs = _build_multidoc_corpus(corpus_dir)

    cfg = Settings(
        QDRANT_STORAGE_PATH=str(tmp_path / "qdrant"),
        BM25_STORAGE_PATH=str(tmp_path / "bm25"),
        UPLOAD_STORAGE_PATH=str(tmp_path / "uploads"),
        APP_DB_PATH=str(tmp_path / "app.db"),
        AUTH_SECRET_KEY="live-eval-secret-key-phase-a",
        RATE_LIMIT_REQUESTS_PER_MINUTE=0,
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY=settings.GEMINI_API_KEY,
        ENABLE_QUERY_REWRITING=True,
        RERANKER_WARMUP_ON_STARTUP=True,
        ALLOWED_EXTENSIONS=".pdf,.md,.docx,.txt",
    )

    app = create_app(app_settings=cfg)
    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "live_eval@example.com", "password": "StrongPass123!"},
        )
        assert reg.status_code == 201, reg.text
        hdrs = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        uploaded_ids: Dict[str, str] = {}
        for doc_path in docs:
            up = client.post(
                "/api/ingest",
                headers=hdrs,
                data={"visibility": "shared"},
                files={"file": (doc_path.name, doc_path.read_bytes(), "application/octet-stream")},
            )
            assert up.status_code == 200, up.text
            uploaded_ids[doc_path.name] = up.json()["doc_id"]

        # 1. Multi-doc overview should surface coverage across all ingested formats
        ov = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "Summarize all uploaded documents", "scope": "all"},
        )
        assert ov.status_code == 200, ov.text
        ov_body = ov.json()
        assert ov_body["evidence_found"] is True
        cited_files = {c["file_name"] for c in ov_body["citations"]}
        assert len(cited_files) >= 3, f"Expected broad multi-doc overview citations, got {cited_files}"

        # 2. doc_ids scoping isolates target document and blocks mismatched document
        scoped_wrong = client.post(
            "/api/query",
            headers=hdrs,
            json={
                "question": "Quel format de fichier d'image est utilisé en imagerie médicale pour les IRM ?",
                "doc_ids": [uploaded_ids["sample_knowledge_doc.md"]],
            },
        )
        assert scoped_wrong.status_code == 200
        assert scoped_wrong.json()["evidence_found"] is False

        scoped_right = client.post(
            "/api/query",
            headers=hdrs,
            json={
                "question": "Quel format de fichier d'image est utilisé en imagerie médicale pour les IRM ?",
                "doc_ids": [uploaded_ids["TAI_Chap1_Pt2.pdf"]],
            },
        )
        assert scoped_right.status_code == 200
        assert scoped_right.json()["evidence_found"] is True
        assert "dicom" in scoped_right.json()["answer"].lower()

        # 3. Cross-lingual conversation + elliptical follow-up:
        #    French Turn 1 -> English Turn 2 -> English elliptical Turn 3 stays English
        t1 = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "Quel format de fichier d'image est utilisé en imagerie médicale pour les IRM ?"},
        )
        assert t1.status_code == 200
        t1_body = t1.json()
        assert t1_body["evidence_found"] is True
        assert "dicom" in t1_body["answer"].lower()
        conv_id = t1_body["conversation_id"]

        t2 = client.post(
            "/api/query",
            headers=hdrs,
            json={
                "conversation_id": conv_id,
                "question": "What is the monthly cost of the Enterprise pricing tier?",
            },
        )
        assert t2.status_code == 200
        t2_body = t2.json()
        assert t2_body["evidence_found"] is True
        assert "499" in t2_body["answer"]

        t3 = client.post(
            "/api/query",
            headers=hdrs,
            json={
                "conversation_id": conv_id,
                "question": "And how much storage is included in that tier?",
            },
        )
        assert t3.status_code == 200
        t3_body = t3.json()
        assert t3_body["evidence_found"] is True
        ans_lower = t3_body["answer"].lower()
        assert "1 tb" in ans_lower or "1tb" in ans_lower, f"Expected 1 TB in answer: {t3_body['answer']}"

        conv = client.get(f"/api/conversations/{conv_id}", headers=hdrs).json()
        assistant_msgs = [m for m in conv["messages"] if m["role"] == "assistant"]
        assert len(assistant_msgs) == 3
        if assistant_msgs[2].get("rewritten_query"):
            rw = assistant_msgs[2]["rewritten_query"].lower()
            assert "storage" in rw or "enterprise" in rw, f"Expected English rewritten query, got {rw}"

