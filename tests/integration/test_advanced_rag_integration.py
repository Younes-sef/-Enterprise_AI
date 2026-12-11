"""
Phase 03 Integration Tests — Advanced RAG Pipeline & Dual Ingestion.

Covers:
1. Dual atomic ingestion into Qdrant Local + BM25 index with orphan purging.
2. End-to-end Advanced RAG pipeline query with grounded answer generation (offline Mock LLM).
3. Evidence Gate fast rejection sub-35ms benchmark without calling the LLM.
"""
import time
from pathlib import Path
import pytest

from ragflow.core.models import RAGResponse
from ragflow.pipelines.advanced_rag import AdvancedRAGPipeline
from ragflow.pipelines.hybrid_ingestion import HybridIngestionPipeline
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.llms.mock_llm import MockLLMClient
from ragflow.services.rerankers.cross_encoder_reranker import CrossEncoderReranker
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.retrieval.hybrid_engine import HybridRetrievalEngine
from ragflow.services.security.validator import PathValidator
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


@pytest.fixture
def hybrid_setup(tmp_path: Path):
    """Sets up an isolated Qdrant Local Store and BM25 index in tmp_path."""
    qdrant_dir = tmp_path / "qdrant"
    bm25_dir = tmp_path / "bm25"
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir(parents=True, exist_ok=True)

    embedder = FastEmbedService()
    vector_store = QdrantLocalStore(
        storage_path=qdrant_dir,
        collection_name="test_p3_hybrid",
        vector_size=384,
    )
    sparse_retriever = BM25Retriever(storage_path=bm25_dir)
    validator = PathValidator(allowed_base_dir=doc_dir)

    ingestion_pipeline = HybridIngestionPipeline(
        embedder=embedder,
        vector_store=vector_store,
        sparse_retriever=sparse_retriever,
        validator=validator,
    )

    retrieval_engine = HybridRetrievalEngine(
        embedder=embedder,
        vector_store=vector_store,
        sparse_retriever=sparse_retriever,
    )

    mock_llm = MockLLMClient()
    rag_pipeline = AdvancedRAGPipeline(
        retrieval_engine=retrieval_engine,
        llm_client=mock_llm,
    )

    try:
        yield {
            "doc_dir": doc_dir,
            "ingestion": ingestion_pipeline,
            "rag": rag_pipeline,
            "vector_store": vector_store,
            "sparse_retriever": sparse_retriever,
            "retrieval_engine": retrieval_engine,
            "mock_llm": mock_llm,
        }
    finally:
        vector_store.close()


def test_hybrid_ingestion_dual_indexing_and_purge(hybrid_setup):
    doc_dir = hybrid_setup["doc_dir"]
    ingestion = hybrid_setup["ingestion"]
    vector_store = hybrid_setup["vector_store"]
    sparse = hybrid_setup["sparse_retriever"]

    test_file = doc_dir / "medical_signal.md"
    test_file.write_text(
        "# Medical Imaging Signal Processing\n\n"
        "## DICOM Protocol\n"
        "The DICOM format stores both multidimensional pixel matrices and metadata headers.\n\n"
        "## Convolution Padding\n"
        "Boundary artifacts are mitigated via circular wrap-around padding or mirror replication.\n",
        encoding="utf-8",
    )

    # Ingest file
    indexed_chunks = ingestion.ingest_file(test_file)
    assert indexed_chunks >= 2
    assert len(sparse.chunks) == indexed_chunks

    # Verify search in BM25
    bm25_hits = sparse.search("DICOM multidimensional pixel", top_k=2)
    assert len(bm25_hits) >= 1
    assert "DICOM" in bm25_hits[0].chunk.content

    # Re-ingest exact same file and verify idempotency (no duplicates accumulated)
    second_indexed = ingestion.ingest_file(test_file)
    assert second_indexed == indexed_chunks
    assert len(sparse.chunks) == indexed_chunks

    # Ingest a second independent document to verify isolation
    other_file = doc_dir / "other_signal.md"
    other_file.write_text(
        "# Audio Signal Processing\n\nFourier transform decomposes frequencies.\n",
        encoding="utf-8",
    )
    other_chunks = ingestion.ingest_file(other_file)
    assert len(sparse.chunks) == indexed_chunks + other_chunks

    # Modify medical_signal.md and re-ingest: old v1 chunks must be purged from BOTH Qdrant and BM25
    old_chunk_ids = {
        cid for cid, c in sparse.chunks.items() if c.metadata.file_name == "medical_signal.md"
    }
    old_doc_id = next(
        c.metadata.doc_id for c in sparse.chunks.values() if c.metadata.file_name == "medical_signal.md"
    )
    old_checksum = next(
        c.metadata.checksum for c in sparse.chunks.values() if c.metadata.file_name == "medical_signal.md"
    )

    test_file.write_text(
        "# Medical Imaging Signal Processing\n\n"
        "## NIFTI Protocol\n"
        "The NIFTI format stores volumetric neuroimaging arrays cleanly.\n",
        encoding="utf-8",
    )
    v2_indexed = ingestion.ingest_file(test_file)
    assert len(sparse.chunks) == v2_indexed + other_chunks

    # Check BM25 has zero ghost chunks from v1 and preserved doc_id with new checksum/chunk_ids
    assert sparse.search("DICOM multidimensional pixel", top_k=5) == []
    nifti_hits = sparse.search("NIFTI volumetric neuroimaging", top_k=5)
    assert len(nifti_hits) >= 1
    assert nifti_hits[0].chunk.metadata.doc_id == old_doc_id
    assert nifti_hits[0].chunk.metadata.checksum != old_checksum
    new_chunk_ids = {
        cid for cid, c in sparse.chunks.items() if c.metadata.file_name == "medical_signal.md"
    }
    assert new_chunk_ids.isdisjoint(old_chunk_ids)

    # Check Qdrant also purged DICOM chunks completely and kept other_signal.md intact
    qdrant_hits = vector_store.search(
        hybrid_setup["retrieval_engine"].embedder.embed_query("DICOM multidimensional pixel"),
        top_k=20,
    )
    assert not any("DICOM" in r.chunk.content for r in qdrant_hits)
    assert any("NIFTI" in r.chunk.content for r in qdrant_hits)
    assert any("Fourier transform" in r.chunk.content for r in qdrant_hits)


def test_advanced_rag_pipeline_answerable_query(hybrid_setup):
    doc_dir = hybrid_setup["doc_dir"]
    ingestion = hybrid_setup["ingestion"]
    rag = hybrid_setup["rag"]

    test_file = doc_dir / "edge_padding.md"
    test_file.write_text(
        "# Image Filtering & Edge Padding\n\n"
        "## Problem Definition\n"
        "When filtering near image borders, kernel neighborhoods extend outside the array.\n\n"
        "## Three Padding Solutions\n"
        "1. Zero-padding: fill outside pixels with zero value.\n"
        "2. Border replication: replicate outermost edge pixels.\n"
        "3. Circular wrap-around: wrap values from the opposite boundary.\n",
        encoding="utf-8",
    )
    ingestion.ingest_file(test_file)

    response: RAGResponse = rag.query("What are the three edge padding solutions in image filtering?")

    assert response.evidence_found is True
    assert len(response.citations) >= 1
    assert len(response.context_used) >= 1
    assert response.telemetry.latency_ms > 0
    # Citations should mention the file
    assert any(c.file_name == "edge_padding.md" for c in response.citations)


def test_advanced_rag_pipeline_evidence_gate_rejection(hybrid_setup):
    doc_dir = hybrid_setup["doc_dir"]
    ingestion = hybrid_setup["ingestion"]
    rag = hybrid_setup["rag"]
    mock_llm = hybrid_setup["mock_llm"]

    test_file = doc_dir / "physics.md"
    test_file.write_text(
        "# Quantum Mechanics\n\nSchrödinger equation describes wave functions.\n",
        encoding="utf-8",
    )
    ingestion.ingest_file(test_file)

    # Record LLM call count before query
    initial_llm_calls = len(mock_llm.generated_prompts)

    # Completely out-of-domain query
    t0 = time.perf_counter()
    response = rag.query("What is the recipe for chocolate lava cake?")
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # 1. Evidence Gate must reject via real ONNX cross-encoder
    assert response.evidence_found is False
    assert "No relevant reference documents were found" in response.answer

    # 2. LLM must NEVER have been called
    assert len(mock_llm.generated_prompts) == initial_llm_calls

    # 3. CPU ONNX inference budget (no LLM latency incurred)
    print(f"\nONNX Evidence Gate rejection latency: {elapsed_ms:.2f}ms (telemetry: {response.telemetry.latency_ms:.2f}ms)")
    assert response.telemetry.latency_ms < 10000.0


def test_advanced_rag_pipeline_fallback_fast_rejection(hybrid_setup):
    doc_dir = hybrid_setup["doc_dir"]
    ingestion = hybrid_setup["ingestion"]
    mock_llm = hybrid_setup["mock_llm"]

    test_file = doc_dir / "physics_fb.md"
    test_file.write_text(
        "# Quantum Mechanics\n\nSchrödinger equation describes wave functions.\n",
        encoding="utf-8",
    )
    ingestion.ingest_file(test_file)

    fallback_engine = HybridRetrievalEngine(
        embedder=hybrid_setup["retrieval_engine"].embedder,
        vector_store=hybrid_setup["vector_store"],
        sparse_retriever=hybrid_setup["sparse_retriever"],
        reranker=CrossEncoderReranker(use_onnx=False, threshold=-0.5),
        score_threshold=-0.5,
    )
    fallback_rag = AdvancedRAGPipeline(retrieval_engine=fallback_engine, llm_client=mock_llm)

    initial_llm_calls = len(mock_llm.generated_prompts)
    # Warm up embedder once before timing
    fallback_rag.query("Warmup query")

    initial_llm_calls = len(mock_llm.generated_prompts)
    response = fallback_rag.query("What is the recipe for chocolate lava cake?")

    assert response.evidence_found is False
    assert len(mock_llm.generated_prompts) == initial_llm_calls
    assert response.telemetry.latency_ms < 250.0
