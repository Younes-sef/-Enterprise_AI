import pytest
from ragflow.core.models import DocumentChunk, ChunkMetadata
from ragflow.pipelines.ingestion import IngestionPipeline
from ragflow.pipelines.rag import RAGQueryPipeline
from ragflow.services.loaders.document_loader import UnifiedDocumentLoader
from ragflow.services.llms.mock_llm import MockLLMClient
from ragflow.services.splitters.token_splitter import RecursiveTokenSplitter


class DummyEmbeddingService:
    def embed_batch(self, texts):
        # Deterministic 4-dim mock vector for fast unit testing
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, query):
        return [0.1, 0.2, 0.3, 0.4]


class InMemoryVectorStore:
    def __init__(self):
        self.storage = {}

    def upsert_chunks(self, chunks):
        for c in chunks:
            self.storage[c.chunk_id] = c
        return len(chunks)

    def purge_document_chunks(self, doc_id, keep_chunk_ids):
        keep_set = set(keep_chunk_ids)
        to_delete = [
            cid for cid, chunk in self.storage.items()
            if chunk.metadata.doc_id == doc_id and cid not in keep_set
        ]
        for cid in to_delete:
            del self.storage[cid]
        return len(to_delete)

    def search(self, query_vector, top_k=5, score_threshold=0.0):
        results = []
        for chunk in self.storage.values():
            # Return fixed score for testing
            from ragflow.core.models import RetrievalResult
            results.append(RetrievalResult(chunk=chunk, similarity_score=0.90))
        return results[:top_k]


def test_end_to_end_pipeline_flow(tmp_path):
    # 1. Create sample test doc
    doc_path = tmp_path / "test_doc.md"
    doc_path.write_text("# RAG Architecture\n\nRAG combines retrieval with LLM generation.")

    # Configure validator to trust tmp_path for isolated testing
    from ragflow.services.security.validator import PathValidator
    validator = PathValidator(allowed_base_dir=tmp_path)
    loader = UnifiedDocumentLoader(validator=validator)
    splitter = RecursiveTokenSplitter(chunk_size_tokens=50, chunk_overlap_tokens=10)
    embedder = DummyEmbeddingService()
    vector_store = InMemoryVectorStore()

    # 2. Ingestion
    ingestion = IngestionPipeline(
        loader=loader,
        splitter=splitter,
        embedder=embedder,
        vector_store=vector_store,
        batch_size=2,
    )
    indexed_count = ingestion.ingest_file(doc_path)
    assert indexed_count >= 1
    assert len(vector_store.storage) == indexed_count

    # 3. Query with Evidence Found — use MockLLMClient to avoid network
    rag_pipeline = RAGQueryPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=MockLLMClient(),
        score_threshold=0.65,
    )
    response = rag_pipeline.query("What is RAG?")
    assert response.evidence_found is True
    assert len(response.citations) >= 1
    assert len(response.context_used) >= 1
    assert response.telemetry.total_tokens > 0


def test_evidence_gate_rejection(tmp_path):
    class LowScoreVectorStore(InMemoryVectorStore):
        def search(self, query_vector, top_k=5, score_threshold=0.0):
            from ragflow.core.models import RetrievalResult, ChunkMetadata, DocumentChunk
            chunk = DocumentChunk(
                chunk_id="low_chunk",
                content="unrelated topic",
                metadata=ChunkMetadata(
                    doc_id="d1", source="s", file_name="f", chunk_index=0,
                    token_count=10, checksum="c", embedding_model="m"
                )
            )
            return [RetrievalResult(chunk=chunk, similarity_score=0.40)]

    embedder = DummyEmbeddingService()
    vector_store = LowScoreVectorStore()

    rag_pipeline = RAGQueryPipeline(
        embedder=embedder,
        vector_store=vector_store,
        score_threshold=0.65,
    )
    response = rag_pipeline.query("Explain quantum mechanics?")
    
    # Evidence gate triggers: LLM is skipped, refusal returned
    assert response.evidence_found is False
    assert "No relevant reference documents were found" in response.answer
    assert len(response.citations) == 0


def test_ingestion_reingest_modified_file_purges_old_chunks_and_isolates_others(tmp_path):
    from ragflow.services.security.validator import PathValidator

    doc_a = tmp_path / "alpha.md"
    doc_b = tmp_path / "beta.md"
    doc_a.write_text("# Alpha v1\n\nLegacy obsolete token ZEBRA_V1.")
    doc_b.write_text("# Beta\n\nUnchanged independent document.")

    validator = PathValidator(allowed_base_dir=tmp_path)
    loader = UnifiedDocumentLoader(validator=validator)
    splitter = RecursiveTokenSplitter(chunk_size_tokens=50, chunk_overlap_tokens=10)
    vector_store = InMemoryVectorStore()
    ingestion = IngestionPipeline(
        loader=loader,
        splitter=splitter,
        embedder=DummyEmbeddingService(),
        vector_store=vector_store,
    )

    # Initial ingestion of both files
    ingestion.ingest_file(doc_a)
    ingestion.ingest_file(doc_b)
    beta_ids_before = {
        cid for cid, c in vector_store.storage.items() if c.metadata.file_name == "beta.md"
    }
    alpha_v1_chunks = [c for c in vector_store.storage.values() if c.metadata.file_name == "alpha.md"]
    assert len(alpha_v1_chunks) == 1
    alpha_doc_id = alpha_v1_chunks[0].metadata.doc_id
    alpha_v1_checksum = alpha_v1_chunks[0].metadata.checksum
    alpha_v1_cid = alpha_v1_chunks[0].chunk_id

    # Re-ingest unchanged doc_a: everything remains identical
    ingestion.ingest_file(doc_a)
    alpha_same_chunks = [c for c in vector_store.storage.values() if c.metadata.file_name == "alpha.md"]
    assert len(alpha_same_chunks) == 1
    assert alpha_same_chunks[0].chunk_id == alpha_v1_cid

    # Modify doc_a and re-ingest: old chunk purged, doc_id preserved, checksum/chunk_id updated
    doc_a.write_text("# Alpha v2\n\nUpdated replacement token ORION_V2.")
    ingestion.ingest_file(doc_a)

    alpha_v2_chunks = [c for c in vector_store.storage.values() if c.metadata.file_name == "alpha.md"]
    assert len(alpha_v2_chunks) == 1
    assert alpha_v2_chunks[0].metadata.doc_id == alpha_doc_id
    assert alpha_v2_chunks[0].metadata.checksum != alpha_v1_checksum
    assert alpha_v2_chunks[0].chunk_id != alpha_v1_cid
    assert "ZEBRA_V1" not in alpha_v2_chunks[0].content
    assert "ORION_V2" in alpha_v2_chunks[0].content

    # Doc B must remain completely untouched
    beta_ids_after = {
        cid for cid, c in vector_store.storage.items() if c.metadata.file_name == "beta.md"
    }
    assert beta_ids_after == beta_ids_before


def test_shared_build_grounded_context_single_and_multipage_citations():
    from ragflow.core.models import RetrievalResult
    from ragflow.pipelines.rag import build_grounded_context

    c_single = DocumentChunk(
        chunk_id="c1",
        content="Single page fact.",
        metadata=ChunkMetadata(
            doc_id="d1", source="s1", file_name="doc.pdf", page_number=4,
            chunk_index=0, token_count=3, checksum="chk1", embedding_model="m"
        ),
    )
    c_multi = DocumentChunk(
        chunk_id="c2",
        content="Stitched slides fact.",
        metadata=ChunkMetadata(
            doc_id="d2", source="s2", file_name="slides.pdf", page_number=24,
            chunk_index=1, token_count=3, checksum="chk2", embedding_model="m",
            extra={"all_page_numbers": [23, 24, 25]},
        ),
    )
    c_nopage = DocumentChunk(
        chunk_id="c3",
        content="Markdown note.",
        metadata=ChunkMetadata(
            doc_id="d3", source="s3", file_name="notes.md", page_number=None,
            chunk_index=0, token_count=2, checksum="chk3", embedding_model="m"
        ),
    )

    formatted, citations, context_used = build_grounded_context([
        RetrievalResult(chunk=c_single, similarity_score=0.9),
        RetrievalResult(chunk=c_multi, similarity_score=0.85),
        RetrievalResult(chunk=c_nopage, similarity_score=0.8),
    ])

    assert "[Source: doc.pdf, Page: 4]\nSingle page fact." in formatted
    assert "[Source: slides.pdf, Pages: 23, 24, 25]\nStitched slides fact." in formatted
    assert "[Source: notes.md]\nMarkdown note." in formatted
    assert len(citations) == 3
    assert context_used == ["Single page fact.", "Stitched slides fact.", "Markdown note."]


def test_prepare_and_index_vectors_preserves_custom_max_file_size(tmp_path):
    from ragflow.pipelines._shared import prepare_and_index_vectors
    from ragflow.services.security.validator import PathValidator, SecurityError
    from ragflow.services.splitters.structure_splitter import StructureAwareSplitter

    sample_file = tmp_path / "oversized.txt"
    sample_file.write_text("x" * 200, encoding="utf-8")

    tiny_validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".txt"})
    tiny_validator.max_file_size_bytes = 50  # stricter than default settings

    with pytest.raises(SecurityError, match="exceeds limit"):
        prepare_and_index_vectors(
            file_path=sample_file,
            base_validator=tiny_validator,
            splitter=StructureAwareSplitter(),
            embedder=DummyEmbeddingService(),
            batch_size=8,
            vector_store=InMemoryVectorStore(),
        )
