"""
Phase 03 Unit Tests — Advanced Retrieval Engine.

Covers:
1. Okapi BM25 Sparse Retriever (tokenization, indexing, scoring, persistence, purge).
2. Reciprocal Rank Fusion (RRF k=60, rank-based merging, scale invariance).
3. Cross-Encoder Re-ranker (calibrated logits, positive vs negative scoring, thresholding).
4. Sliding Sibling Window Context Expander (contiguous stitching, chronological ordering, metadata).
5. Hybrid Retrieval Engine orchestration and Evidence Gate fast-rejection.
"""
from pathlib import Path

from ragflow.core.models import ChunkMetadata, DocumentChunk, RerankedResult, RetrievalResult
from ragflow.services.rerankers.cross_encoder_reranker import CrossEncoderReranker
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.retrieval.context_expander import SiblingWindowContextExpander
from ragflow.services.retrieval.hybrid_engine import HybridRetrievalEngine
from ragflow.services.retrieval.rrf_fusion import reciprocal_rank_fusion


def _make_chunk(
    doc_id: str,
    chunk_index: int,
    content: str,
    page_number: int = 1,
    file_name: str = "test_doc.md",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{doc_id}_chunk_{chunk_index}",
        content=content,
        metadata=ChunkMetadata(
            doc_id=doc_id,
            source=f"source/{file_name}",
            file_name=file_name,
            chunk_index=chunk_index,
            token_count=len(content.split()),
            checksum=f"chk_{doc_id}_{chunk_index}",
            embedding_model="test-embedder",
            page_number=page_number,
        ),
    )


# =============================================================================
# 1. Okapi BM25 Lexical Retriever Tests
# =============================================================================

def test_bm25_tokenization():
    text = "DICOM 3.0 standard uses HNSW-based vector indexing (alpha=0.75) verified. | --- |"
    tokens = BM25Retriever.tokenize(text)
    assert "dicom" in tokens
    assert "3.0" in tokens
    assert "hnsw-based" in tokens or "hnsw" in tokens
    assert "alpha" in tokens
    assert "0.75" in tokens
    assert "verified" in tokens
    assert "verified." not in tokens
    assert "---" not in tokens


def test_bm25_indexing_and_search(tmp_path: Path):
    retriever = BM25Retriever(storage_path=tmp_path / "bm25")

    c1 = _make_chunk("doc1", 0, "Convolutional neural networks apply kernel filters over images.")
    c2 = _make_chunk("doc1", 1, "DICOM medical image format encapsulates patient metadata and pixel data.")
    c3 = _make_chunk("doc2", 0, "HNSW hierarchical navigable small world graphs accelerate approximate nearest neighbor search.")

    indexed = retriever.index_chunks([c1, c2, c3])
    assert indexed == 3
    assert len(retriever.chunks) == 3

    # Exact keyword query
    results = retriever.search("DICOM patient metadata", top_k=2)
    assert len(results) >= 1
    assert results[0].chunk.chunk_id == c2.chunk_id
    assert results[0].similarity_score > 0.0

    # Technical acronym query
    results_hnsw = retriever.search("HNSW nearest neighbor", top_k=2)
    assert len(results_hnsw) >= 1
    assert results_hnsw[0].chunk.chunk_id == c3.chunk_id


def test_bm25_persistence_roundtrip(tmp_path: Path):
    storage = tmp_path / "bm25_store"
    retriever1 = BM25Retriever(storage_path=storage)

    c1 = _make_chunk("docA", 0, "First slide discussing edge padding and boundary artifacts.")
    c2 = _make_chunk("docA", 1, "Second slide detailing circular wrap-around padding.")
    retriever1.index_chunks([c1, c2])
    retriever1.save()

    # Load into fresh retriever instance
    retriever2 = BM25Retriever(storage_path=storage)
    assert len(retriever2.chunks) == 2
    assert "edge" in retriever2.term_postings
    assert "circular" in retriever2.term_postings

    search_res = retriever2.search("wrap-around padding", top_k=1)
    assert len(search_res) == 1
    assert search_res[0].chunk.chunk_id == c2.chunk_id


def test_bm25_persistence_excludes_dense_embeddings_and_loads_legacy_format(tmp_path: Path):
    import json

    storage = tmp_path / "bm25_compact"
    retriever = BM25Retriever(storage_path=storage)

    c1 = _make_chunk("docE", 0, "Edge padding zero fill matrix.")
    c1.embedding = [0.25] * 384
    retriever.index_chunks([c1])
    retriever.save()

    # Saved JSON must exclude dead embedding arrays without mutating caller chunk
    assert c1.embedding is not None and len(c1.embedding) == 384
    raw_saved = json.loads((storage / "bm25_index.json").read_text(encoding="utf-8"))
    assert "embedding" not in raw_saved["chunks"][c1.chunk_id]

    reloaded = BM25Retriever(storage_path=storage)
    hits = reloaded.search("edge padding", top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.content == c1.content

    # Legacy index compatibility: file containing serialized 'embedding' must still load cleanly
    legacy_dir = tmp_path / "bm25_legacy"
    legacy_dir.mkdir()
    raw_saved["chunks"][c1.chunk_id]["embedding"] = [0.5] * 384
    (legacy_dir / "bm25_index.json").write_text(json.dumps(raw_saved), encoding="utf-8")

    legacy_loaded = BM25Retriever(storage_path=legacy_dir)
    legacy_hits = legacy_loaded.search("edge padding", top_k=1)
    assert len(legacy_hits) == 1
    assert legacy_hits[0].chunk.chunk_id == c1.chunk_id
    assert legacy_hits[0].chunk.content == c1.content


def test_bm25_idempotent_purge(tmp_path: Path):
    retriever = BM25Retriever(storage_path=tmp_path / "bm25_purge")
    c0 = _make_chunk("docX", 0, "Original chunk zero")
    c1 = _make_chunk("docX", 1, "Original chunk one to be deleted")
    retriever.index_chunks([c0, c1])
    assert len(retriever.chunks) == 2

    # Purge chunk one, keeping only chunk zero
    purged = retriever.purge_document_chunks(doc_id="docX", keep_chunk_ids=[c0.chunk_id])
    assert purged == 1
    assert c1.chunk_id not in retriever.chunks
    assert c0.chunk_id in retriever.chunks


# =============================================================================
# 2. Reciprocal Rank Fusion (RRF) Tests
# =============================================================================

def test_rrf_fusion_merges_and_ranks():
    c_a = _make_chunk("doc1", 0, "Chunk A")
    c_b = _make_chunk("doc1", 1, "Chunk B")
    c_c = _make_chunk("doc1", 2, "Chunk C")

    # Dense ranked: [A (rank 1), B (rank 2)]
    dense = [
        RetrievalResult(chunk=c_a, similarity_score=0.88),
        RetrievalResult(chunk=c_b, similarity_score=0.75),
    ]

    # Sparse ranked: [B (rank 1), C (rank 2)]
    sparse = [
        RetrievalResult(chunk=c_b, similarity_score=0.92),
        RetrievalResult(chunk=c_c, similarity_score=0.81),
    ]

    # B appears in both lists: 1/(60+2) + 1/(60+1) = 0.0161 + 0.0164 = 0.0325
    # A appears only in dense: 1/(60+1) = 0.0164
    # C appears only in sparse: 1/(60+2) = 0.0161
    fused = reciprocal_rank_fusion(dense, sparse, k=60, top_k=3)

    assert len(fused) == 3
    # B must be #1 because it was retrieved by both dense and sparse
    assert fused[0].chunk.chunk_id == c_b.chunk_id
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    assert fused[0].rrf_score is not None

    # A must be #2
    assert fused[1].chunk.chunk_id == c_a.chunk_id
    assert fused[1].dense_rank == 1
    assert fused[1].sparse_rank is None

    # C must be #3
    assert fused[2].chunk.chunk_id == c_c.chunk_id
    assert fused[2].dense_rank is None
    assert fused[2].sparse_rank == 2


def test_rrf_empty_inputs():
    res = reciprocal_rank_fusion([], [])
    assert res == []


# =============================================================================
# 3. Cross-Encoder Re-ranker & Calibration Tests
# =============================================================================

def test_cross_encoder_calibrated_scoring():
    reranker = CrossEncoderReranker(threshold=-0.5)

    q = "What is DICOM standard in medical imaging?"
    relevant_doc = "DICOM (Digital Imaging and Communications in Medicine) standard defines formats for medical image exchange."
    irrelevant_doc = "To make a classic chocolate soufflé, preheat the oven to 190 degrees Celsius and whisk egg whites."

    score_rel = reranker.score_pair(q, relevant_doc)
    score_irrel = reranker.score_pair(q, irrelevant_doc)

    assert score_rel > 1.0, f"Expected positive high logit, got {score_rel}"
    assert score_irrel < -0.5, f"Expected negative OOD logit, got {score_irrel}"


def test_cross_encoder_rerank_order():
    reranker = CrossEncoderReranker(threshold=-0.5)
    q = "convolution edge padding techniques"

    c_best = _make_chunk("doc1", 0, "Edge padding techniques in convolution include zero padding, replication, and circular boundary extension.")
    c_mid = _make_chunk("doc1", 1, "Image filtering applies convolution operations across the 2D pixel spatial grid.")
    c_bad = _make_chunk("doc1", 2, "Recipe for preparing Italian pasta with olive oil and fresh garlic cloves.")

    candidates = [
        RetrievalResult(chunk=c_bad, similarity_score=0.9),
        RetrievalResult(chunk=c_mid, similarity_score=0.8),
        RetrievalResult(chunk=c_best, similarity_score=0.7),
    ]

    reranked = reranker.rerank(q, candidates, top_k=3)
    assert len(reranked) == 3
    # c_best must be ranked first despite lowest initial similarity_score
    assert reranked[0].chunk.chunk_id == c_best.chunk_id
    assert reranked[0].rerank_score > reranked[1].rerank_score
    assert reranked[-1].chunk.chunk_id == c_bad.chunk_id


# =============================================================================
# 4. Sibling Window Context Expander Tests
# =============================================================================

def test_sibling_window_expansion_stitches_neighbors():
    expander = SiblingWindowContextExpander(window_size=1)

    c0 = _make_chunk("docSlide", 0, "Slide 23: Edge padding problem introduction.", page_number=23)
    c1 = _make_chunk("docSlide", 1, "Slide 24: Zero padding and replication solutions.", page_number=24)
    c2 = _make_chunk("docSlide", 2, "Slide 25: Circular wrap-around reflection padding.", page_number=25)

    registry = {
        c0.chunk_id: c0,
        c1.chunk_id: c1,
        c2.chunk_id: c2,
    }

    # Query matched chunk 1 (Slide 24)
    input_results = [
        RerankedResult(chunk=c1, similarity_score=0.92, rerank_score=2.5)
    ]

    expanded = expander.expand(input_results, chunk_registry=registry)
    assert len(expanded) == 1

    expanded_chunk = expanded[0].chunk
    assert expanded[0].is_expanded is True
    assert len(expanded[0].sibling_chunk_ids) == 3
    assert expanded[0].sibling_chunk_ids == [c0.chunk_id, c1.chunk_id, c2.chunk_id]

    # Verify chronological ordering in stitched content
    assert "Slide 23" in expanded_chunk.content
    assert "Slide 24" in expanded_chunk.content
    assert "Slide 25" in expanded_chunk.content
    idx_23 = expanded_chunk.content.find("Slide 23")
    idx_24 = expanded_chunk.content.find("Slide 24")
    idx_25 = expanded_chunk.content.find("Slide 25")
    assert idx_23 < idx_24 < idx_25

    # Verify metadata preserves original matched page_number and records expanded pages
    assert expanded_chunk.metadata.page_number == 24
    # Multi-page window tags each chunk segment with [Page N]
    assert "[Page 23]" in expanded_chunk.content
    assert "[Page 24]" in expanded_chunk.content
    assert "[Page 25]" in expanded_chunk.content
    assert expanded_chunk.metadata.extra.get("all_page_numbers") == [23, 24, 25]


def test_sibling_window_expansion_boundary_chunks():
    expander = SiblingWindowContextExpander(window_size=1)

    c0 = _make_chunk("docB", 0, "Only chunk at beginning.", page_number=1)
    c1 = _make_chunk("docB", 1, "Second chunk.", page_number=2)
    registry = {c0.chunk_id: c0, c1.chunk_id: c1}

    # Expand c0 (has no preceding sibling c-1)
    expanded = expander.expand([RerankedResult(chunk=c0, similarity_score=1.0)], chunk_registry=registry)
    assert len(expanded) == 1
    assert expanded[0].sibling_chunk_ids == [c0.chunk_id, c1.chunk_id]


def test_sibling_window_deduplicates_overlapping_windows_and_preserves_provenance():
    expander = SiblingWindowContextExpander(window_size=2)

    # 8 sequential chunks on pages 1..8
    chunks = [
        _make_chunk("docOverlap", i, f"Chunk {i} content", page_number=i + 1)
        for i in range(8)
    ]
    registry = {c.chunk_id: c for c in chunks}

    # Matched seeds at index 2 (Rank 1, page 3) and index 5 (Rank 2, page 6).
    # Window(2) = [0,1,2,3,4], Window(5) = [3,4,5,6,7] -> indices 3 and 4 overlap!
    r1 = RerankedResult(chunk=chunks[2], similarity_score=0.95, rerank_score=3.2, dense_score=0.88)
    r2 = RerankedResult(chunk=chunks[5], similarity_score=0.85, rerank_score=1.4, dense_score=0.79)

    expanded = expander.expand([r1, r2], chunk_registry=registry)
    assert len(expanded) == 2

    # Rank order and scores preserved
    assert expanded[0].chunk.chunk_id == chunks[2].chunk_id
    assert expanded[0].rerank_score == 3.2
    assert expanded[0].dense_score == 0.88
    assert expanded[1].chunk.chunk_id == chunks[5].chunk_id
    assert expanded[1].rerank_score == 1.4
    assert expanded[1].dense_score == 0.79

    # Original matched chunk page_number and raw_content preserved
    assert expanded[0].chunk.metadata.page_number == 3
    assert expanded[0].raw_content == chunks[2].content
    assert expanded[0].chunk.metadata.extra["all_page_numbers"] == [1, 2, 3, 4, 5]

    assert expanded[1].chunk.metadata.page_number == 6
    assert expanded[1].raw_content == chunks[5].content
    # Only non-overlapping chunks [5, 6, 7] emitted for second window
    assert expanded[1].chunk.metadata.extra["all_page_numbers"] == [6, 7, 8]

    # Zero duplicate chunk IDs across all expanded windows
    all_emitted_ids = expanded[0].sibling_chunk_ids + expanded[1].sibling_chunk_ids
    assert len(all_emitted_ids) == len(set(all_emitted_ids)) == 8
    assert expanded[0].sibling_chunk_ids == [chunks[i].chunk_id for i in [0, 1, 2, 3, 4]]
    assert expanded[1].sibling_chunk_ids == [chunks[i].chunk_id for i in [5, 6, 7]]


def test_sibling_window_disabled_at_instance_level(monkeypatch):
    monkeypatch.setattr("ragflow.config.settings.ENABLE_CONTEXT_EXPANSION", True)
    expander = SiblingWindowContextExpander(window_size=2, enabled=False)

    c0 = _make_chunk("docDis", 0, "Zero", page_number=1)
    c1 = _make_chunk("docDis", 1, "One", page_number=2)
    c2 = _make_chunk("docDis", 2, "Two", page_number=3)
    registry = {c0.chunk_id: c0, c1.chunk_id: c1, c2.chunk_id: c2}

    res = expander.expand([RerankedResult(chunk=c1, similarity_score=0.9, rerank_score=2.0)], chunk_registry=registry)
    assert len(res) == 1
    assert res[0].is_expanded is False
    assert res[0].chunk.content == "One"
    assert res[0].chunk.metadata.page_number == 2


def test_sibling_window_reuses_lookup_cache_until_registry_mutates():
    expander = SiblingWindowContextExpander(window_size=1)
    c0 = _make_chunk("docCache", 0, "Chunk 0", page_number=1)
    c1 = _make_chunk("docCache", 1, "Chunk 1", page_number=2)
    registry = {c0.chunk_id: c0, c1.chunk_id: c1}

    expander.expand([RerankedResult(chunk=c0, similarity_score=0.9)], chunk_registry=registry)
    first_map = expander._cached_doc_index_map
    assert first_map is not None

    # Second query with unchanged registry must reuse exact same lookup object
    expander.expand([RerankedResult(chunk=c1, similarity_score=0.9)], chunk_registry=registry)
    assert expander._cached_doc_index_map is first_map

    # Mutating registry in place safely invalidates and rebuilds lookup map
    c2 = _make_chunk("docCache", 2, "Chunk 2", page_number=3)
    registry[c2.chunk_id] = c2
    out = expander.expand([RerankedResult(chunk=c1, similarity_score=0.9)], chunk_registry=registry)
    assert expander._cached_doc_index_map is not first_map
    assert out[0].sibling_chunk_ids == [c0.chunk_id, c1.chunk_id, c2.chunk_id]


def test_hybrid_engine_works_with_custom_sparse_retriever():
    """HybridRetrievalEngine resolves sibling registry without concrete BM25Retriever coupling."""
    c0 = _make_chunk("docCustom", 0, "Slide 1: Introduction to boundary padding.", page_number=1)
    c1 = _make_chunk("docCustom", 1, "Slide 2: Mirror padding replicates edge pixels.", page_number=2)
    c2 = _make_chunk("docCustom", 2, "Slide 3: Zero padding sets borders to zero.", page_number=3)

    class CustomSparseRetriever:
        def __init__(self, stored_chunks):
            self._stored = {c.chunk_id: c for c in stored_chunks}

        def index_chunks(self, chunks):
            return len(chunks)

        def purge_document_chunks(self, doc_id, keep_chunk_ids):
            return 0

        def search(self, query, top_k=25):
            return [RetrievalResult(chunk=c1, similarity_score=0.95)]

        def save(self, storage_path=None):
            pass

        def load(self, storage_path=None):
            pass

        def get_chunk_registry(self):
            return self._stored

    engine = HybridRetrievalEngine(
        embedder=MockEmbedder(),  # type: ignore[arg-type]
        vector_store=MockVectorStore([c1]),  # type: ignore[arg-type]
        sparse_retriever=CustomSparseRetriever([c0, c1, c2]),
        reranker=CrossEncoderReranker(use_onnx=False, threshold=-0.5),
        context_expander=SiblingWindowContextExpander(window_size=1),
        score_threshold=-0.5,
    )

    output = engine.retrieve("mirror padding edge pixels")
    assert output.evidence_found is True
    assert len(output.results) == 1
    assert output.results[0].is_expanded is True
    assert output.results[0].sibling_chunk_ids == [c0.chunk_id, c1.chunk_id, c2.chunk_id]
    assert output.results[0].chunk.metadata.page_number == 2
    assert output.results[0].chunk.metadata.extra["all_page_numbers"] == [1, 2, 3]


# =============================================================================
# 5. Hybrid Retrieval Engine Orchestration & Evidence Gate Tests
# =============================================================================

class MockVectorStore:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query_vector, top_k=5, score_threshold=0.0):
        return [RetrievalResult(chunk=c, similarity_score=0.85) for c in self.chunks[:top_k]]


class MockEmbedder:
    def embed_query(self, query: str):
        return [0.1] * 384


def test_hybrid_engine_evidence_gate_rejection(tmp_path: Path):
    c1 = _make_chunk("doc1", 0, "Medical imaging radiometry and pixel intensity histograms.")
    embedder = MockEmbedder()
    vstore = MockVectorStore([c1])
    sparse = BM25Retriever(storage_path=tmp_path / "bm25")
    sparse.index_chunks([c1])
    reranker = CrossEncoderReranker(threshold=-0.5)

    engine = HybridRetrievalEngine(
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=vstore,  # type: ignore[arg-type]
        sparse_retriever=sparse,
        reranker=reranker,
        score_threshold=-0.5,
    )

    # Completely out-of-domain query
    output = engine.retrieve("How do I bake french sourdough bread?")
    assert output.evidence_found is False
    assert output.top_score < -0.5
    assert output.latency_ms >= 0.0


def test_hybrid_engine_evidence_gate_acceptance(tmp_path: Path):
    c1 = _make_chunk("doc1", 0, "Medical imaging radiometry and pixel intensity histograms.")
    embedder = MockEmbedder()
    vstore = MockVectorStore([c1])
    sparse = BM25Retriever(storage_path=tmp_path / "bm25")
    sparse.index_chunks([c1])
    reranker = CrossEncoderReranker(threshold=-0.5)

    engine = HybridRetrievalEngine(
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=vstore,  # type: ignore[arg-type]
        sparse_retriever=sparse,
        reranker=reranker,
        score_threshold=-0.5,
    )

    # Relevant query matching indexed technical content
    output = engine.retrieve("medical imaging pixel intensity")
    assert output.evidence_found is True
    assert output.top_score > -0.5
    assert len(output.results) >= 1
    assert output.latency_ms >= 0.0
    assert output.rerank_latency_ms >= 0.0
    assert output.rrf_latency_ms >= 0.0
    assert output.expand_latency_ms >= 0.0


def test_cross_encoder_uses_real_onnx_and_no_domain_stopwords():
    from ragflow.services.rerankers.cross_encoder_reranker import (
        FRENCH_ENGLISH_STOPWORDS,
        _sigmoid,
    )

    # Regression: domain terms must not be hard-coded into generic stopwords
    for term in ("image", "images", "cours", "chapitre", "document"):
        assert term not in FRENCH_ENGLISH_STOPWORDS

    # Regression: safe sigmoid handles extreme logits without OverflowError
    assert _sigmoid(-100.0) == 0.0
    assert _sigmoid(100.0) == 1.0

    # Cross-lingual paraphrase without shared stems:
    # Real multilingual ONNX cross-encoder understands French<->English convolution concepts
    # whereas lexical fallback scores -2.5 (zero stem overlap).
    reranker = CrossEncoderReranker()
    q = "What happens to the output when using a larger step in filtering?"
    c_rel = _make_chunk(
        "doc1",
        0,
        "Convolution : Stride ou pas : par défaut = 1. Un stride plus grand produira une carte de caractéristique plus petite.",
    )
    c_bad = _make_chunk(
        "doc1",
        1,
        "Walk up steep stairs daily for stronger cardio endurance.",
    )
    ranked = reranker.rerank(
        q,
        [RetrievalResult(chunk=c_bad, similarity_score=0.8), RetrievalResult(chunk=c_rel, similarity_score=0.7)],
        top_k=2,
    )
    assert reranker._encoder is not None
    assert ranked[0].chunk.chunk_id == c_rel.chunk_id
    assert ranked[0].rerank_score > ranked[1].rerank_score


def test_cross_encoder_explicit_fallback_mode():
    reranker = CrossEncoderReranker(use_onnx=False, threshold=-0.5)
    assert reranker._get_encoder() is None
    rel = reranker.score_pair(
        "DICOM medical image format",
        "The DICOM format is standard in medical image storage.",
    )
    irrel = reranker.score_pair(
        "DICOM medical image format",
        "Chocolate cake baking temperature and sugar.",
    )
    assert rel > 1.0
    assert irrel < -0.5


def test_cross_encoder_uses_unpadded_batch_size_on_cpu(monkeypatch):
    reranker = CrossEncoderReranker()
    reranker.warmup()
    if reranker.execution_provider != "CPUExecutionProvider":
        return

    observed_batch_sizes = []
    encoder = reranker._get_encoder()
    orig_rerank = encoder.rerank

    def spy_rerank(query, documents, batch_size=64, **kwargs):
        observed_batch_sizes.append(batch_size)
        return orig_rerank(query, documents, batch_size=batch_size, **kwargs)

    monkeypatch.setattr(encoder, "rerank", spy_rerank)

    c1 = _make_chunk("docBS", 0, "DICOM medical image format.")
    c2 = _make_chunk("docBS", 1, "Unrelated cooking instructions " * 30)
    ranked = reranker.rerank(
        "medical imaging DICOM",
        [RetrievalResult(chunk=c2, similarity_score=0.9), RetrievalResult(chunk=c1, similarity_score=0.7)],
        top_k=2,
    )
    assert observed_batch_sizes == [1]
    assert ranked[0].chunk.chunk_id == c1.chunk_id


def test_hybrid_engine_reranking_toggle_bypass(tmp_path: Path):
    c1 = _make_chunk("docToggle", 0, "DICOM medical image format stores pixel data.")
    sparse = BM25Retriever(storage_path=tmp_path / "bm25_toggle")
    sparse.index_chunks([c1])

    class FailIfCalledReranker:
        def rerank(self, query, results, top_k=5):
            raise AssertionError("Reranker must not be called when enable_reranking=False")

    class ScoredVectorStore:
        def __init__(self, score: float):
            self.score = score

        def search(self, query_vector, top_k=5, score_threshold=0.0):
            return [RetrievalResult(chunk=c1, similarity_score=self.score)]

    # High cosine score passes fallback threshold without invoking reranker
    engine_pass = HybridRetrievalEngine(
        embedder=MockEmbedder(),  # type: ignore[arg-type]
        vector_store=ScoredVectorStore(0.82),  # type: ignore[arg-type]
        sparse_retriever=sparse,
        reranker=FailIfCalledReranker(),  # type: ignore[arg-type]
        enable_reranking=False,
    )
    out_pass = engine_pass.retrieve("DICOM medical image")
    assert out_pass.evidence_found is True
    assert out_pass.rerank_latency_ms == 0.0
    assert len(out_pass.results) == 1
    assert out_pass.results[0].chunk.chunk_id == c1.chunk_id

    # Low cosine score gets blocked by fallback Evidence Gate
    engine_fail = HybridRetrievalEngine(
        embedder=MockEmbedder(),  # type: ignore[arg-type]
        vector_store=ScoredVectorStore(0.25),  # type: ignore[arg-type]
        sparse_retriever=sparse,
        reranker=FailIfCalledReranker(),  # type: ignore[arg-type]
        enable_reranking=False,
    )
    out_fail = engine_fail.retrieve("unrelated topic")
    assert out_fail.evidence_found is False
    assert out_fail.rerank_latency_ms == 0.0


def test_sibling_window_concurrent_cache_rebuild_is_thread_safe():
    from concurrent.futures import ThreadPoolExecutor

    expander = SiblingWindowContextExpander(window_size=1)
    chunks = [_make_chunk("docRace", i, f"Slide {i} text", page_number=i + 1) for i in range(6)]
    registry = {c.chunk_id: c for c in chunks}

    def worker(idx: int):
        target = chunks[idx % len(chunks)]
        return expander.expand([RerankedResult(chunk=target, similarity_score=0.9)], chunk_registry=registry)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(24)))

    assert len(results) == 24
    assert all(len(res) == 1 and res[0].is_expanded for res in results)


def test_advanced_rag_pipeline_retrieval_output_is_thread_local():
    import threading
    from ragflow.pipelines.advanced_rag import AdvancedRAGPipeline
    from ragflow.services.llms.mock_llm import MockLLMClient
    from ragflow.services.retrieval.hybrid_engine import HybridRetrievalOutput

    c1 = _make_chunk("docTL", 0, "Medical DICOM imaging data.")

    class StubEngine:
        def retrieve(self, query: str):
            score = 5.0 if "accept" in query else -8.0
            res = [RerankedResult(chunk=c1, similarity_score=0.9, rerank_score=score)] if score > 0 else []
            return HybridRetrievalOutput(
                results=res,
                evidence_found=score > 0,
                top_score=score,
            )

    pipeline = AdvancedRAGPipeline(retrieval_engine=StubEngine(), llm_client=MockLLMClient())  # type: ignore[arg-type]
    barrier = threading.Barrier(2)
    observed = {}

    def run_accept():
        resp, out = pipeline.query_with_details("accept query")
        barrier.wait(timeout=5)
        observed["accept"] = (
            resp.evidence_found,
            out.top_score,
            pipeline.last_retrieval_output.top_score if pipeline.last_retrieval_output else None,
        )

    def run_reject():
        resp, out = pipeline.query_with_details("reject query")
        barrier.wait(timeout=5)
        observed["reject"] = (
            resp.evidence_found,
            out.top_score,
            pipeline.last_retrieval_output.top_score if pipeline.last_retrieval_output else None,
        )

    t1 = threading.Thread(target=run_accept)
    t2 = threading.Thread(target=run_reject)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert observed["accept"] == (True, 5.0, 5.0)
    assert observed["reject"] == (False, -8.0, -8.0)


def test_sibling_window_respects_section_boundaries_and_token_cap():
    c0 = _make_chunk("docSec", 0, "Section A detail", page_number=1)
    c0.metadata.extra["section_title"] = "Section A"
    c0.metadata.token_count = 300

    c1 = _make_chunk("docSec", 1, "Section B matched", page_number=2)
    c1.metadata.extra["section_title"] = "Section B"
    c1.metadata.token_count = 400

    c2 = _make_chunk("docSec", 2, "Section B continuation", page_number=2)
    c2.metadata.extra["section_title"] = "Section B"
    c2.metadata.token_count = 400

    c3 = _make_chunk("docSec", 3, "Section B overflow", page_number=3)
    c3.metadata.extra["section_title"] = "Section B"
    c3.metadata.token_count = 600

    registry = {c.chunk_id: c for c in [c0, c1, c2, c3]}
    expander = SiblingWindowContextExpander(window_size=2, max_expanded_tokens=900)
    out = expander.expand([RerankedResult(chunk=c1, similarity_score=0.9)], chunk_registry=registry)

    assert len(out) == 1
    # c0 skipped (different section), c3 skipped (400 + 400 + 600 > 900 budget)
    assert out[0].sibling_chunk_ids == [c1.chunk_id, c2.chunk_id]
    assert out[0].chunk.content == "Section B matched\n\n---\n\nSection B continuation"
