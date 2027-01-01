"""Unit tests for SQLiteFTS5Retriever, legacy JSON migration, and lazy sibling lookup."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from ragflow.core.models import ChunkMetadata, DocumentChunk, RetrievalResult
from ragflow.interfaces.contracts import VectorStore
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.rerankers.cross_encoder_reranker import CrossEncoderReranker
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.retrieval.context_expander import SiblingWindowContextExpander
from ragflow.services.retrieval.hybrid_engine import HybridRetrievalEngine
from ragflow.services.retrieval.sqlite_fts5_retriever import SQLiteFTS5Retriever
from ragflow.services.security.scope import AccessScope


def _make_chunk(
    cid: str,
    doc_id: str,
    idx: int,
    content: str,
    *,
    owner_id: str = "alice",
    visibility: str = "shared",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        content=content,
        embedding=[1.0, 0.0, 0.0, 0.0],
        metadata=ChunkMetadata(
            doc_id=doc_id,
            source=f"{doc_id}.txt",
            file_name=f"{doc_id}.txt",
            page_number=idx + 1,
            chunk_index=idx,
            token_count=len(content.split()),
            checksum=f"chk_{doc_id}",
            embedding_model="test-model",
            tenant_id=owner_id,
            extra={"visibility": visibility},
        ),
    )


def test_sqlite_fts5_index_search_scope_purge_and_reopen(tmp_path: Path):
    storage_dir = tmp_path / "fts_store"
    chunks = [
        _make_chunk("c1", "doc_shared", 0, "SEV-1 incident requires SHA-256 verification and Core Platform SRE."),
        _make_chunk("c2", "doc_shared", 1, "Secondary routine monitoring checklist."),
        _make_chunk("c3", "doc_alice", 0, "Alice private imagerie médicale DICOM configuration.", owner_id="alice", visibility="private"),
        _make_chunk("c4", "doc_bob", 0, "Bob private SEV-1 secret vault procedure.", owner_id="bob", visibility="private"),
    ]

    retriever = SQLiteFTS5Retriever(storage_path=storage_dir)
    assert retriever.index_chunks(chunks) == 4
    retriever.save()

    # Accents, hyphens, and punctuation queries work without FTS5 syntax failures
    r_hyphen = retriever.search("What SLA applies for SEV-1 with SHA-256?", top_k=5, access_scope=AccessScope("alice", "all"))
    assert [r.chunk.chunk_id for r in r_hyphen] == ["c1"]
    assert 0.0 < r_hyphen[0].similarity_score <= 1.0

    r_french = retriever.search("imagerie médicale DICOM", top_k=5, access_scope=AccessScope("alice", "all"))
    assert [r.chunk.chunk_id for r in r_french] == ["c3"]

    # Bob's private chunk is excluded for Alice even when query matches Bob's text
    r_secret = retriever.search("SEV-1 secret vault", top_k=5, access_scope=AccessScope("alice", "all"))
    assert all(r.chunk.metadata.owner_id != "bob" if r.chunk.metadata.extra.get("visibility") == "private" else True for r in r_secret)
    assert "c4" not in [r.chunk.chunk_id for r in r_secret]

    # doc_ids scoping & empty short-circuit
    r_doc_only = retriever.search("SEV-1", top_k=5, access_scope=AccessScope("alice", "all", doc_ids=("doc_bob",)))
    assert r_doc_only == []
    assert retriever.search("SEV-1", top_k=5, access_scope=AccessScope("alice", "all", doc_ids=())) == []

    # Targeted doc stats & chunk lookup
    assert retriever.get_doc_chunk_counts() == {"doc_alice": 1, "doc_bob": 1, "doc_shared": 2}
    fetched = retriever.get_chunks_for_docs(["doc_shared"])
    assert set(fetched.keys()) == {"c1", "c2"}

    # Purge stale chunk c2 while keeping c1
    assert retriever.purge_document_chunks("doc_shared", keep_chunk_ids=["c1"]) == 1
    assert retriever.get_doc_chunk_counts()["doc_shared"] == 1
    retriever.close()

    # Reopen from disk cleanly with zero JSON index file present
    assert not (storage_dir / "bm25_index.json").exists()
    reopened = SQLiteFTS5Retriever(storage_path=storage_dir)
    assert reopened.get_doc_chunk_counts()["doc_shared"] == 1
    assert [r.chunk.chunk_id for r in reopened.search("SHA-256", top_k=5)] == ["c1"]
    reopened.close()


def test_sqlite_fts5_migrates_legacy_bm25_json(tmp_path: Path):
    storage_dir = tmp_path / "legacy_migrate"
    legacy = BM25Retriever(storage_path=storage_dir)
    legacy.index_chunks([
        _make_chunk("leg1", "doc_leg", 0, "Legacy persisted JSON knowledge chunk.")
    ])
    legacy.save()
    assert (storage_dir / "bm25_index.json").exists()

    fts = SQLiteFTS5Retriever(storage_path=storage_dir)
    try:
        hits = fts.search("legacy persisted knowledge", top_k=5)
        assert [h.chunk.chunk_id for h in hits] == ["leg1"]
    finally:
        fts.close()


def test_hybrid_engine_uses_lazy_get_chunks_for_docs_without_full_registry(tmp_path: Path):
    fts = SQLiteFTS5Retriever(storage_path=tmp_path / "lazy_fts")
    chunks = [
        _make_chunk("a0", "doc_a", 0, "Anchor slide zero."),
        _make_chunk("a1", "doc_a", 1, "Anchor slide one with convolution mirror padding."),
        _make_chunk("a2", "doc_a", 2, "Anchor slide two."),
        _make_chunk("b0", "doc_b", 0, "Unrelated huge document chunk that should not be fetched."),
    ]
    fts.index_chunks(chunks)

    full_registry_calls = 0
    orig_get_reg = fts.get_chunk_registry

    def spy_full_registry() -> Dict[str, DocumentChunk]:
        nonlocal full_registry_calls
        full_registry_calls += 1
        return orig_get_reg()

    fts.get_chunk_registry = spy_full_registry  # type: ignore[method-assign]

    class StubVectorStore(VectorStore):
        def upsert_chunks(self, _c):
            return 0

        def purge_document_chunks(self, _d, _k):
            return 0

        def search(self, query_vector, top_k=5, score_threshold=0.0, access_scope=None):
            return [RetrievalResult(chunk=chunks[1], similarity_score=0.95)]

    class StubEmbedder(FastEmbedService):
        def __init__(self) -> None:
            pass

        def embed_query(self, query: str):
            return [1.0, 0.0, 0.0, 0.0]

        def embed_batch(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    class StubReranker(CrossEncoderReranker):
        def __init__(self) -> None:
            self.threshold = -4.0

        def rerank(self, query, results, top_k=5):
            return results[:top_k]

    engine = HybridRetrievalEngine(
        embedder=StubEmbedder(),
        vector_store=StubVectorStore(),
        sparse_retriever=fts,
        reranker=StubReranker(),
        context_expander=SiblingWindowContextExpander(window_size=1, enabled=True),
        enable_reranking=False,
    )
    try:
        out = engine.retrieve("convolution mirror padding")
        assert out.evidence_found is True
        assert full_registry_calls == 0
        assert set(out.results[0].sibling_chunk_ids) == {"a0", "a1", "a2"}
    finally:
        fts.close()
