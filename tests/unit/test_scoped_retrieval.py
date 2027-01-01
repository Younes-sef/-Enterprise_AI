"""Unit tests for O(1) pre-top_k access-scope filtering and sliding-window rate limiter."""
from __future__ import annotations

from pathlib import Path

from ragflow.core.models import ChunkMetadata, DocumentChunk
from ragflow.middleware import SlidingWindowRateLimiter
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.security.scope import AccessScope
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


def _chunk(
    cid: str,
    doc_id: str,
    content: str,
    *,
    owner_id: str = "default",
    visibility: str | None = "shared",
) -> DocumentChunk:
    extra = {"visibility": visibility} if visibility is not None else {}
    return DocumentChunk(
        chunk_id=cid,
        content=content,
        embedding=[1.0, 0.0, 0.0, 0.0],
        metadata=ChunkMetadata(
            doc_id=doc_id,
            source=f"{doc_id}.txt",
            file_name=f"{doc_id}.txt",
            chunk_index=0,
            token_count=len(content.split()),
            checksum="chk",
            embedding_model="test-model",
            tenant_id=owner_id,
            extra=extra,
        ),
    )


def test_qdrant_and_bm25_pre_top_k_scope_isolation(tmp_path: Path):
    store = QdrantLocalStore(storage_path=tmp_path / "qdrant", collection_name="scope_test", vector_size=4)
    bm25 = BM25Retriever(storage_path=tmp_path / "bm25")
    try:
        chunks = [
            _chunk("00000000-0000-0000-0000-000000000001", "d_legacy", "alpha legacy guideline", visibility=None),
            _chunk("00000000-0000-0000-0000-000000000002", "d_shared", "alpha company guideline", owner_id="alice", visibility="shared"),
            _chunk("00000000-0000-0000-0000-000000000003", "d_alice", "alpha alice private secret", owner_id="alice", visibility="private"),
            _chunk("00000000-0000-0000-0000-000000000004", "d_bob", "alpha bob private secret", owner_id="bob", visibility="private"),
        ]
        store.upsert_chunks(chunks)
        bm25.index_chunks(chunks)

        # Even with top_k=1 when searching for Alice's secret, Bob's doc never leaks
        alice_all_q = store.search([1.0, 0.0, 0.0, 0.0], top_k=10, access_scope=AccessScope("alice", "all"))
        assert {r.chunk.metadata.doc_id for r in alice_all_q} == {"d_legacy", "d_shared", "d_alice"}

        bob_priv_q = store.search([1.0, 0.0, 0.0, 0.0], top_k=10, access_scope=AccessScope("bob", "private"))
        assert {r.chunk.metadata.doc_id for r in bob_priv_q} == {"d_bob"}

        shared_q = store.search([1.0, 0.0, 0.0, 0.0], top_k=10, access_scope=AccessScope("bob", "shared"))
        assert {r.chunk.metadata.doc_id for r in shared_q} == {"d_legacy", "d_shared"}

        alice_all_b = bm25.search("alpha", top_k=10, access_scope=AccessScope("alice", "all"))
        assert {r.chunk.metadata.doc_id for r in alice_all_b} == {"d_legacy", "d_shared", "d_alice"}

        alice_priv_b = bm25.search("alpha secret", top_k=1, access_scope=AccessScope("alice", "private"))
        assert [r.chunk.metadata.doc_id for r in alice_priv_b] == ["d_alice"]
    finally:
        store.close()


def test_sliding_window_rate_limiter():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    assert limiter.check("user:1")[0] is True
    assert limiter.check("user:1")[0] is True
    allowed, retry_after = limiter.check("user:1")
    assert allowed is False
    assert retry_after >= 1
    assert limiter.check("user:2")[0] is True


def test_doc_ids_filter_and_empty_shortcircuit(tmp_path: Path):
    from ragflow.services.security.scope import normalize_doc_ids as _norm_doc_ids

    assert _norm_doc_ids(None) is None
    assert _norm_doc_ids([]) == ()
    assert _norm_doc_ids([" d2 ", "d1", "d2", ""]) == ("d2", "d1")

    vec = [1.0, 0.0, 0.0, 0.0]
    chunks = [
        _chunk("00000000-0000-0000-0000-000000000001", "d_shared", "alpha shared telemetry beacon protocol", owner_id="alice", visibility="shared"),
        _chunk("00000000-0000-0000-0000-000000000002", "d_shared_other", "alpha shared secondary protocol", owner_id="alice", visibility="shared"),
        _chunk("00000000-0000-0000-0000-000000000003", "d_alice", "alpha alice private telemetry protocol", owner_id="alice", visibility="private"),
        _chunk("00000000-0000-0000-0000-000000000004", "d_bob", "alpha bob private secret vault", owner_id="bob", visibility="private"),
    ]

    store = QdrantLocalStore(
        storage_path=tmp_path / "qdrant_doc_ids",
        collection_name="test_doc_ids_col",
        vector_size=4,
    )
    bm25 = BM25Retriever(storage_path=tmp_path / "bm25_doc_ids")
    try:
        store.upsert_chunks(chunks)
        bm25.index_chunks(chunks)

        # Subset doc_ids works under BOTH scope="all" AND scope="shared"
        for scope_mode in ("all", "shared"):
            q_shared = store.search(vec, top_k=5, access_scope=AccessScope("alice", scope_mode, doc_ids=("d_shared",)))
            b_shared = bm25.search("alpha protocol", top_k=5, access_scope=AccessScope("alice", scope_mode, doc_ids=("d_shared",)))
            assert [r.chunk.metadata.doc_id for r in q_shared] == ["d_shared"]
            assert [r.chunk.metadata.doc_id for r in b_shared] == ["d_shared"]

        # Cross-user private doc_id is STILL blocked for Alice even when explicitly requested
        q_bob = store.search(vec, top_k=5, access_scope=AccessScope("alice", "all", doc_ids=("d_bob",)))
        b_bob = bm25.search("alpha bob secret", top_k=5, access_scope=AccessScope("alice", "all", doc_ids=("d_bob",)))
        assert q_bob == []
        assert b_bob == []

        # Mixed doc_ids returns only the subset owned/visible to Alice
        q_mix = store.search(vec, top_k=5, access_scope=AccessScope("alice", "all", doc_ids=("d_alice", "d_bob")))
        b_mix = bm25.search("alpha", top_k=5, access_scope=AccessScope("alice", "all", doc_ids=("d_alice", "d_bob")))
        assert [r.chunk.metadata.doc_id for r in q_mix] == ["d_alice"]
        assert [r.chunk.metadata.doc_id for r in b_mix] == ["d_alice"]

        # Empty doc_ids=() short-circuits to []
        assert store.search(vec, top_k=5, access_scope=AccessScope("alice", "all", doc_ids=())) == []
        assert bm25.search("alpha", top_k=5, access_scope=AccessScope("alice", "all", doc_ids=())) == []
    finally:
        store.close()

