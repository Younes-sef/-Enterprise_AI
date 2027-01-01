import pytest
from ragflow.core.models import ChunkMetadata, DocumentChunk
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


def test_qdrant_local_store_upsert_search_and_purge(tmp_path):
    qdrant_dir = tmp_path / "qdrant_test_storage"
    with QdrantLocalStore(
        storage_path=qdrant_dir,
        collection_name="test_collection",
        vector_size=4,
    ) as store:
        meta1 = ChunkMetadata(
            doc_id="doc_alpha",
            source="test.txt",
            file_name="test.txt",
            chunk_index=0,
            token_count=10,
            checksum="doc_alpha",
            embedding_model="test-embedder",
        )
        chunk1 = DocumentChunk(
            chunk_id="00000000-0000-0000-0000-000000000001",
            content="Alpha chunk content",
            metadata=meta1,
            embedding=[0.1, 0.2, 0.3, 0.4],
        )

        meta2 = ChunkMetadata(
            doc_id="doc_alpha",
            source="test.txt",
            file_name="test.txt",
            chunk_index=1,
            token_count=10,
            checksum="doc_alpha",
            embedding_model="test-embedder",
        )
        chunk2 = DocumentChunk(
            chunk_id="00000000-0000-0000-0000-000000000002",
            content="Second alpha chunk",
            metadata=meta2,
            embedding=[0.4, 0.3, 0.2, 0.1],
        )

        # 1. Upsert chunks
        upserted = store.upsert_chunks([chunk1, chunk2])
        assert upserted == 2

        # 2. Similarity search
        results = store.search(query_vector=[0.1, 0.2, 0.3, 0.4], top_k=2)
        assert len(results) == 2
        assert results[0].chunk.chunk_id == "00000000-0000-0000-0000-000000000001"
        assert results[0].similarity_score > 0.8

        # 3. Purge outdated chunks: Keep only chunk1, chunk2 should be purged
        purged = store.purge_document_chunks(
            doc_id="doc_alpha", keep_chunk_ids=["00000000-0000-0000-0000-000000000001"]
        )
        assert purged == 1

        # Verify chunk2 is removed
        remaining = store.search(query_vector=[0.1, 0.2, 0.3, 0.4], top_k=5)
        assert len(remaining) == 1
        assert remaining[0].chunk.chunk_id == "00000000-0000-0000-0000-000000000001"


def test_qdrant_purge_over_1000_chunks_and_document_isolation(tmp_path):
    """Purging >1,000 chunks must paginate across all scroll pages without touching other docs."""
    import uuid

    store = QdrantLocalStore(
        storage_path=tmp_path / "qdrant_large_purge",
        collection_name="test_large_purge",
        vector_size=4,
    )

    large_chunks = []
    for i in range(1250):
        cid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"doc_large:{i}"))
        large_chunks.append(
            DocumentChunk(
                chunk_id=cid,
                content=f"Large doc chunk {i}",
                metadata=ChunkMetadata(
                    doc_id="doc_large",
                    source="large.txt",
                    file_name="large.txt",
                    chunk_index=i,
                    token_count=4,
                    checksum="chk_large",
                    embedding_model="test-embedder",
                ),
                embedding=[0.1, 0.2, 0.3, 0.4],
            )
        )

    other_chunks = []
    for i in range(10):
        cid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"doc_other:{i}"))
        other_chunks.append(
            DocumentChunk(
                chunk_id=cid,
                content=f"Other doc chunk {i}",
                metadata=ChunkMetadata(
                    doc_id="doc_other",
                    source="other.txt",
                    file_name="other.txt",
                    chunk_index=i,
                    token_count=4,
                    checksum="chk_other",
                    embedding_model="test-embedder",
                ),
                embedding=[0.4, 0.3, 0.2, 0.1],
            )
        )

    store.upsert_chunks(large_chunks + other_chunks)

    # Keep only the first 50 chunks of doc_large; purge the remaining 1,200 across multiple scroll pages
    keep_ids = [c.chunk_id for c in large_chunks[:50]]
    purged_count = store.purge_document_chunks(
        doc_id="doc_large",
        keep_chunk_ids=keep_ids,
        scroll_batch_size=300,
    )
    assert purged_count == 1200

    # Verify exact counts remaining per document
    all_remaining = store.search(query_vector=[0.1, 0.2, 0.3, 0.4], top_k=2000)
    remaining_large = [r.chunk.chunk_id for r in all_remaining if r.chunk.metadata.doc_id == "doc_large"]
    remaining_other = [r.chunk.chunk_id for r in all_remaining if r.chunk.metadata.doc_id == "doc_other"]

    assert set(remaining_large) == set(keep_ids)
    assert len(remaining_other) == 10
    store.close()


def test_qdrant_lifecycle_close_idempotency_shared_ownership_and_reopen(tmp_path):
    """Verify explicit close, context manager, refcounted shared clients, and reopen."""
    import uuid

    qdir = tmp_path / "qdrant_lifecycle"

    # 1. Context manager and idempotent repeated close
    with QdrantLocalStore(storage_path=qdir, collection_name="life_coll", vector_size=4) as store_cm:
        canonical_key = store_cm.storage_path
        assert canonical_key in QdrantLocalStore._instances
        assert QdrantLocalStore._refcounts[canonical_key] == 1
        chunk = DocumentChunk(
            chunk_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, "life_0")),
            content="Persisted lifecycle chunk",
            metadata=ChunkMetadata(
                doc_id="doc_life",
                source="life.txt",
                file_name="life.txt",
                chunk_index=0,
                token_count=3,
                checksum="chk_life",
                embedding_model="test-embedder",
            ),
            embedding=[1.0, 0.0, 0.0, 0.0],
        )
        store_cm.upsert_chunks([chunk])

    # Exiting context manager closed sole owner; repeated close() must be a no-op
    assert canonical_key not in QdrantLocalStore._instances
    store_cm.close()
    store_cm.close()
    with pytest.raises(RuntimeError, match="closed"):
        store_cm.search([1.0, 0.0, 0.0, 0.0], top_k=1)

    # 2. Reopen after cleanup preserves persisted data & test shared ownership
    store_a = QdrantLocalStore(storage_path=qdir, collection_name="life_coll", vector_size=4)
    # Different non-canonical path string resolving to the same directory shares the client
    store_b = QdrantLocalStore(storage_path=qdir / "." / "", collection_name="life_coll", vector_size=4)
    assert store_a.client is store_b.client
    assert QdrantLocalStore._refcounts[canonical_key] == 2

    # Closing store_a must NOT close the shared client while store_b is active
    store_a.close()
    store_a.close()  # Repeated close on store_a must not decrement refcount twice
    assert QdrantLocalStore._refcounts[canonical_key] == 1
    assert canonical_key in QdrantLocalStore._instances

    hits = store_b.search([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.content == "Persisted lifecycle chunk"

    # Closing the last active owner closes and removes the shared client
    store_b.close()
    assert canonical_key not in QdrantLocalStore._instances
    assert canonical_key not in QdrantLocalStore._refcounts

    # 3. Recreating a store after full cleanup reopens cleanly with intact data
    with QdrantLocalStore(storage_path=qdir, collection_name="life_coll", vector_size=4) as store_reopened:
        reopened_hits = store_reopened.search([1.0, 0.0, 0.0, 0.0], top_k=1)
        assert len(reopened_hits) == 1
        assert reopened_hits[0].chunk.content == "Persisted lifecycle chunk"


def test_qdrant_remote_store_ops_indexes_and_ping():
    from qdrant_client import QdrantClient
    from ragflow.services.security.scope import AccessScope
    from ragflow.services.vector_stores.qdrant_store import QdrantRemoteStore

    mem_client = QdrantClient(":memory:")
    indexed_fields = []
    orig_create_idx = mem_client.create_payload_index

    def spy_create_idx(collection_name, field_name, field_schema=None, **kwargs):
        indexed_fields.append((collection_name, field_name))
        return orig_create_idx(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema,
            **kwargs,
        )

    mem_client.create_payload_index = spy_create_idx  # type: ignore[method-assign]

    remote = QdrantRemoteStore(
        url="http://remote-qdrant.local:6333",
        collection_name="remote_test",
        vector_size=4,
        client=mem_client,
    )
    assert set(f for _, f in indexed_fields) == {
        "metadata.doc_id",
        "metadata.tenant_id",
        "metadata.extra.visibility",
    }
    assert remote.ping() is True

    chunks = [
        DocumentChunk(
            chunk_id="00000000-0000-0000-0000-000000000101",
            content="Remote shared telemetry",
            metadata=ChunkMetadata(
                doc_id="doc_remote_shared",
                source="shared.txt",
                file_name="shared.txt",
                chunk_index=0,
                token_count=3,
                checksum="chk1",
                embedding_model="test-embedder",
                tenant_id="alice",
                extra={"visibility": "shared"},
            ),
            embedding=[1.0, 0.0, 0.0, 0.0],
        ),
        DocumentChunk(
            chunk_id="00000000-0000-0000-0000-000000000102",
            content="Remote bob private secret",
            metadata=ChunkMetadata(
                doc_id="doc_remote_bob",
                source="bob.txt",
                file_name="bob.txt",
                chunk_index=0,
                token_count=4,
                checksum="chk2",
                embedding_model="test-embedder",
                tenant_id="bob",
                extra={"visibility": "private"},
            ),
            embedding=[1.0, 0.0, 0.0, 0.0],
        ),
    ]
    assert remote.upsert_chunks(chunks) == 2
    assert remote.count_document_chunks("doc_remote_shared") == 1

    hits = remote.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=5,
        access_scope=AccessScope("alice", "all"),
    )
    assert [h.chunk.metadata.doc_id for h in hits] == ["doc_remote_shared"]
    assert remote.purge_document_chunks("doc_remote_shared", keep_chunk_ids=[]) == 1
    assert remote.count_document_chunks("doc_remote_shared") == 0

    remote.close()
    remote.close()
    assert remote.ping() is False
    mem_client.close()

