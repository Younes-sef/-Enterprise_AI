"""
Phase 02 — Integration Tests for AdvancedIngestionPipeline.

Tests:
- Full end-to-end ingestion of a Markdown file (headings + body + table).
- Chunk type metadata persisted correctly in Qdrant payload.
- Idempotency: re-ingesting same file produces zero duplicates.
- Retrieval: table content is searchable post-ingestion.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ragflow.pipelines.advanced_ingestion import AdvancedIngestionPipeline
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.security.validator import PathValidator
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def embedder():
    return FastEmbedService()


@pytest.fixture()
def vector_store(tmp_path: Path):
    """Isolated Qdrant instance per test."""
    store = QdrantLocalStore(
        storage_path=tmp_path / "qdrant",
        collection_name="test_adv_ingestion",
        vector_size=384,
    )
    yield store
    store.close()


@pytest.fixture()
def pipeline(embedder, vector_store, tmp_path: Path):
    validator = PathValidator(allowed_base_dir=tmp_path)
    return AdvancedIngestionPipeline(
        embedder=embedder,
        vector_store=vector_store,
        validator=validator,
    )


@pytest.fixture()
def rich_md(tmp_path: Path) -> Path:
    """Markdown doc with headings, body text, and an inline table."""
    content = """\
# Service Overview

This platform provides enterprise-grade document processing.

## Pricing Plans

| Tier | Monthly Cost | Storage |
|------|-------------|---------|
| Starter | $29 | 10 GB |
| Pro | $99 | 100 GB |
| Enterprise | $499 | 1 TB |

## Technical Details

The system uses HNSW graph indexing with cosine similarity.
All documents undergo SHA-256 checksum verification before ingestion.
"""
    p = tmp_path / "rich_doc.md"
    p.write_text(content)
    return p


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAdvancedIngestionPipeline:
    def test_ingest_md_returns_positive_chunk_count(self, pipeline, rich_md):
        count = pipeline.ingest_file(rich_md)
        assert count >= 3, f"Expected ≥3 chunks, got {count}"

    def test_table_chunk_stored_with_correct_type(self, pipeline, vector_store, rich_md):
        pipeline.ingest_file(rich_md)
        # Search for table content
        embedder = FastEmbedService()
        query_vec = embedder.embed_query("monthly cost pro tier")
        results = vector_store.search(query_vec, top_k=10, score_threshold=0.0)

        payloads = [r.chunk.metadata.extra for r in results]
        chunk_types = [p.get("chunk_type") for p in payloads]
        assert "table" in chunk_types, f"No table chunk found. Types: {chunk_types}"

    def test_header_chunk_stored_with_correct_type(self, pipeline, vector_store, rich_md):
        pipeline.ingest_file(rich_md)
        embedder = FastEmbedService()
        query_vec = embedder.embed_query("service overview section heading")
        results = vector_store.search(query_vec, top_k=10, score_threshold=0.0)

        payloads = [r.chunk.metadata.extra for r in results]
        chunk_types = [p.get("chunk_type") for p in payloads]
        assert "header" in chunk_types, f"No header chunk found. Types: {chunk_types}"

    def test_idempotency_no_duplicates_on_reingest(self, pipeline, vector_store, rich_md):
        count_first  = pipeline.ingest_file(rich_md)
        count_second = pipeline.ingest_file(rich_md)
        # Both runs should return same chunk count — no duplicates accumulated
        assert count_first == count_second, (
            f"First ingest: {count_first}, second: {count_second} — duplicates created"
        )

    def test_unsupported_extension_raises_value_error(self, pipeline, tmp_path: Path):
        bad = tmp_path / "file.csv"
        bad.write_text("a,b,c")
        with pytest.raises(ValueError, match="Unsupported file extension"):
            pipeline.ingest_file(bad)

    def test_txt_file_ingested(self, pipeline, tmp_path: Path):
        txt = tmp_path / "simple.txt"
        txt.write_text("Plain text content for testing ingestion pipeline.")
        count = pipeline.ingest_file(txt)
        assert count >= 1

    def test_reingest_modified_file_purges_stale_chunks_and_preserves_other_docs(
        self, pipeline, vector_store, tmp_path: Path
    ):
        doc_a = tmp_path / "policy.md"
        doc_b = tmp_path / "handbook.md"
        doc_a.write_text("# Policy\n\nLegacy rule: OBSOLETE_CODE_991 applies.")
        doc_b.write_text("# Handbook\n\nPermanent reference: HANDBOOK_ANCHOR_77.")

        pipeline.ingest_file(doc_a)
        pipeline.ingest_file(doc_b)

        embedder = FastEmbedService()
        initial_results = vector_store.search(embedder.embed_query("OBSOLETE_CODE_991"), top_k=10)
        initial_a = [r.chunk for r in initial_results if r.chunk.metadata.file_name == "policy.md"]
        assert any("OBSOLETE_CODE_991" in c.content for c in initial_a)
        doc_a_id = initial_a[0].metadata.doc_id
        doc_a_v1_checksum = initial_a[0].metadata.checksum
        doc_a_v1_cids = {c.chunk_id for c in initial_a}

        # Modify policy.md in place and re-ingest
        doc_a.write_text("# Policy\n\nNew rule: CURRENT_CODE_202 applies.")
        pipeline.ingest_file(doc_a)

        after_results = vector_store.search(embedder.embed_query("policy code rule"), top_k=20)
        after_a = [r.chunk for r in after_results if r.chunk.metadata.file_name == "policy.md"]
        after_b = [r.chunk for r in after_results if r.chunk.metadata.file_name == "handbook.md"]

        # No stale content or old chunk IDs from v1 remain
        assert not any("OBSOLETE_CODE_991" in c.content for c in after_a)
        assert any("CURRENT_CODE_202" in c.content for c in after_a)
        assert {c.chunk_id for c in after_a}.isdisjoint(doc_a_v1_cids)
        assert all(c.metadata.doc_id == doc_a_id for c in after_a)
        assert all(c.metadata.checksum != doc_a_v1_checksum for c in after_a)

        # Unrelated document remains indexed
        assert any("HANDBOOK_ANCHOR_77" in c.content for c in after_b)
