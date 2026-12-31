"""
Phase 03 — Hybrid Ingestion Pipeline.

Ensures dual atomic indexing of all documents into both:
1. Qdrant Local (Dense vector embeddings for semantic matching)
2. BM25 Inverted Index (Sparse lexical tokens for exact matching)
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from loguru import logger

from ragflow.config import settings
from ragflow.core.models import DocumentChunk
from ragflow.interfaces.contracts import (
    EmbeddingService,
    SparseRetriever,
    StructuralSplitter,
    VectorStore,
)
from ragflow.pipelines._shared import PARSER_MAP, prepare_chunks_for_file
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.security.validator import PathValidator
from ragflow.services.splitters.structure_splitter import StructureAwareSplitter
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


class HybridIngestionPipeline:
    """
    Phase 03 dual-index ingestion pipeline.
    """

    def __init__(
        self,
        embedder: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
        sparse_retriever: Optional[SparseRetriever] = None,
        splitter: Optional[StructuralSplitter] = None,
        validator: Optional[PathValidator] = None,
        batch_size: Optional[int] = None,
    ):
        self.embedder = embedder or FastEmbedService()
        self.vector_store = vector_store or QdrantLocalStore()
        self.sparse_retriever = sparse_retriever or BM25Retriever()
        self.splitter = splitter or StructureAwareSplitter()
        self.batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE

        self._base_validator = validator or PathValidator(
            allowed_extensions=set(PARSER_MAP.keys())
        )

    def prepare_chunks(
        self,
        file_path: str | Path,
        *,
        tenant_id: Optional[str] = None,
        visibility: Optional[str] = None,
    ) -> List[DocumentChunk]:
        """Parse, split, and embed a document without mutating vector or sparse stores."""
        return prepare_chunks_for_file(
            file_path=file_path,
            base_validator=self._base_validator,
            splitter=self.splitter,
            embedder=self.embedder,
            batch_size=self.batch_size,
            tenant_id=tenant_id,
            visibility=visibility,
        )

    def commit_chunks(
        self,
        all_chunks: List[DocumentChunk],
        source_name: Optional[str] = None,
    ) -> int:
        """Atomically purge stale entries and commit pre-embedded chunks to Qdrant and BM25."""
        if not all_chunks:
            return 0

        doc_id = all_chunks[0].metadata.doc_id
        new_ids = [c.chunk_id for c in all_chunks]
        purged_vectors = self.vector_store.purge_document_chunks(
            doc_id=doc_id,
            keep_chunk_ids=new_ids,
        )
        indexed_vectors = self.vector_store.upsert_chunks(all_chunks)

        # Stage 4b: BM25 Lexical Indexing with Orphan Purging
        purged_bm25 = self.sparse_retriever.purge_document_chunks(
            doc_id=doc_id,
            keep_chunk_ids=new_ids,
        )
        indexed_bm25 = self.sparse_retriever.index_chunks(all_chunks)
        self.sparse_retriever.save()

        label = source_name or all_chunks[0].metadata.file_name
        logger.info(
            f"HybridIngestion: Indexed '{label}' -> {indexed_vectors} vectors "
            f"and {indexed_bm25} sparse entries (purged: {purged_vectors}v, {purged_bm25}s)"
        )
        return indexed_vectors

    def ingest_file(
        self,
        file_path: str | Path,
        *,
        tenant_id: Optional[str] = None,
        visibility: Optional[str] = None,
    ) -> int:
        """
        Ingest a file into both Qdrant Local and BM25 index.

        Returns:
            int: Number of chunks indexed.
        """
        all_chunks = self.prepare_chunks(
            file_path,
            tenant_id=tenant_id,
            visibility=visibility,
        )
        return self.commit_chunks(all_chunks, source_name=Path(file_path).name)
