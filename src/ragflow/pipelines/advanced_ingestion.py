"""
Phase 02 — Advanced Ingestion Pipeline.

Parses structured documents, performs structure-aware chunking, embeds batches,
and atomically updates Qdrant Local.
"""
from __future__ import annotations

from pathlib import Path

from loguru import logger

from ragflow.config import settings
from ragflow.interfaces.contracts import EmbeddingService, StructuralSplitter, VectorStore
from ragflow.pipelines._shared import PARSER_MAP, prepare_and_index_vectors
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.security.validator import PathValidator
from ragflow.services.splitters.structure_splitter import StructureAwareSplitter
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


class AdvancedIngestionPipeline:
    """
    Phase 02 ingestion pipeline.

    Flow:
        file → PathValidator → AdvancedDocumentParser (by ext)
             → StructureAwareSplitter → BatchEmbedder → VectorStore
    """

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        splitter: StructuralSplitter | None = None,
        batch_size: int | None = None,
        validator: PathValidator | None = None,
    ):
        self.embedder = embedder or FastEmbedService()
        self.vector_store = vector_store or QdrantLocalStore()
        self.splitter = splitter or StructureAwareSplitter()
        self.batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE
        self._base_validator = validator or PathValidator(
            allowed_extensions=set(PARSER_MAP.keys())
        )

    def ingest_file(self, file_path: str | Path) -> int:
        """
        Ingest a single document end-to-end.

        Returns:
            int: Number of chunks stored in the vector database.
        """
        _, _, indexed = prepare_and_index_vectors(
            file_path=file_path,
            base_validator=self._base_validator,
            splitter=self.splitter,
            embedder=self.embedder,
            batch_size=self.batch_size,
            vector_store=self.vector_store,
        )
        if indexed:
            logger.info(f"Indexed {indexed} chunks for '{Path(file_path).name}'")
        return indexed
