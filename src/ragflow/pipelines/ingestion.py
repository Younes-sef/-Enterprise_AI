from pathlib import Path
from typing import List
from ragflow.config import settings
from ragflow.core.models import DocumentChunk
from ragflow.interfaces.contracts import DocumentLoader, EmbeddingService, TextSplitter, VectorStore
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.loaders.document_loader import UnifiedDocumentLoader
from ragflow.services.splitters.token_splitter import RecursiveTokenSplitter
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


class IngestionPipeline:
    """Stateless document ingestion pipeline orchestrating loading, chunking, embedding, and indexing."""

    def __init__(
        self,
        loader: DocumentLoader | None = None,
        splitter: TextSplitter | None = None,
        embedder: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        batch_size: int | None = None,
    ):
        self.loader = loader or UnifiedDocumentLoader()
        self.splitter = splitter or RecursiveTokenSplitter()
        self.embedder = embedder or FastEmbedService()
        self.vector_store = vector_store or QdrantLocalStore()
        self.batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE

    def ingest_file(self, file_path: str | Path) -> int:
        """Execute full ingestion lifecycle for a single document.
        
        Returns:
            int: Number of chunks indexed.
        """
        # 1. Load and validate document
        text, metadata = self.loader.load(file_path)

        # 2. Stream chunks through generator
        chunk_generator = self.splitter.split(text, metadata)
        all_chunks: List[DocumentChunk] = list(chunk_generator)

        if not all_chunks:
            return 0

        doc_id = metadata.get("doc_id") or all_chunks[0].metadata.doc_id

        # 3. Batch compute embeddings
        for i in range(0, len(all_chunks), self.batch_size):
            batch = all_chunks[i : i + self.batch_size]
            texts_to_embed = [c.content for c in batch]
            embeddings = self.embedder.embed_batch(texts_to_embed)

            for chunk, emb in zip(batch, embeddings):
                chunk.embedding = emb

        # 4. Purge outdated chunks if document was previously indexed
        new_chunk_ids = [c.chunk_id for c in all_chunks]
        self.vector_store.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=new_chunk_ids)

        # 5. Idempotent upsert
        indexed_count = self.vector_store.upsert_chunks(all_chunks)
        return indexed_count
