from typing import Iterator, List, Optional, Protocol, Sequence

from ragflow.core.models import DocumentChunk, ParsedDocument, RetrievalResult, TokenTelemetry


class DocumentLoader(Protocol):
    """Protocol for Phase 01 plain document ingestion loaders."""

    def load(self, file_path: str) -> tuple[str, dict]:
        """Read and validate document contents with size and extension guards."""
        ...


class AdvancedDocumentParser(Protocol):
    """Parses a file into a structured ParsedDocument with blocks, tables, and pages."""

    def parse(self, file_path: str) -> ParsedDocument:
        """Return structured ParsedDocument for the given file."""
        ...


class TextSplitter(Protocol):
    """Protocol for text splitting strategies."""

    def split(self, text: str, doc_metadata: dict) -> Iterator[DocumentChunk]:
        """Stream chunks from text using token-aware splitting."""
        ...


class StructuralSplitter(Protocol):
    """Converts a ParsedDocument into a stream of semantically coherent DocumentChunks."""

    def split_document(self, document: ParsedDocument) -> Iterator[DocumentChunk]:
        """Yield chunks that respect document structure and fall back to token-splitting."""
        ...


class EmbeddingService(Protocol):
    """Protocol for embedding generation services."""

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Batch compute embeddings with retry & backoff resilience."""
        ...

    def embed_query(self, query: str) -> List[float]:
        """Compute a single query embedding vector."""
        ...


class VectorStore(Protocol):
    """Protocol for vector storage engines (Qdrant, PgVector, etc.)."""

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Idempotently insert or update document chunks."""
        ...

    def purge_document_chunks(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        """Purge outdated or obsolete chunks for a document to prevent ghosts."""
        ...

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[RetrievalResult]:
        """Execute vector similarity search with threshold filtering."""
        ...


class SparseRetriever(Protocol):
    """Protocol for sparse/lexical retrieval engines (BM25)."""

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Idempotently index chunks into the inverted index."""
        ...

    def purge_document_chunks(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        """Purge outdated chunks for a document."""
        ...

    def search(self, query: str, top_k: int = 25) -> List[RetrievalResult]:
        """Execute BM25 lexical search."""
        ...

    def save(self, storage_path: Optional[str] = None) -> None:
        """Persist index state to disk."""
        ...

    def load(self, storage_path: Optional[str] = None) -> None:
        """Restore index state from disk."""
        ...


class Reranker(Protocol):
    """Protocol for cross-encoder re-ranking models."""

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> List[RetrievalResult]:
        """Re-rank candidate chunks by joint cross-attention with query."""
        ...


class ContextExpander(Protocol):
    """Protocol for dynamic context window expansion."""

    def expand(
        self,
        results: Sequence[RetrievalResult],
        chunk_registry: Optional[dict[str, DocumentChunk]] = None,
    ) -> List[RetrievalResult]:
        """Expand surviving chunks with adjacent sibling context."""
        ...


class LLMClient(Protocol):
    """Protocol for LLM generation clients."""

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> tuple[str, TokenTelemetry]:
        """Execute grounded generation with retry resilience and token telemetry."""
        ...
