from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Lineage and audit metadata for a document chunk."""

    doc_id: str = Field(..., description="Unique document ID (SHA-256 of canonical source or URI)")
    source: str = Field(..., description="Sanitized relative or canonical source path")
    file_name: str = Field(..., description="Original document file name")
    page_number: Optional[int] = Field(None, description="Page number for paginated docs")
    chunk_index: int = Field(..., description="0-indexed sequence number of chunk within the document")
    token_count: int = Field(..., description="Calculated token length")
    checksum: str = Field(..., description="SHA-256 checksum of the parent document")
    embedding_model: str = Field(..., description="Model identifier used for vectorization")
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tenant_id: Optional[str] = Field("default", description="Tenant/workspace identifier")
    extra: Dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """Atomic unit of text and metadata stored in the vector database."""

    chunk_id: str = Field(..., description="Deterministic UUIDv5 chunk version identifier")
    content: str = Field(..., min_length=1, description="Raw text content of the chunk")
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = Field(None, description="Dense vector embedding")


class RetrievalResult(BaseModel):
    """Result of vector or lexical search combining chunk and normalized score."""

    chunk: DocumentChunk
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Normalized similarity score")


class RerankedResult(RetrievalResult):
    """Retrieval result enriched with cross-encoder logit, fusion ranks, and expansion status."""

    rerank_score: float = 0.0
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    is_expanded: bool = False
    sibling_chunk_ids: List[str] = Field(default_factory=list)
    raw_content: Optional[str] = None


class TokenTelemetry(BaseModel):
    """Operational telemetry tracking tokens consumed and processing latency."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


class RAGResponse(BaseModel):
    """Final output data contract returned to callers."""

    query: str
    answer: str
    citations: List[ChunkMetadata]
    context_used: List[str]
    retrieval_scores: List[float]
    telemetry: TokenTelemetry
    evidence_found: bool = True


class ChunkType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    CODE = "code"
    HEADER = "header"


class ParsedBlock(BaseModel):
    """Intermediate structural element extracted from a raw document."""

    block_type: ChunkType
    content: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    table_markdown: Optional[str] = None


class ParsedDocument(BaseModel):
    """Full structural output of a document parser."""

    file_name: str
    source: str
    checksum: str
    page_count: int = 0
    blocks: List[ParsedBlock] = Field(default_factory=list)
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)
