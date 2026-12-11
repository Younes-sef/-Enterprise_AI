# Phase 01: Basic RAG System — Final Architecture & Engineering Plan

## 1. Overview & Core Philosophy

The objective of Phase 01 is to build a **production-grade baseline RAG foundation** that harmonizes **AI Engineering** and **System Design**.

### Implementation Principle
> **"Design for scalability, reliability, and security from Day 1, but implement operational complexity only when strictly needed."**

We avoid throwaway scripting by establishing strict architectural boundaries (Protocols/Interfaces) and data contracts. This guarantees that future capabilities (advanced parsing, hybrid search, agentic loops, multi-tenancy, and distributed clusters) slot in with **zero rewrites** of core business logic.

---

## 2. Complete End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Client_Layer ["1. Ingress & Client Layer"]
        CLI["CLI / Python API"]
        Config["Settings (Pydantic Settings + .env)"]
    end

    subgraph Security_Gate ["2. Security & Quarantine Boundary"]
        PathValidator["Path Resolver & Quarantine Validator\n(Path Traversal Guard, Size & Ext Limit)"]
        SecretVault["Secret Isolation (No Hardcoded Keys)"]
    end

    subgraph Ingestion_Pipeline ["3. Ingestion Subsystem (Stateless & Batch-Driven)"]
        DocLoader["Document Loader (.txt, .md, .pdf)"]
        Splitter["Text Splitter (Token-Aware Recursive)"]
        Hasher["SHA-256 Checksum & Deterministic ID Generator"]
        OrphanCleaner["Document Version & Outdated Chunk Purger"]
        BatchQueue["Streaming Chunk Generator (EMBEDDING_BATCH_SIZE=64)"]
        Embedder["Embedding Service (Tenacity Retry + Jitter)"]
    end

    subgraph Storage_Boundary ["4. Storage Subsystem (Decoupled Interface)"]
        VectorStoreInterface["<<Protocol>> VectorStore"]
        QdrantLocal["Qdrant Local (File/Disk - Single Worker Mode)"]
        QdrantServer["[Future Phase] Qdrant Clustered Server"]
        VectorStoreInterface --> QdrantLocal
        VectorStoreInterface -.-> QdrantServer
    end

    subgraph Retrieval_Inference ["5. Retrieval & Inference Subsystem"]
        Retriever["Retriever Engine (Top-K + Metadata Filters)"]
        ScoreGate{"Similarity Score >= 0.65\nEvidence Gate"}
        FallbackAnswer["Deterministic Fallback\n('Insufficient evidence found.')\n(Skip LLM Call)"]
        PromptBuilder["Strict Grounding Prompt Assembler\n(Inline Citations Enforcement)"]
        LLMClient["LLM Service (Tenacity Retry + Jitter)"]
        ResponseModel["RAGResponse Model\n(Answer + Citations + Token/Latency Telemetry)"]
    end

    %% Flow connections
    CLI --> Config
    CLI --> PathValidator
    Config --> SecretVault

    PathValidator --> DocLoader
    DocLoader --> Splitter
    Splitter --> Hasher
    Hasher --> OrphanCleaner
    OrphanCleaner --> BatchQueue
    BatchQueue --> Embedder
    Embedder --> VectorStoreInterface

    CLI --> Retriever
    Retriever --> VectorStoreInterface
    Retriever --> ScoreGate
    ScoreGate -- "< 0.65 (Insufficient)" --> FallbackAnswer
    ScoreGate -- ">= 0.65 (Evidence Met)" --> PromptBuilder
    PromptBuilder --> LLMClient
    LLMClient --> ResponseModel
```

---

## 3. The 3 Architectural Pillars (Rigorous Specifications)

### 3.1. Scalability Specifications

1. **Stateless Processing:**
   - Ingestion and retrieval pipelines may hold temporary memory during an active execution run, but **never depend on worker memory or persistent global state across invocations**.
   - Any worker process can be spawned, restarted, or invoked independently.
2. **Batch Processing & Streaming Chunks:**
   - Document loading and chunking yield Python generators (`Iterator[DocumentChunk]`).
   - Embedding dispatch is chunked into configurable batches via `EMBEDDING_BATCH_SIZE=64` (configurable via environment variable) to control memory footprint and respect provider batch limits.
3. **Pluggable Vector Store:**
   - Core modules interact strictly with a `VectorStore` protocol interface.
   - **Phase 01:** Implemented via **Qdrant Local** (persisted on disk at `./data/qdrant_storage`).
   - **Concurreny Boundary:** Qdrant local uses embedded SQLite/file-locks and is strictly limited to a **single worker process**.
   - **Future-Proofing:** Moving to multi-worker or cloud production requires changing only the backend connection string to a distributed Qdrant Server, without altering ingestion or retrieval logic.

---

### 3.2. Reliability Specifications

1. **Robust Retry Mechanism (Tenacity):**
   - All network calls (Embedding API and LLM API) are wrapped with `@retry` decorators using:
     - **Strategy:** Exponential backoff with random jitter.
     - **Attempts:** Maximum 3 attempts.
     - **Delays:** Minimum 1.0 second, maximum 10.0 seconds.
     - **Retry Targets:** Transient network faults, rate limits (HTTP 429), server overloads (HTTP 503), and connection timeouts.
2. **Idempotent Ingestion & Outdated Chunk Purging:**
   - Deterministic content hashing prevents duplicate vectors:
     $$\text{chunk\_id} = \text{SHA-256}(\text{doc\_id} + \text{chunk\_index} + \text{content})$$
   - Uses `upsert` semantics to ensure repeated ingestion runs are idempotent.
   - **Chunk Pruning / Invalidation:** When a document is re-indexed (or modified), all existing chunks for that `doc_id` with non-matching content hashes are deleted from the vector store prior to insertion to prevent "ghost/zombie" chunks.
3. **Hallucination Prevention (Dual-Layer Guardrail):**
   - **Layer 1 (The Retrieval Gate):** If the top retrieved chunks do not meet the minimum similarity threshold (initial threshold: `SCORE_THRESHOLD = 0.65`, calibrated during evaluation), the system **bypasses LLM generation entirely** and returns a deterministic refusal message. This saves token spend and mitigates out-of-domain hallucinations.
   - **Layer 2 (Prompt Grounding):** When evidence is passed to the LLM, the system instruction strictly forbids extrapolation and mandates inline citations: `[Source: <file_name>, Page: <page_number>]`.

---

### 3.3. Security & Data Governance Specifications

1. **Path Security & File Quarantine:**
   - Ingestion paths are canonicalized (`Path.resolve()`) and checked against an allowed directory boundary to prevent directory traversal attacks (`../../etc/passwd`).
   - Enforce explicit file extension whitelisting (`.txt`, `.md`, `.pdf`) and maximum file size limits (e.g., `MAX_FILE_SIZE_MB = 10MB`).
2. **Secrets & Environment Management:**
   - Zero hardcoded credentials or API keys.
   - Configuration is managed strictly via `pydantic-settings` reading from environment variables and `.env`.
   - `.env` and local storage directories are permanently added to `.gitignore`.
3. **Comprehensive Audit Metadata:**
   - Every indexed chunk stores rich audit metadata within the vector payload:
     - `doc_id`: Unique identifier of the source file.
     - `chunk_id`: Deterministic hash of the chunk content.
     - `source`: Sanitized file path.
     - `file_name`: Original name of the document.
     - `page_number`: Extracted page number (or null for plain text).
     - `checksum`: SHA-256 checksum of the parent document.
     - `embedding_model`: Name/version of the embedding model used.
     - `created_at`: UTC ISO timestamp of ingestion.
     - `tenant_id`: Included as an optional field from Day 1 to guarantee zero schema migration when multi-tenancy arrives in Phase 05.

---

## 4. Formal Data Contracts (`src/ragflow/core/`)

```python
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

class ChunkMetadata(BaseModel):
    doc_id: str = Field(..., description="Unique document ID (SHA-256 of file or URI)")
    source: str = Field(..., description="Sanitized relative or canonical source path")
    file_name: str = Field(..., description="Document file name")
    page_number: Optional[int] = Field(None, description="Page number for paginated docs")
    chunk_index: int = Field(..., description="0-indexed sequence number of chunk")
    token_count: int = Field(..., description="Calculated token length")
    checksum: str = Field(..., description="SHA-256 checksum of the parent file")
    embedding_model: str = Field(..., description="Model identifier used for vectorization")
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    tenant_id: Optional[str] = Field("default", description="Tenant/workspace identifier for future Phase 05")
    extra: Dict[str, Any] = Field(default_factory=dict)

class DocumentChunk(BaseModel):
    chunk_id: str = Field(..., description="Deterministic SHA-256 chunk identifier")
    content: str = Field(..., min_length=1, description="Raw text content of the chunk")
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = Field(None, description="Dense vector embedding")

class RetrievalResult(BaseModel):
    chunk: DocumentChunk
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Normalized similarity score")

class TokenTelemetry(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0

class RAGResponse(BaseModel):
    query: str
    answer: str
    citations: List[ChunkMetadata]
    context_used: List[str]
    retrieval_scores: List[float]
    telemetry: TokenTelemetry
    evidence_found: bool = True
```

---

## 5. Core Interface Contracts (`src/ragflow/interfaces/`)

```python
from typing import Iterator, List, Optional, Protocol, Sequence
from ragflow.core.models import DocumentChunk, RetrievalResult, TokenTelemetry

class DocumentLoader(Protocol):
    def load(self, file_path: str) -> str:
        """Read and validate document contents with size and extension guards."""
        ...

class TextSplitter(Protocol):
    def split(self, text: str, doc_metadata: dict) -> Iterator[DocumentChunk]:
        """Stream chunks from text using token-aware splitting."""
        ...

class EmbeddingService(Protocol):
    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Batch compute embeddings with Tenacity retry & backoff."""
        ...
    def embed_query(self, query: str) -> List[float]:
        """Compute single query embedding."""
        ...

class VectorStore(Protocol):
    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Idempotently insert or update document chunks."""
        ...
    def purge_document_chunks(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        """Purge outdated or deleted chunks for a document."""
        ...
    def search(self, query_vector: List[float], top_k: int = 5, score_threshold: float = 0.0) -> List[RetrievalResult]:
        """Execute similarity search with threshold filtering."""
        ...

class LLMClient(Protocol):
    def generate(self, prompt: str, system_instruction: Optional[str] = None) -> tuple[str, TokenTelemetry]:
        """Execute grounded generation with retry resilience and token telemetry."""
        ...
```

---

## 6. Project Directory Layout

```text
ragFlow/
├── .env.example
├── .gitignore
├── pyproject.toml
├── plan/
│   ├── read.md
│   └── phase-01-basic-rag.md
├── src/
│   └── ragflow/
│       ├── __init__.py
│       ├── config.py              # Pydantic Settings & environment validation
│       ├── core/                  # Domain contracts (ChunkMetadata, DocumentChunk, RAGResponse)
│       │   ├── __init__.py
│       │   └── models.py
│       ├── interfaces/            # Protocol definitions (DIP)
│       │   ├── __init__.py
│       │   ├── loader.py
│       │   ├── splitter.py
│       │   ├── embedder.py
│       │   ├── vector_store.py
│       │   └── llm.py
│       ├── services/              # Concrete implementations
│       │   ├── security/          # Path sanitizer & file validator
│       │   ├── loaders/           # TextLoader, MarkdownLoader, PDFLoader
│       │   ├── splitters/         # RecursiveTokenSplitter
│       │   ├── embeddings/        # FastEmbed (Local) / Cloud Embeddings
│       │   ├── vector_stores/     # QdrantLocalStore (Local file storage)
│       │   └── llms/              # GeminiLLMClient / OpenAIClient / MockClient
│       └── pipelines/             # Orchestrated execution pipelines
│           ├── ingestion.py       # IngestionPipeline (batching, hashing, pruning)
│           └── rag.py             # QueryPipeline (evidence gate, prompt, synthesis)
├── tests/
│   ├── unit/                      # Splitters, path security, hashers, models
│   ├── integration/               # Ingestion -> Qdrant -> Retrieval flow
│   └── eval/                      # 20-sample Golden Set (Hit@K, MRR, Faithfulness)
└── data/
    └── qdrant_storage/            # Local Qdrant persistence directory (gitignored)
```

---

## 7. Definition of Done (DoD) & Acceptance Criteria

1. **System & Security:**
   - Path traversal attempts (e.g. `../../secret.txt`) fail safely with a logged security error.
   - File extensions and file size limits are strictly verified before parsing.
   - All credentials load through `Settings`; zero secrets committed.
2. **Reliability & Idempotency:**
   - Ingesting the same file twice produces **zero duplicate chunks** in Qdrant.
   - Ingesting a modified version of an existing file automatically purges obsolete chunks.
   - Network interruptions or simulated 429 errors trigger Tenacity retries up to 3 times before failing gracefully.
   - Out-of-domain queries with similarity score `< 0.65` bypass LLM invocation and return the deterministic refusal.
3. **Scalability:**
   - Chunks are fed through streaming generators in batches of `EMBEDDING_BATCH_SIZE=64`.
   - Pipelines operate statelessly without worker cross-dependencies.
4. **Verification & Testing:**
   - Unit and integration tests pass with $\ge 85\%$ coverage on core services.
   - Baseline evaluation run on a 20-sample golden set outputs logged metrics: **Hit@3, Hit@5, MRR, and Groundedness**.
