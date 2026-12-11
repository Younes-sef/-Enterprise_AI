# Phase 04: Thin FastAPI + CLI Service — Architecture & Operations Guide

## 1. Overview

Phase 04 wraps the existing `ragFlow` hybrid RAG engine behind two thin application entrypoints without modifying any domain models (`core/`), service protocols (`interfaces/`), or pipeline orchestration (`pipelines/`):

- **Shared Runtime (`src/ragflow/runtime.py`)**: Single composition root (`RagRuntime`, `create_runtime`) managing model warmup, shared Qdrant/BM25 instances, idempotent upload handling, reader-writer synchronization, and clean shutdown.
- **HTTP API (`src/ragflow/api.py`)**: FastAPI application using `lifespan` startup/shutdown, synchronous threadpool handlers (`def`), streaming upload limits, and strict path/extension validation.
- **CLI (`src/ragflow/cli.py`)**: Standard-library `argparse` CLI registered as `ragflow` (`ingest`, `query`, `serve`).

---

## 2. Architecture & Concurrency Model

```text
HTTP Client (curl / UI) ──► FastAPI (`api.py`, lifespan, def handlers) ──┐
                                                                         ├──► RagRuntime (`runtime.py`)
Terminal User ────────────► argparse CLI (`cli.py`) ─────────────────────┘       ├── HybridIngestionPipeline  (write_lock)
                                                                                 └── AdvancedRAGPipeline      (read_lock)
                                                                                       │
                                                                                       ▼
                                                                             Shared QdrantLocalStore + BM25Retriever
```

### Key Safeguards
1. **Shared State**: `HybridIngestionPipeline` and `AdvancedRAGPipeline` share the exact same in-memory `VectorStore` (`QdrantLocalStore`) and `SparseRetriever` (`BM25Retriever`) instances so newly ingested documents are searchable immediately.
2. **Reader-Writer Consistency (`_ReadWriteLock`)**: Multiple `/query` and `/documents` reads execute concurrently while ingestion operations run under an exclusive `write_lock`, preventing queries from seeing half-updated Qdrant vs. BM25 state.
3. **Single-Worker SQLite Safety**: When `VECTOR_STORE_MODE=local`, `QdrantLocalStore` uses an exclusive local SQLite file lock. `ragflow serve` enforces `workers=1`.
4. **Partial-Init Cleanup**: If model warmup or BM25 initialization fails after `QdrantLocalStore` opens, `create_runtime()` immediately closes the vector store before propagating the error.
5. **Upload Security & Idempotency**:
   - Client filenames are stripped of traversal segments (`/` / `\` / `..` → HTTP `400`).
   - Extensions are checked against `ALLOWED_EXTENSIONS` (HTTP `400`).
   - Uploads stream in 64 KB chunks into a staging temp file inside `UPLOAD_STORAGE_PATH` and abort at `MAX_FILE_SIZE_MB` actual bytes with HTTP `413` (never trusting declared `Content-Length`).
   - Re-uploading an identical file `(doc_id, checksum)` skips redundant chunking/embedding; all temporary files are deleted in `finally`.

---

## 3. Configuration

New environment settings in `src/ragflow/config.py` and `.env.example`:

- `UPLOAD_STORAGE_PATH=./data/uploads`
- `API_HOST=127.0.0.1`
- `API_PORT=8000`

---

## 4. Usage

### CLI Commands
```bash
# Inspect CLI options (zero model initialization)
uv run ragflow --help

# Ingest a file or directory
uv run ragflow ingest ./tests/eval/sample_knowledge_doc.md

# Query indexed documents
uv run ragflow query "What is the p99 ingestion latency SLA?"
uv run ragflow query "What is the p99 ingestion latency SLA?" --no-rerank

# Start HTTP server (single worker enforced for Qdrant Local)
uv run ragflow serve --host 127.0.0.1 --port 8000
```

### FastAPI Endpoints
- `GET /health` — Application liveness (`{"status": "ok"}`).
- `GET /ready` — Runtime readiness (`200` ready / `503` not ready).
- `GET /info` — Active embedding, reranker, LLM, execution provider, and chunk count.
- `GET /documents` — Indexed document summaries (`doc_id`, `file_name`, `checksum`, `chunk_count`).
- `POST /ingest` — Multipart upload (`file`), validates & indexes atomically.
- `POST /query` — JSON `{"question": "..."}` returning `RAGResponse` with citations & telemetry.
