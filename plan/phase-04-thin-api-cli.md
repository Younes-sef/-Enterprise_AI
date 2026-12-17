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
3. **Concurrent Read & Request-Local Safety**:
   - `SiblingWindowContextExpander` protects lookup-cache rebuilds with `threading.RLock`.
   - `FastEmbedService.model` and `CrossEncoderReranker._get_encoder()` use double-checked `threading.RLock` lazy initialization, and `FastEmbedService` caps embedding ONNX threads via `_default_embed_threads()` (`min(4, os.cpu_count() or 4)`) to prevent intra-op threadpool contention with the cross-encoder ONNX session.
   - `AdvancedRAGPipeline` stores retrieval telemetry in `threading.local()` and returns request-local `(RAGResponse, HybridRetrievalOutput)` via `query_with_details()`.
4. **Single-Worker SQLite Safety**: When `VECTOR_STORE_MODE=local`, `QdrantLocalStore` uses an exclusive local SQLite file lock. `ragflow serve` enforces `workers=1` and CLI errors translate Qdrant local lock contention into actionable guidance via `_format_cli_error()`.
5. **Partial-Init Cleanup & Graceful Draining Shutdown**:
   - If model warmup or BM25 initialization fails after `QdrantLocalStore` opens, `create_runtime()` immediately closes the vector store before propagating the error.
   - `RagRuntime.close()` marks `_closing = True` and `is_ready = False` first, acquires `_rw_lock.write_lock()` to drain in-flight readers/writers, sets `_closed = True`, and closes `QdrantLocalStore`. New operations called after close starts raise `RuntimeClosedError` (mapped to HTTP `503` in FastAPI).
6. **Upload Security & Idempotency**:
   - Client filenames are stripped of traversal segments (`/` / `\` / `..` → HTTP `400`).
   - Extensions are checked against `ALLOWED_EXTENSIONS` (HTTP `400`).
   - Uploads stream in 64 KB chunks into a staging temp file inside `UPLOAD_STORAGE_PATH` and abort at `MAX_FILE_SIZE_MB` actual bytes with HTTP `413` (never trusting declared `Content-Length`).
   - Re-uploading an identical file `(doc_id, checksum)` skips redundant chunking/embedding only when per-document chunk counts match across both Qdrant and BM25; all temporary files are deleted in `finally`.

---

## 3. Dual-Index Consistency, Parity & Re-indexing Strategy

Because Qdrant Local (SQLite + file storage) and `BM25Retriever` (in-memory corpus + JSON index) cannot participate in an atomic distributed transaction without disproportionate infrastructure, `RagRuntime` uses **explicit failure detection, compensating recovery, per-document parity checks, and an explicit degraded state**:

1. **Pre-Ingest Inspection**: Before indexing, `RagRuntime` inspects Qdrant (`QdrantLocalStore.count_document_chunks`) and BM25 to check whether `doc_id` already exists and verifies whether `(doc_id, checksum)` matches across **both** stores (`_unchanged_chunk_count`).
2. **Failure Handling in `_ingest_with_recovery()`**:
   - **New document fails after Qdrant upsert (e.g., BM25 persistence failure)**: Performs compensating cleanup on both Qdrant and BM25 so no ghost vectors remain.
   - **Existing document fails before Qdrant commits**: Restores BM25 snapshot state if sparse state was touched; indexes remain consistent.
   - **Existing document fails *after* Qdrant overwrites chunks**: Clean rollback of the old vectors is no longer possible, so `RagRuntime` sets `is_degraded = True`, records `_degraded_reason` and `_degraded_doc_ids`, logs an explicit error, and reports `{"status": "degraded", ...}` on `GET /ready` and `GET /info`.
3. **Per-Document Parity Verification**: `check_index_parity()` compares per-`doc_id` chunk counts between Qdrant (`get_doc_chunk_counts`) and BM25 (`_get_sparse_doc_counts`) rather than relying only on global chunk totals, catching swapped/skewed documents even when global counts happen to match.
4. **Reliable Re-indexing Strategy**:
   - **Targeted Document Repair (Online)**: Re-ingest the affected document(s) via `POST /ingest` or `ragflow ingest <file>`. `HybridIngestionPipeline` purges stale Qdrant/BM25 entries by `doc_id` and rewrites both stores; when `check_index_parity()` succeeds, `RagRuntime` clears `is_degraded`.
   - **Full Rebuild (Offline Recovery)**: Stop the API process so the Qdrant lock releases, clear `./data/qdrant_storage` and `./data/bm25_storage`, and run `ragflow ingest <corpus_dir>` to regenerate both indexes deterministically from source documents.

---

## 4. Configuration

New environment settings in `src/ragflow/config.py` and `.env.example`:

- `UPLOAD_STORAGE_PATH=./data/uploads`
- `API_HOST=127.0.0.1`
- `API_PORT=8000`

---

## 5. Usage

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
- `GET /ready` — Runtime readiness (`200` `{"status": "ready"}` or `{"status": "degraded", "reason": ...}` when index parity is broken / `503` when uninitialized, closing, or closed).
- `GET /info` — Active embedding, reranker, LLM, execution provider, chunk counts, parity, and degraded flags.
- `GET /documents` — Indexed document summaries (`doc_id`, `file_name`, `checksum`, `chunk_count`).
- `POST /ingest` — Multipart upload (`file`), validates & indexes into shared stores (HTTP `503` if closing/closed).
- `POST /query` — JSON `{"question": "..."}` returning `RAGResponse` with citations & telemetry (HTTP `503` if closing/closed).

---

## 6. Architecture Decision Records (ADRs)

### ADR-01: Modular Monolith with Shared `RagRuntime` Composition Root
- **Decision**: Wire `FastEmbedService`, `CrossEncoderReranker`, `QdrantLocalStore`, `BM25Retriever`, `HybridIngestionPipeline`, and `AdvancedRAGPipeline` once inside `RagRuntime` (`src/ragflow/runtime.py`) and inject it via FastAPI `lifespan` and `cli.py`.
- **Motivation**: Keeps Phases 01–03 `core/`, `interfaces/`, and `pipelines/` untouched while eliminating duplicate model loads (~0.6 GB ONNX sessions) and index drift between separate store instances.
- **Alternatives Considered**: Initializing pipelines inside FastAPI route handlers or splitting ingestion/retrieval into separate microservices.
- **Trade-offs & Limitations**: Startup blocks until warmup finishes, and `api.py` / `cli.py` share single-process assumptions.
- **Triggers to Revisit**: Independent scaling requirements for ingestion vs. querying, or deployment across multiple hosts.

### ADR-02: In-Process `_ReadWriteLock` + Single-Worker Qdrant Local (`workers=1`)
- **Decision**: Guard concurrent `query()` / `list_documents()` calls with `_rw_lock.read_lock()`, serialize `ingest_file()` / `close()` with `_rw_lock.write_lock()`, and enforce `workers=1` in `ragflow serve`.
- **Motivation**: Allows parallel query reads while preventing readers from observing half-updated Qdrant/BM25 state or contending on Qdrant Local's exclusive SQLite file lock.
- **Alternatives Considered**: File-level OS locks across processes, Redis distributed locks, or running multiple Uvicorn workers against Qdrant Local.
- **Trade-offs & Limitations**: An in-process lock provides **zero cross-process synchronization**—running `ragflow ingest` concurrently in a separate terminal while `ragflow serve` holds Qdrant Local storage fails with an exclusive SQLite lock error (surfaced cleanly by `_format_cli_error()`). Throughput scales vertically within one Python process only.
- **Triggers to Revisit**: Concurrent multi-worker API traffic, zero-downtime rolling deploys, or external batch ingestion alongside a live API server.

### ADR-03: Synchronous Threadpool FastAPI Handlers (`def`)
- **Decision**: Define `/info`, `/documents`, `/ingest`, and `/query` as regular synchronous `def` endpoints rather than `async def`.
- **Motivation**: Document parsing, ONNX embedding/reranking, BM25 I/O, and Qdrant Local queries are CPU/disk-bound synchronous calls; `def` routes automatically run on AnyIO's worker threadpool without blocking the asyncio event loop.
- **Alternatives Considered**: `async def` routes calling `anyio.to_thread.run_sync` manually, or rewriting pipelines to `async`.
- **Trade-offs & Limitations**: Concurrency is bounded by FastAPI/AnyIO's default threadpool (and CPU contention if many ONNX rerank calls overlap simultaneously); `FastEmbedService` caps ONNX `intra_op` threads to `min(4, os.cpu_count() or 4)` to reduce cross-session contention.
- **Triggers to Revisit**: High-concurrency request queueing requiring explicit bulkhead semaphores or remote async vector/LLM I/O.

### ADR-04: Ephemeral Streaming Upload Staging & `(doc_id, checksum)` Idempotency
- **Decision**: Stream multipart uploads into temporary staging files under `UPLOAD_STORAGE_PATH` while enforcing `MAX_FILE_SIZE_MB` on actual bytes read, check `(doc_id, checksum)` parity across both stores, and remove temporary staging files after ingestion.
- **Motivation**: Prevents memory exhaustion from spoofed `Content-Length` headers, avoids leaving unauthenticated arbitrary files on disk, and prevents redundant re-embedding on unchanged re-uploads without trusting unverified single-store state.
- **Alternatives Considered**: Buffering uploads in memory (`await file.read()`), keeping permanent raw uploads on disk without cleanup, or tracking uploaded checksums in a separate metadata SQLite database.
- **Trade-offs & Limitations**: Source uploads are ephemeral, so offline full-corpus rebuilds require the caller's original source corpus directory; ingestion derives `doc_id` from normalized filename/source identity.
- **Triggers to Revisit**: Requirements to download/preview original uploaded binaries via the API or audit source documents inside the app.

### ADR-05: Compensating Recovery & Explicit `degraded` State Instead of Distributed 2PC
- **Decision**: Use `_ingest_with_recovery()` to run compensating purges on new-document failures, restore BM25 snapshots on pre-Qdrant failures, verify per-document chunk parity (`check_index_parity()`), and enter an explicit `degraded` state (`GET /ready` → `{"status": "degraded"}`) if an update fails after Qdrant commits.
- **Motivation**: A write lock does not make two independent local stores transactional; explicit detection + degraded reporting avoids silently serving skewed hybrid indexes without adding a WAL or distributed transaction manager.
- **Alternatives Considered**: Ignoring partial failures, storing dual-index WAL journals in SQLite, or deploying Postgres + remote search clusters prematurely.
- **Trade-offs & Limitations**: An operator or caller must re-ingest the degraded document(s) (reported via `_degraded_doc_ids`)—or run an offline full rebuild—to restore full parity after a post-Qdrant update failure.
- **Triggers to Revisit**: Frequent ingestion failures under high write load or strict zero-operator-intervention SLA for write durability.

---

## 7. Single-Process Limits & Future Evolution Path

The current Phase 04 system is an intentionally simple **single-process modular monolith**. Moving beyond its single-node boundaries requires targeted infrastructure swaps rather than rewriting `core/` or `pipelines/`:

1. **External Qdrant Server (`VECTOR_STORE_MODE=remote`)**:
   - **When**: Need multiple API workers, concurrent CLI ingestion alongside a live API server, or rolling deployments.
   - **Change**: Replace `QdrantLocalStore` with a remote `QdrantClient(url=...)` adapter behind the unchanged `VectorStore` protocol (`interfaces/contracts.py`) and relax `workers=1`.
2. **Multiple Uvicorn / Gunicorn Workers**:
   - **When**: HTTP request concurrency or CPU utilization saturates a single Python process.
   - **Change**: Prerequisite: externalize Qdrant (Step 1) and sparse state (Step 3); note each worker will load its own local ONNX embedding/reranker sessions (~0.6+ GB RAM per worker) unless inference is also externalized.
3. **Shared Sparse Search Store (Replacing JSON-backed `BM25Retriever`)**:
   - **When**: Corpus outgrows in-memory tokenization or multiple workers must ingest/search the same live sparse index.
   - **Change**: Implement an adapter behind the unchanged `SparseRetriever` protocol backed by Qdrant sparse vectors, OpenSearch/Elasticsearch, or SQLite FTS5.
4. **Background Ingestion Jobs (`POST /ingest` → `202 Accepted`)**:
   - **When**: Large multi-PDF/DOCX uploads regularly exceed reverse-proxy or client HTTP timeouts.
   - **Change**: Queue validated staged files onto a lightweight worker loop or task queue, expose `GET /jobs/{id}`, and notify/update the shared index asynchronously while preserving `_ReadWriteLock` or remote-store read isolation.
