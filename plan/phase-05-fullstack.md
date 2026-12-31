# Phase 05: Full-Stack Backend & Frontend System (Shared + Private Docs)

## 1. Objective & Design Philosophy

Transform `ragFlow` from a single-user RAG API/CLI into a **complete full-stack backend + frontend application** while preserving the Lean Modular Monolith architecture from Phases 01–04:

- **Backend as a real system, not an AI wrapper:** SQLite persistence (WAL mode), authentication, document access control (`shared` + `private`), full CRUD lifecycle (`upload`, `list`, `delete`, `conversations`), rate limiting, correlation IDs, unified JSON errors, and CORS.
- **Not too complex:** Zero microservices, Postgres, Redis, Celery, Kafka, or ORM migration bloat. Python stdlib `sqlite3` + stdlib HMAC/PBKDF2 handles relational state and auth; `RagRuntime` remains the single-process AI composition root (`workers=1`).
- **Preserve Phases 01–04 contracts:** `core/models.py`, `interfaces/contracts.py`, and existing pipelines/benchmarks continue working unchanged.

---

## 2. High-Level System Architecture

```text
  [Next.js + TypeScript App Router] (frontend/)
     ├── Auth (/login, /register)
     ├── Chat Workspace (Saved conversations, Citations, Context drawer, Evidence Gate badge)
     ├── Documents Console (Upload shared/private, Filter, Delete, Sync parity badge)
     └── System Diagnostics (/ready degraded banner, Active models, Parity counts)
                 │
                 │  JSON over HTTP (CORS in dev :3000 / optional static export in prod)
                 ▼
  FastAPI Backend (src/ragflow/api.py + middleware + routes)
     ├── CORSMiddleware + X-Request-ID + Structured Access Logs + Unified Error Envelope
     ├── In-Memory Sliding-Window Rate Limiter (/auth/*, /ingest, /query -> HTTP 429)
     ├── Auth Dependency: Bearer HMAC-SHA256 Token -> current_user (id, email, role)
     │
     ├──► AppDatabase (src/ragflow/storage/app_db.py — ./data/app.db, sqlite3 WAL)
     │      ├── users         (auth credentials & role)
     │      ├── documents     (doc_id, owner_id, visibility, checksum, size, status)
     │      ├── conversations (user-scoped chat threads)
     │      └── messages      (user queries + grounded answers, citations, context, telemetry)
     │
     └──► RagRuntime (src/ragflow/runtime.py — existing shared composition root)
            ├── _ReadWriteLock (parallel read_lock queries, exclusive write_lock ingest/delete)
            ├── QdrantLocalStore (pre-top_k MatchAny filter on allowed_doc_ids)
            └── BM25Retriever    (pre-top_k allowed_doc_ids filter)
```

---

## 3. Core Engineering Decisions

### 3.1 Dual Visibility Model: `shared` + `private` Documents

1. **Identity Without Collisions:**
   - Existing `PathValidator.compute_doc_id()` hashes the canonical path.
   - Multi-user uploads stage under visibility-scoped namespaces inside `UPLOAD_STORAGE_PATH` (preserving `PathValidator`'s boundary checks):
     - **Shared documents:** `UPLOAD_STORAGE_PATH/shared/<safe_filename>`
     - **Private documents:** `UPLOAD_STORAGE_PATH/private/<owner_id>/<safe_filename>`
   - **Result:** User A and User B can both upload a private `notes.txt` with zero `doc_id` collisions, while re-uploading a shared `company_policy.pdf` updates the shared document deterministically.

2. **Access Control Matrix:**
   | Action | `private` Document | `shared` Document |
   |---|---|---|
   | **View / List / Search** | Owner (`owner_id == user.id`) only | Any authenticated user |
   | **Upload / Update** | Owner (`owner_id == user.id`) | Owner (or `admin` if updating existing shared doc; new names allowed for any authenticated user) |
   | **Delete** | Owner (`owner_id == user.id`) | Owner or `admin` (`403 Forbidden` otherwise) |

3. **Zero-Leak Pre-`top_k` Retrieval Filtering:**
   - Filtering *after* retrieval (`top_k`) leaks ranking slots to unauthorized private documents (User B's private docs could crowd out User A's allowed docs in `top_k=25`).
   - **Solution (Backward-Compatible):** Add an optional `allowed_doc_ids: Optional[set[str]] = None` parameter to `QdrantLocalStore.search()`, `BM25Retriever.search()`, and `HybridRetrievalEngine.retrieve()` without modifying `interfaces/contracts.py` Protocols:
     - `allowed_doc_ids is None` → unchanged Phase 01–04 behavior (CLI & benchmarks).
     - `allowed_doc_ids == set()` → immediate short-circuit (`evidence_found=False`) with zero embedding/reranking work.
     - `allowed_doc_ids` non-empty → Qdrant applies `MatchAny(any=sorted(allowed_doc_ids))` and BM25 skips disallowed `doc_id` chunks **before** `top_k` selection. `SiblingWindowContextExpander` only expands within the matched chunk's `doc_id`, preserving isolation.

---

### 3.2 SQLite Application Database (`./data/app.db`)

Managed by `src/ragflow/storage/app_db.py` using Python's built-in `sqlite3` (`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`):

- **`users`**:
  - `id` (TEXT PK UUID), `email` (TEXT UNIQUE NOT NULL), `password_hash` (TEXT NOT NULL — `pbkdf2_hmac` SHA-256 + per-user salt), `role` (TEXT DEFAULT `'user'`), `created_at` (TEXT).
- **`documents`**:
  - `doc_id` (TEXT PK), `owner_id` (TEXT FK → `users.id`), `visibility` (TEXT CHECK IN `('private', 'shared')`), `file_name` (TEXT), `checksum` (TEXT), `file_size_bytes` (INTEGER), `chunk_count` (INTEGER), `status` (TEXT — `'ready'` / `'degraded'`), `created_at` (TEXT), `updated_at` (TEXT).
- **`conversations`**:
  - `id` (TEXT PK UUID), `user_id` (TEXT FK → `users.id` ON DELETE CASCADE), `title` (TEXT), `created_at` (TEXT), `updated_at` (TEXT).
- **`messages`**:
  - `id` (TEXT PK UUID), `conversation_id` (TEXT FK → `conversations.id` ON DELETE CASCADE), `role` (TEXT CHECK IN `('user', 'assistant')`), `content` (TEXT), `evidence_found` (INTEGER/BOOL NULL), `citations_json` (TEXT NULL), `context_used_json` (TEXT NULL), `retrieval_scores_json` (TEXT NULL), `telemetry_json` (TEXT NULL), `created_at` (TEXT).

**Consistency Between SQLite and Search Stores (`RagRuntime`):**
- Qdrant + BM25 are updated first inside `write_lock()`, then SQLite `documents` metadata is upserted/deleted.
- If a document fails mid-update after Qdrant commits (`RagRuntime.is_degraded = True`), SQLite records `status = 'degraded'`.
- `GET /documents` merges SQLite catalog metadata (`visibility`, `owner_id`, `file_size_bytes`, `updated_at`) with live parity flags from `RagRuntime`.

---

### 3.3 Authentication & Token Design

- Zero extra dependencies: stdlib `hashlib.pbkdf2_hmac` (`100_000+` iterations + `secrets.token_bytes(16)` salt) and `hmac`-signed compact bearer tokens (`base64url(payload).base64url(sig)` with `sub`, `email`, `role`, `exp`).
- Configurable settings in `src/ragflow/config.py`:
  - `APP_DB_PATH=./data/app.db`
  - `AUTH_SECRET_KEY` (required non-empty default in dev with startup warning; configurable via `.env`)
  - `ACCESS_TOKEN_TTL_MINUTES=1440`
  - `CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000`
  - `RATE_LIMIT_REQUESTS_PER_MINUTE=60`
  - `SERVE_FRONTEND_DIST=true` (mounts `frontend/out` when built)
- **CLI compatibility:** `ragflow ingest` / `ragflow query` remain local single-operator CLI commands (`allowed_doc_ids=None`) with zero login friction.

---

### 3.4 Document Deletion (`DELETE /documents/{doc_id}`)

1. Verify `doc_id` exists in SQLite `documents` (`404` if missing).
2. Enforce authorization: `doc.owner_id == current_user.id or current_user.role == "admin"` (`403` otherwise).
3. Inside `RagRuntime._rw_lock.write_lock()`:
   - Snapshot pre-existing BM25 chunks for `doc_id`.
   - Call `vector_store.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])`.
   - Call `sparse_retriever.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])` and `sparse_retriever.save()`.
   - If Qdrant deleted chunks and BM25 fails, mark `RagRuntime` as `degraded` (`_degraded_doc_ids.add(doc_id)`), matching Phase 04's recovery contract.
   - Delete row from SQLite `documents` (and clean staged file if any).

---

### 3.5 HTTP Cross-Cutting Middleware & Protection

1. **`CORSMiddleware`:** Allows Next.js dev origin(s) configured via `CORS_ORIGINS` (`http://localhost:3000`, `http://127.0.0.1:3000`).
2. **Request Correlation (`X-Request-ID`):** Generates or echoes `X-Request-ID`, attaches it to response headers and Loguru structured logs (`method`, `path`, `status`, `latency_ms`, `user_id`).
3. **Unified JSON Error Handler:** Consistent error payload across `400`, `401`, `403`, `404`, `413`, `429`, `500`, `503`:
   ```json
   {
     "error": {
       "code": "forbidden",
       "message": "Only the owner or an admin can delete this shared document.",
       "request_id": "req_8f3a..."
     }
   }
   ```
4. **In-Memory Rate Limiter:** Thread-safe sliding window per IP/user (`RATE_LIMIT_REQUESTS_PER_MINUTE`) protecting `/auth/*`, `/ingest`, and `/query` (`HTTP 429` + `Retry-After` header).

---

## 4. API Endpoint Contracts

| Group | Method & Path | Auth | Behavior |
|---|---|---|---|
| **Auth** | `POST /auth/register` | Public | Register user (`email`, `password`), return `{user, access_token, token_type}`. |
| | `POST /auth/login` | Public | Verify password, return `{user, access_token, token_type}`. |
| | `GET /auth/me` | Bearer | Return `{id, email, role, created_at}`. |
| **System** | `GET /health` | Public | Liveness probe (`{"status": "ok"}`). |
| | `GET /ready` | Public | Readiness (`200` `ready`/`degraded` or `503`). |
| | `GET /info` | Bearer | Models, provider, index counts, parity status. |
| **Docs** | `GET /documents` | Bearer | List user's `private` docs + all `shared` docs (optional `?visibility=shared\|private`). |
| | `POST /ingest` | Bearer | Multipart `file` + form field `visibility` (`private` default or `shared`), enforces ownership on overwrite. |
| | `DELETE /documents/{doc_id}` | Bearer | Owner/admin check → purge Qdrant + BM25 + SQLite. |
| **Chat** | `GET /conversations` | Bearer | List current user's conversations (`updated_at DESC`). |
| | `GET /conversations/{id}` | Bearer | Load conversation messages (`403`/`404` if not owner). |
| | `DELETE /conversations/{id}` | Bearer | Delete conversation & cascaded messages. |
| **Query** | `POST /query` | Bearer | Body: `{question, conversation_id?, scope? ("all"\|"shared"\|"private")}`. Computes `allowed_doc_ids`, runs `RagRuntime.query()`, persists user+assistant messages, returns `RAGResponse` + `conversation_id` + `message_id`. |

---

## 5. Frontend Architecture (`frontend/` — Next.js App Router + TypeScript)

Next.js App Router application under `frontend/` (configured with `output: "export"` into `frontend/out/` for single-origin FastAPI serving, and `NEXT_PUBLIC_API_BASE_URL` for `next dev` on port `3000`) communicating via a typed API client (`frontend/src/lib/api.ts`):

1. **Auth Routes (`/login`, `/register`):** Form validation, token storage (`localStorage`), auto-logout on `401`.
2. **App Shell & Navigation:** Top navigation (`/` Chat, `/documents`, `/system`), user pill (`email`, logout), and live `/ready` banner (displays amber warning with reason when `status === "degraded"`).
3. **Chat Workspace (`/` — `app/page.tsx`):**
   - **Left sidebar:** New Chat button, saved conversation list (selected via URL query/client state for clean static export), delete thread action.
   - **Scope selector:** Query `All Accessible Docs`, `Shared Only`, or `My Private Docs`.
   - **Answer rendering:** Clear badge for **Grounded** vs. **Evidence Gate Refused**, clickable `[Source • Page]` citations, expandable **Context & Scores Drawer** (`context_used`, `retrieval_scores`), and latency/token telemetry footer.
4. **Documents Console (`/documents` — `app/documents/page.tsx`):**
   - Upload card with `Shared` / `Private` toggle, drag-and-drop file picker, extension/size feedback, and `skipped_unchanged` status.
   - Filterable table (`All` / `Shared` / `Private`) showing filename, owner badge, visibility pill, size, chunk count, updated timestamp, parity warning (if mismatched), and **Delete** button (disabled/hidden for non-owned shared docs unless `admin`).
5. **System Diagnostics (`/system` — `app/system/page.tsx`):** Live cards for `/info` & `/ready` (active embedding/reranker/LLM models, `execution_provider`, Qdrant vs. BM25 chunk counts, `mismatched_docs`).

---

## 6. Phased Implementation Plan (5 Stages)

### Stage 1 — SQLite Database & Authentication (Backend Core)
- **Deliverables:** `src/ragflow/storage/app_db.py`, `src/ragflow/auth.py`, config additions in `src/ragflow/config.py` and `.env.example`, `/auth/register`, `/auth/login`, `/auth/me`.
- **Tests:** Unit tests for SQLite schema/cascade, PBKDF2 hashing, token expiry/tamper rejection, and auth endpoints.

### Stage 2 — Middleware, Rate Limiter, Scoped Docs & Deletion
- **Deliverables:** `CORSMiddleware`, `X-Request-ID` logging middleware, unified JSON error envelope, in-memory rate limiter, `allowed_doc_ids` support in `QdrantLocalStore` / `BM25Retriever` / `HybridRetrievalEngine`, `RagRuntime.ingest_uploaded_file(..., owner_id, visibility)`, `RagRuntime.delete_document(...)`, `DELETE /documents/{doc_id}`.
- **Tests:** Cross-user private doc isolation (`top_k` non-leakage), shared vs. private upload collision prevention, ownership `403` on delete, compensating recovery during delete failure, rate limit `HTTP 429`.

### Stage 3 — Persistent Conversations & Scoped `POST /query`
- **Deliverables:** `/conversations` (`GET`, `GET /{id}`, `DELETE /{id}`) and updated `POST /query` supporting `conversation_id`, `scope` (`all`/`shared`/`private`), and full SQLite turn persistence; updated Phase 04 integration tests cleanly covering authenticated & unauthenticated boundaries.
- **Tests:** End-to-end `TestClient` suite (register → upload shared + private docs → query per scope → reload `/conversations/{id}` → delete doc → verify deleted doc no longer retrieved).

### Stage 4 — Next.js + TypeScript Frontend
- **Deliverables:** `frontend/` project (`Next.js` App Router, `TypeScript`, static `output: "export"`), typed API client (`src/lib/api.ts`), `/login` & `/register` routes, Chat Workspace (`/`), Documents Console (`/documents`), System Diagnostics (`/system`).
- **Tests:** `npx tsc --noEmit` and `npm run build` (generating `frontend/out/`) pass with zero errors.

### Stage 5 — Static Serving Integration, Full Verification & Docs
- **Deliverables:** Optional static mounting of Next.js `frontend/out` inside `api.py` (when `SERVE_FRONTEND_DIST=true` and `frontend/out` exists so `ragflow serve` serves both API + UI on one origin), update `plan/read.md`.
- **Verification:** `ruff`, full backend `pytest` suites, `test_benchmark_v3.py` (unchanged quality/latency gates), `npm run build`, and live browser smoke test.

---

## 7. Remaining Boundaries (Honest Scope)
- **Single-process deployment (`workers=1`):** Shared SQLite + Qdrant Local + BM25 stay single-node; moving to multiple workers requires Qdrant Server + Postgres + shared sparse index (documented in `plan/phase-04-thin-api-cli.md`).
- **Sync ingestion (`POST /ingest`):** Suitable up to `MAX_FILE_SIZE_MB=10`; larger batch uploads would warrant background `202 Accepted` workers later.
