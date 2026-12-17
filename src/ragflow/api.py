"""Thin FastAPI adapter exposing RagRuntime over HTTP."""
from __future__ import annotations

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from ragflow.config import Settings, settings as default_settings
from ragflow.core.models import RAGResponse
from ragflow.runtime import RagRuntime, RuntimeClosedError, create_runtime
from ragflow.services.security.validator import SecurityError

_UPLOAD_CHUNK_BYTES = 65536


class QueryRequest(BaseModel):
    """HTTP payload for grounded RAG queries."""

    question: str = Field(..., min_length=1, description="User question to answer.")


class IngestResponse(BaseModel):
    """HTTP response describing document ingestion outcome."""

    file_name: str
    doc_id: str
    checksum: str
    chunks_indexed: int
    skipped_unchanged: bool = False


class DocumentSummary(BaseModel):
    """Summary entry for an indexed document."""

    doc_id: str
    file_name: str
    checksum: str
    chunk_count: int


class DocumentListResponse(BaseModel):
    """Collection of documents currently stored in the shared index."""

    documents: List[DocumentSummary]
    total_documents: int


def _get_ready_runtime(request: Request) -> RagRuntime:
    runtime: Optional[RagRuntime] = getattr(request.app.state, "runtime", None)
    if runtime is None or not runtime.is_ready:
        raise HTTPException(status_code=503, detail="RagRuntime is not ready.")
    return runtime


def _sanitize_upload_filename(raw_filename: Optional[str]) -> str:
    """Validate and normalize client upload filenames against traversal attacks."""
    if not raw_filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a non-empty filename.")

    cleaned = raw_filename.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise HTTPException(status_code=400, detail="Uploaded file must have a valid filename.")

    if "/" in cleaned or "\\" in cleaned or ".." in Path(cleaned).parts:
        raise HTTPException(status_code=400, detail="Path traversal characters are not allowed in filename.")

    safe_name = Path(cleaned).name
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid upload filename.")
    return safe_name


def create_app(
    runtime_factory: Optional[Callable[[], RagRuntime]] = None,
    app_settings: Optional[Settings] = None,
) -> FastAPI:
    """Create FastAPI application backed by a single lifespan-managed RagRuntime."""
    cfg = app_settings or default_settings

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        factory = runtime_factory or (lambda: create_runtime(cfg))
        runtime = factory()
        application.state.runtime = runtime
        try:
            yield
        finally:
            runtime.close()
            application.state.runtime = None

    application = FastAPI(
        title="ragFlow API",
        version="0.1.0",
        description="Thin HTTP interface over the ragFlow hybrid RAG engine.",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health() -> Dict[str, str]:
        """Basic application liveness probe."""
        return {"status": "ok"}

    @application.get("/ready")
    def ready(request: Request) -> Dict[str, Any]:
        """Verify shared runtime initialization, readiness, and degraded-index visibility."""
        runtime = _get_ready_runtime(request)
        if runtime.is_degraded:
            return {"status": "degraded", "reason": runtime._degraded_reason}
        return {"status": "ready"}

    @application.get("/info")
    def info(request: Request) -> Dict[str, Any]:
        """Return active model, provider, configuration, and chunk count."""
        runtime = _get_ready_runtime(request)
        try:
            return runtime.info()
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/documents", response_model=DocumentListResponse)
    def list_documents(request: Request) -> DocumentListResponse:
        """List currently indexed documents with IDs, filenames, checksums, and chunk counts."""
        runtime = _get_ready_runtime(request)
        try:
            docs = [DocumentSummary(**d) for d in runtime.list_documents()]
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return DocumentListResponse(documents=docs, total_documents=len(docs))

    @application.post("/ingest", response_model=IngestResponse)
    def ingest(request: Request, file: UploadFile = File(...)) -> IngestResponse:
        """Stream, validate, and ingest an uploaded document into Qdrant + BM25."""
        runtime = _get_ready_runtime(request)
        safe_name = _sanitize_upload_filename(file.filename)
        ext = Path(safe_name).suffix.lower()

        allowed_exts = set(runtime.settings.allowed_extensions_list)
        if ext not in allowed_exts:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_exts)}",
            )

        max_bytes = runtime.settings.MAX_FILE_SIZE_MB * 1024 * 1024
        runtime.upload_dir.mkdir(parents=True, exist_ok=True)
        staged_path: Optional[Path] = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=runtime.upload_dir,
                prefix="upload_",
                suffix=ext,
                delete=False,
            ) as tmp_f:
                staged_path = Path(tmp_f.name)
                total_bytes = 0
                while True:
                    chunk = file.file.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"Uploaded file exceeds maximum limit of "
                                f"{runtime.settings.MAX_FILE_SIZE_MB}MB."
                            ),
                        )
                    tmp_f.write(chunk)

            outcome = runtime.ingest_uploaded_file(staged_path, safe_name)
            return IngestResponse(
                file_name=outcome.file_name,
                doc_id=outcome.doc_id,
                checksum=outcome.checksum,
                chunks_indexed=outcome.chunks_indexed,
                skipped_unchanged=outcome.skipped_unchanged,
            )
        except HTTPException:
            raise
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (SecurityError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            try:
                file.file.close()
            except Exception:
                pass
            if staged_path is not None and staged_path.exists():
                try:
                    staged_path.unlink()
                except OSError:
                    pass

    @application.post("/query", response_model=RAGResponse)
    def query(request: Request, payload: QueryRequest) -> RAGResponse:
        """Execute hybrid retrieval, reranking, evidence gating, and grounded generation."""
        runtime = _get_ready_runtime(request)
        cleaned_question = payload.question.strip()
        if not cleaned_question:
            raise HTTPException(status_code=400, detail="Question must not be empty.")
        try:
            return runtime.query(cleaned_question)
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return application


app = create_app()
