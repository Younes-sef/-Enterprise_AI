"""FastAPI backend exposing Auth, Shared/Private Documents, Persistent Conversations, and Hybrid RAG."""
from __future__ import annotations

import hmac
import json
import re
import secrets
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel, Field

from ragflow.auth import (
    InvalidTokenError,
    TokenManager,
    hash_password,
    resolve_auth_secret,
    verify_password,
)
from ragflow.config import Settings, settings as default_settings
from ragflow.core.models import ChunkMetadata, RAGResponse, TokenTelemetry
from ragflow.metrics import MetricsRegistry
from ragflow.middleware import (
    SlidingWindowRateLimiter,
    install_middleware_and_handlers,
    resolve_client_ip,
)
from ragflow.runtime import (
    DocumentForbiddenError,
    DocumentNotFoundError,
    EmptyDocumentError,
    RagRuntime,
    RuntimeClosedError,
    create_runtime,
    is_overview_query,
)
from ragflow.services.security.scope import AccessScope, normalize_doc_ids
from ragflow.services.security.validator import SecurityError
from ragflow.storage.app_db import (
    AppDatabase,
    DocumentRecord,
    DuplicateEmailError,
    IngestionJobRecord,
    MessageRecord,
    UserRecord,
)

_UPLOAD_CHUNK_BYTES = 65536
_bearer_scheme = HTTPBearer(auto_error=False)


# =============================================================================
# Request / Response Schemas
# =============================================================================


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class UserProfile(BaseModel):
    id: str
    email: str
    role: str
    created_at: str


class AdminUserSummary(BaseModel):
    id: str
    email: str
    role: str
    token_version: int
    created_at: str


class AdminUserListResponse(BaseModel):
    users: List[AdminUserSummary]
    total_users: int


class AuthResponse(BaseModel):
    user: UserProfile
    access_token: str
    token_type: str = "bearer"


class QueryRequest(BaseModel):
    """HTTP payload for scoped, conversation-aware grounded RAG queries."""

    question: str = Field(..., min_length=1, description="User question to answer.")
    conversation_id: Optional[str] = Field(None, description="Existing conversation UUID to continue.")
    scope: Literal["all", "shared", "private"] = Field(
        "all",
        description="Document visibility scope for retrieval.",
    )
    doc_ids: Optional[List[str]] = Field(
        None,
        description="Optional list of accessible document IDs to restrict retrieval to.",
    )


class ScopedRAGResponse(RAGResponse):
    """RAGResponse enriched with persistent conversation and message IDs."""

    conversation_id: str
    user_message_id: str
    assistant_message_id: str
    scope: str = "all"
    rewritten_query: Optional[str] = None


class IngestResponse(BaseModel):
    file_name: str
    doc_id: str
    checksum: str
    chunks_indexed: int
    skipped_unchanged: bool = False
    visibility: str = "private"
    owner_id: str


class DocumentSummary(BaseModel):
    doc_id: str
    file_name: str
    checksum: str
    chunk_count: int
    visibility: str = "shared"
    owner_id: Optional[str] = None
    owner_email: Optional[str] = None
    file_size_bytes: int = 0
    status: str = "ready"
    in_sync: bool = True
    has_source_file: bool = False
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: List[DocumentSummary]
    total_documents: int


class JobSummary(BaseModel):
    job_id: str
    doc_id: str
    file_name: str
    visibility: str
    status: str
    chunks_indexed: int = 0
    skipped_unchanged: bool = False
    error_message: Optional[str] = None
    created_at: str
    updated_at: str


class JobListResponse(BaseModel):
    jobs: List[JobSummary]
    total_jobs: int


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    conversations: List[ConversationSummary]
    total_conversations: int


class MessageItem(BaseModel):
    id: str
    role: str
    content: str
    rewritten_query: Optional[str] = None
    evidence_found: Optional[bool] = None
    citations: List[ChunkMetadata] = Field(default_factory=list)
    context_used: List[str] = Field(default_factory=list)
    retrieval_scores: List[float] = Field(default_factory=list)
    telemetry: Optional[TokenTelemetry] = None
    created_at: str


class ConversationDetailResponse(BaseModel):
    conversation: ConversationSummary
    messages: List[MessageItem]


# =============================================================================
# Internal Helpers & Auth Dependencies
# =============================================================================


def _get_ready_runtime(request: Request) -> RagRuntime:
    runtime: Optional[RagRuntime] = getattr(request.app.state, "runtime", None)
    if runtime is None or not runtime.is_ready:
        raise HTTPException(status_code=503, detail="RagRuntime is not ready.")
    return runtime


def _get_db(runtime: RagRuntime) -> AppDatabase:
    if runtime.app_db is None:
        raise HTTPException(status_code=503, detail="Application database is not initialized.")
    return runtime.app_db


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


def _enforce_rate_limit(
    request: Request,
    bucket_prefix: str,
    subject: Optional[str] = None,
    limiter_attr: str = "rate_limiter",
) -> None:
    limiter: Optional[SlidingWindowRateLimiter] = getattr(request.app.state, limiter_attr, None)
    if limiter is None and limiter_attr != "rate_limiter":
        limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    runtime: Optional[RagRuntime] = getattr(request.app.state, "runtime", None)
    cfg = runtime.settings if runtime is not None else default_settings
    client_host = resolve_client_ip(request, cfg)
    key = f"{bucket_prefix}:{subject or client_host}"
    allowed, retry_after = limiter.check(key)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )


def _set_auth_cookies(response: Response, token: str, cfg: Settings) -> None:
    secure = (
        bool(cfg.COOKIE_SECURE)
        if cfg.COOKIE_SECURE is not None
        else (cfg.ENVIRONMENT.lower() == "production")
    )
    max_age = max(60, int(cfg.ACCESS_TOKEN_TTL_MINUTES) * 60)
    response.set_cookie(
        key=cfg.AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=secure,
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=cfg.CSRF_COOKIE_NAME,
        value=secrets.token_urlsafe(24),
        httponly=False,
        samesite="lax",
        secure=secure,
        max_age=max_age,
        path="/",
    )


def _clear_auth_cookies(response: Response, cfg: Settings) -> None:
    response.delete_cookie(key=cfg.AUTH_COOKIE_NAME, path="/")
    response.delete_cookie(key=cfg.CSRF_COOKIE_NAME, path="/")


def _get_current_user(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> UserRecord:
    runtime = _get_ready_runtime(request)
    cfg = runtime.settings
    db = _get_db(runtime)

    auth_via_cookie = False
    token_str: Optional[str] = None
    if creds is not None and creds.scheme.lower() == "bearer":
        token_str = creds.credentials
    else:
        cookie_tok = request.cookies.get(cfg.AUTH_COOKIE_NAME)
        if cookie_tok:
            token_str = cookie_tok
            auth_via_cookie = True

    if not token_str:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if auth_via_cookie and request.method.upper() not in {"GET", "HEAD", "OPTIONS"}:
        csrf_cookie = request.cookies.get(cfg.CSRF_COOKIE_NAME, "")
        csrf_header = request.headers.get("X-CSRF-Token", "")
        if not csrf_cookie or not csrf_header or not hmac.compare_digest(csrf_cookie, csrf_header):
            raise HTTPException(
                status_code=403,
                detail="Invalid or missing CSRF token.",
            )

    token_mgr: TokenManager = request.app.state.token_manager
    try:
        claims = token_mgr.verify_access_token(token_str)
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = db.get_user_by_id(claims.sub)
    if user is None or user.token_version != claims.ver:
        raise HTTPException(
            status_code=401,
            detail="Session expired or revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def _require_admin(current_user: UserRecord = Depends(_get_current_user)) -> UserRecord:
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin privileges required.")
    return current_user


_FOLLOWUP_PRONOUN_OR_CUE_RE = re.compile(
    r"\b("
    r"it|its|itself|they|them|their|theirs|that|those|he|she|him|her|his|hers|such|"
    r"il|elle|ils|elles|cela|ceci|celui|celle|ceux|celles|leur|leurs|"
    r"more|also|another|else|same|previous|above|earlier|former|latter|elaborate|"
    r"continue|why|aussi|encore|pourquoi|précédent|suivant|davantage|plus"
    r")\b",
    re.IGNORECASE,
)
_FOLLOWUP_LEADING_CONJ_RE = re.compile(
    r"^\s*(?:and|or|but|so|then|yet|what about|how about|et|ou|mais|donc|alors)\b",
    re.IGNORECASE,
)
_DOC_DEMO_RE = re.compile(
    r"\b(?:this|these)\s+(?:document|documents|doc|docs|file|files|pdf|pdfs|page|section|table|spec)\b",
    re.IGNORECASE,
)
_BARE_DEMONSTRATIVE_RE = re.compile(r"\b(?:this|these)\b", re.IGNORECASE)
_FOLLOWUP_DIRECTIVE_RE = re.compile(
    r"\b("
    r"no|nope|translate|rephrase|simplify|shorter|longer|concise|english|french|"
    r"anglais|fran[cç]ais|spanish|arabic|in\s+english|in\s+french|en\s+fran[cç]ais|"
    r"en\s+anglais"
    r")\b",
    re.IGNORECASE,
)


def _filter_grounded_history(history: List[MessageRecord]) -> List[MessageRecord]:
    """Drop refused Q&A pairs so negative/no-evidence turns do not pollute rewrites."""
    kept: List[MessageRecord] = []
    for msg in history:
        if msg.role == "assistant" and msg.evidence_found is False:
            if kept and kept[-1].role == "user":
                kept.pop()
            continue
        kept.append(msg)
    return kept


def _needs_followup_contextualization(question: str) -> bool:
    """Return True only when a query appears context-dependent rather than standalone."""
    if is_overview_query(question):
        return False
    if _FOLLOWUP_LEADING_CONJ_RE.search(question):
        return True
    if _FOLLOWUP_PRONOUN_OR_CUE_RE.search(question):
        return True
    stripped_doc_refs = _DOC_DEMO_RE.sub("", question)
    if _BARE_DEMONSTRATIVE_RE.search(stripped_doc_refs):
        return True
    if _FOLLOWUP_DIRECTIVE_RE.search(question):
        return True
    words = question.strip().split()
    return len(words) <= 4 and "?" not in question


def _map_llm_exception(exc: Exception) -> HTTPException:
    """Translate upstream LLM/network errors into semantic 502/503/504 HTTP responses."""
    msg = str(exc).upper()
    if (
        isinstance(exc, TimeoutError)
        or "DEADLINE_EXCEEDED" in msg
        or "TIMEOUT" in msg
        or "TIMED OUT" in msg
    ):
        return HTTPException(
            status_code=504,
            detail="Upstream LLM request timed out. Please retry.",
        )
    if (
        "503" in msg
        or "UNAVAILABLE" in msg
        or "429" in msg
        or "RESOURCE_EXHAUSTED" in msg
        or "RATE LIMIT" in msg
    ):
        return HTTPException(
            status_code=503,
            detail="Upstream LLM service is temporarily unavailable or rate-limited.",
        )
    return HTTPException(
        status_code=502,
        detail="Upstream LLM provider error.",
    )


def _is_upstream_llm_error(exc: Exception) -> bool:
    """Identify external LLM/HTTP transport exceptions rather than internal bugs."""
    mod = type(exc).__module__ or ""
    if mod.startswith(("google.genai", "httpx", "httpcore")):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).upper()
    upstream_markers = (
        "DEADLINE_EXCEEDED",
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
        "INVALID_ARGUMENT",
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "UPSTREAM",
    )
    return any(marker in msg for marker in upstream_markers)


def _format_sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _to_job_summary(rec: IngestionJobRecord) -> JobSummary:
    return JobSummary(
        job_id=rec.job_id,
        doc_id=rec.doc_id,
        file_name=rec.file_name,
        visibility=rec.visibility,
        status=rec.status,
        chunks_indexed=rec.chunks_indexed,
        skipped_unchanged=rec.skipped_unchanged,
        error_message=rec.error_message,
        created_at=rec.created_at,
        updated_at=rec.updated_at,
    )


def _to_document_summary(
    rec: DocumentRecord,
    mismatched_ids: set[str],
    runtime: Optional[RagRuntime] = None,
) -> DocumentSummary:
    has_source = (
        runtime._resolve_stored_source(rec.source_path) is not None
        if runtime is not None and rec.source_path
        else bool(rec.source_path)
    )
    return DocumentSummary(
        doc_id=rec.doc_id,
        file_name=rec.file_name,
        checksum=rec.checksum,
        chunk_count=rec.chunk_count,
        visibility=rec.visibility,
        owner_id=rec.owner_id,
        owner_email=rec.owner_email,
        file_size_bytes=rec.file_size_bytes,
        status=rec.status,
        in_sync=(rec.doc_id not in mismatched_ids and rec.status == "ready"),
        has_source_file=has_source,
        created_at=rec.created_at,
        updated_at=rec.updated_at,
    )


def _prepare_query_context(
    db: AppDatabase,
    runtime: RagRuntime,
    payload: QueryRequest,
    current_user: UserRecord,
) -> tuple[str, Optional[str], Optional[str], str, AccessScope]:
    """Validate question, check conversation ownership, and optionally rewrite follow-up."""
    cleaned_question = payload.question.strip()
    if not cleaned_question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    conv_id = payload.conversation_id
    history: List[MessageRecord] = []
    if conv_id is not None:
        conv = db.get_conversation(conv_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        if conv.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Access denied to this conversation.")
        history = db.list_messages(conv.id)

    rewritten = _contextualize_followup_query(runtime, cleaned_question, history)
    search_question = rewritten or cleaned_question
    scope = AccessScope(
        user_id=current_user.id,
        scope=payload.scope,
        doc_ids=normalize_doc_ids(payload.doc_ids),
    )
    return cleaned_question, conv_id, rewritten, search_question, scope


def _persist_query_turn(
    db: AppDatabase,
    *,
    conv_id: Optional[str],
    user_id: str,
    cleaned_question: str,
    rewritten: Optional[str],
    scope_name: Literal["all", "shared", "private"],
    rag_resp: RAGResponse,
) -> ScopedRAGResponse:
    """Create conversation if new and store the completed user/assistant turn in SQLite."""
    active_conv_id = conv_id
    if active_conv_id is None:
        conv = db.create_conversation(user_id, title=cleaned_question)
        active_conv_id = conv.id

    user_msg = db.add_message(
        conversation_id=active_conv_id,
        role="user",
        content=cleaned_question,
    )
    asst_msg = db.add_message(
        conversation_id=active_conv_id,
        role="assistant",
        content=rag_resp.answer,
        rewritten_query=rewritten,
        evidence_found=rag_resp.evidence_found,
        citations=[c.model_dump() for c in rag_resp.citations],
        context_used=rag_resp.context_used,
        retrieval_scores=rag_resp.retrieval_scores,
        telemetry=rag_resp.telemetry.model_dump(),
    )

    return ScopedRAGResponse(
        query=cleaned_question,
        answer=rag_resp.answer,
        citations=rag_resp.citations,
        context_used=rag_resp.context_used,
        retrieval_scores=rag_resp.retrieval_scores,
        telemetry=rag_resp.telemetry,
        evidence_found=rag_resp.evidence_found,
        conversation_id=active_conv_id,
        user_message_id=user_msg.id,
        assistant_message_id=asst_msg.id,
        scope=scope_name,
        rewritten_query=rewritten,
    )


def _contextualize_followup_query(
    runtime: RagRuntime,
    question: str,
    history: List[MessageRecord],
) -> Optional[str]:
    """Rewrite follow-up queries into standalone search queries using recent grounded turns."""
    if (
        not history
        or not runtime.settings.ENABLE_QUERY_REWRITING
        or runtime.settings.LLM_PROVIDER.lower() == "mock"
    ):
        return None

    grounded_history = _filter_grounded_history(history)
    if not grounded_history or not _needs_followup_contextualization(question):
        return None

    recent_turns = grounded_history[-4:]
    history_text = "\n".join(
        f"{'User' if m.role == 'user' else 'Assistant'}: {m.content[:400]}"
        for m in recent_turns
    )
    sys_prompt = (
        "Rewrite the follow-up user question into a concise standalone search query. "
        "Keep the exact language and ALL concrete topic terms of the Follow-up Question "
        "(even if earlier History turns used a different language). "
        "If the Follow-up Question is purely a language/format instruction or correction "
        "(for example 'no in english', 'translate that', 'shorter'), rewrite the prior "
        "topic from History as a clean standalone search query without meta-instructions. "
        "Use History strictly to resolve ambiguous pronouns or references. "
        "Return ONLY the standalone search query without answering it."
    )
    prompt = f"History:\n{history_text}\n\nFollow-up Question: {question}\nStandalone Question:"
    try:
        rewritten, _ = runtime.llm_client.generate(prompt=prompt, system_instruction=sys_prompt)
        cleaned = rewritten.strip()
        if cleaned and len(cleaned) <= 500:
            return cleaned
    except Exception:
        pass
    return None


def _user_profile(user: UserRecord) -> UserProfile:
    return UserProfile(
        id=user.id,
        email=user.email,
        role=user.role,
        created_at=user.created_at,
    )


# =============================================================================
# Application Factory
# =============================================================================


def create_app(
    runtime_factory: Optional[Callable[[], RagRuntime]] = None,
    app_settings: Optional[Settings] = None,
    frontend_dir: Optional[Path] = None,
) -> FastAPI:
    """Create FastAPI application backed by a single lifespan-managed RagRuntime and AppDatabase."""
    cfg = app_settings or default_settings

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        factory = runtime_factory or (lambda: create_runtime(cfg))
        runtime = factory()
        # Keep rate limiter & auth secret consistent with the active runtime's settings
        active_cfg = runtime.settings
        if runtime.app_db is None:
            runtime.app_db = AppDatabase(active_cfg.app_db_path)
        shared_metrics: Optional[MetricsRegistry] = getattr(application.state, "metrics", None)
        if shared_metrics is not None:
            runtime.metrics = shared_metrics
        else:
            application.state.metrics = runtime.metrics
        application.state.runtime = runtime
        application.state.token_manager = TokenManager(
            secret_key=resolve_auth_secret(active_cfg),
            default_ttl_minutes=active_cfg.ACCESS_TOKEN_TTL_MINUTES,
        )
        global_rpm = active_cfg.RATE_LIMIT_REQUESTS_PER_MINUTE
        auth_rpm = (
            min(active_cfg.AUTH_RATE_LIMIT_PER_MINUTE, global_rpm)
            if global_rpm > 0
            else active_cfg.AUTH_RATE_LIMIT_PER_MINUTE
        )
        ingest_rpm = (
            min(active_cfg.INGEST_RATE_LIMIT_PER_MINUTE, global_rpm)
            if global_rpm > 0
            else active_cfg.INGEST_RATE_LIMIT_PER_MINUTE
        )
        application.state.rate_limiter = SlidingWindowRateLimiter(max_requests=global_rpm)
        application.state.auth_rate_limiter = SlidingWindowRateLimiter(max_requests=auth_rpm)
        application.state.ingest_rate_limiter = SlidingWindowRateLimiter(max_requests=ingest_rpm)
        try:
            yield
        finally:
            runtime.close()
            application.state.runtime = None

    application = FastAPI(
        title="ragFlow API",
        version="0.2.0",
        description="Full-stack hybrid RAG backend with auth, shared/private docs, and persistent conversations.",
        lifespan=lifespan,
    )
    install_middleware_and_handlers(application, cfg)

    # -------------------------------------------------------------------------
    # Health & Diagnostics
    # -------------------------------------------------------------------------

    @application.get("/health")
    @application.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    @application.get("/api/ready")
    def ready(request: Request) -> Dict[str, Any]:
        runtime = _get_ready_runtime(request)
        if runtime.settings.VECTOR_STORE_MODE.strip().lower() == "remote":
            ping_fn = getattr(runtime.vector_store, "ping", None)
            if callable(ping_fn) and not ping_fn():
                raise HTTPException(status_code=503, detail="Remote vector store is unreachable.")
        if runtime.is_degraded:
            return {"status": "degraded", "reason": runtime._degraded_reason}
        return {"status": "ready"}

    @application.get("/api/info")
    def info(
        request: Request,
        _user: UserRecord = Depends(_get_current_user),
    ) -> Dict[str, Any]:
        runtime = _get_ready_runtime(request)
        try:
            return runtime.info()
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/api/metrics")
    def metrics_json(
        request: Request,
        _user: UserRecord = Depends(_get_current_user),
    ) -> Dict[str, Any]:
        runtime = _get_ready_runtime(request)
        registry: MetricsRegistry = getattr(request.app.state, "metrics", runtime.metrics)
        indexed = sum(runtime._get_sparse_doc_counts().values())
        return registry.snapshot(degraded=runtime.is_degraded, indexed_chunks=indexed)

    @application.get("/metrics")
    def metrics_prometheus(
        request: Request,
        creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    ) -> Response:
        runtime = _get_ready_runtime(request)
        if not runtime.settings.METRICS_PUBLIC:
            _get_current_user(request, creds)
        registry: MetricsRegistry = getattr(request.app.state, "metrics", runtime.metrics)
        indexed = sum(runtime._get_sparse_doc_counts().values())
        text = registry.to_prometheus(degraded=runtime.is_degraded, indexed_chunks=indexed)
        return Response(content=text, media_type="text/plain; version=0.0.4; charset=utf-8")

    # -------------------------------------------------------------------------
    # Auth Endpoints
    # -------------------------------------------------------------------------

    @application.post("/api/auth/register", response_model=AuthResponse, status_code=201)
    def register(
        request: Request,
        response: Response,
        payload: RegisterRequest,
    ) -> AuthResponse:
        _enforce_rate_limit(request, "auth_register", limiter_attr="auth_rate_limiter")
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        if "@" not in payload.email:
            raise HTTPException(status_code=400, detail="Valid email address is required.")

        try:
            pw_hash = hash_password(payload.password)
            user = db.create_user(payload.email, pw_hash)
        except DuplicateEmailError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        token_mgr: TokenManager = request.app.state.token_manager
        token = token_mgr.create_access_token(
            user_id=user.id,
            email=user.email,
            role=user.role,
            token_version=user.token_version,
        )
        _set_auth_cookies(response, token, runtime.settings)
        logger.info(f"Audit: user registered user_id={user.id} role={user.role}")
        return AuthResponse(user=_user_profile(user), access_token=token)

    @application.post("/api/auth/login", response_model=AuthResponse)
    def login(
        request: Request,
        response: Response,
        payload: LoginRequest,
    ) -> AuthResponse:
        _enforce_rate_limit(request, "auth_login", limiter_attr="auth_rate_limiter")
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        metrics: MetricsRegistry = getattr(request.app.state, "metrics", runtime.metrics)
        user = db.get_user_by_email(payload.email)
        if user is None or not verify_password(payload.password, user.password_hash):
            metrics.inc("auth_logins_failed_total")
            logger.warning(f"Audit: failed login attempt email={payload.email.strip().lower()}")
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        metrics.inc("auth_logins_success_total")
        token_mgr: TokenManager = request.app.state.token_manager
        token = token_mgr.create_access_token(
            user_id=user.id,
            email=user.email,
            role=user.role,
            token_version=user.token_version,
        )
        _set_auth_cookies(response, token, runtime.settings)
        logger.info(f"Audit: user logged in user_id={user.id}")
        return AuthResponse(user=_user_profile(user), access_token=token)

    @application.post("/api/auth/logout")
    def logout(
        request: Request,
        response: Response,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> Dict[str, str]:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        db.increment_token_version(current_user.id)
        _clear_auth_cookies(response, runtime.settings)
        logger.info(f"Audit: user logged out user_id={current_user.id}")
        return {"status": "logged_out"}

    @application.get("/api/auth/me", response_model=UserProfile)
    def auth_me(current_user: UserRecord = Depends(_get_current_user)) -> UserProfile:
        return _user_profile(current_user)

    @application.get("/api/admin/users", response_model=AdminUserListResponse)
    def admin_list_users(
        request: Request,
        _admin: UserRecord = Depends(_require_admin),
    ) -> AdminUserListResponse:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        users = [
            AdminUserSummary(
                id=u.id,
                email=u.email,
                role=u.role,
                token_version=u.token_version,
                created_at=u.created_at,
            )
            for u in db.list_users()
        ]
        return AdminUserListResponse(users=users, total_users=len(users))

    @application.post("/api/admin/users/{user_id}/revoke")
    def admin_revoke_user_sessions(
        request: Request,
        user_id: str,
        admin: UserRecord = Depends(_require_admin),
    ) -> Dict[str, Any]:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        target = db.get_user_by_id(user_id)
        if target is None:
            raise HTTPException(status_code=404, detail="User not found.")
        new_ver = db.increment_token_version(user_id)
        logger.warning(
            f"Audit: admin={admin.id} revoked sessions for target_user={user_id} new_token_version={new_ver}"
        )
        return {"status": "revoked", "user_id": user_id, "token_version": new_ver}

    # -------------------------------------------------------------------------
    # Documents CRUD Endpoints
    # -------------------------------------------------------------------------

    @application.get("/api/documents", response_model=DocumentListResponse)
    def list_documents(
        request: Request,
        visibility: Optional[Literal["shared", "private"]] = Query(None),
        verify_parity: bool = Query(False),
        current_user: UserRecord = Depends(_get_current_user),
    ) -> DocumentListResponse:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        try:
            with runtime._rw_lock.read_lock():
                runtime._ensure_open()
                if verify_parity:
                    parity = runtime.check_index_parity()
                    mismatched_ids = {m["doc_id"] for m in parity.get("mismatched_docs", [])}
                else:
                    mismatched_ids = set(runtime._degraded_doc_ids)
                records = db.list_accessible_documents(current_user.id, visibility=visibility)
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        docs = [_to_document_summary(rec, mismatched_ids, runtime) for rec in records]
        return DocumentListResponse(documents=docs, total_documents=len(docs))

    @application.get("/api/documents/{doc_id}", response_model=DocumentSummary)
    def get_document(
        request: Request,
        doc_id: str,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> DocumentSummary:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        try:
            with runtime._rw_lock.read_lock():
                runtime._ensure_open()
                rec = db.get_document(doc_id)
                if rec is None:
                    raise HTTPException(status_code=404, detail="Document not found.")
                if (
                    rec.visibility == "private"
                    and rec.owner_id != current_user.id
                    and current_user.role != "admin"
                ):
                    raise HTTPException(status_code=403, detail="Access denied to this document.")
                in_sync = runtime.is_document_in_sync(doc_id, expected_chunks=rec.chunk_count)
                mismatched_ids = set() if in_sync else {doc_id}
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return _to_document_summary(rec, mismatched_ids, runtime)

    @application.get("/api/documents/{doc_id}/download")
    def download_document(
        request: Request,
        doc_id: str,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> FileResponse:
        runtime = _get_ready_runtime(request)
        try:
            rec, resolved_path = runtime.resolve_retained_source_path(
                doc_id,
                actor_id=current_user.id,
                actor_role=current_user.role,
            )
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except DocumentForbiddenError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (DocumentNotFoundError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(
            path=str(resolved_path),
            filename=rec.file_name,
            media_type="application/octet-stream",
        )

    @application.post("/api/documents/{doc_id}/reindex", response_model=IngestResponse)
    def reindex_document(
        request: Request,
        doc_id: str,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> IngestResponse:
        _enforce_rate_limit(
            request,
            "ingest",
            subject=current_user.id,
            limiter_attr="ingest_rate_limiter",
        )
        runtime = _get_ready_runtime(request)
        try:
            outcome = runtime.reindex_document(
                doc_id,
                actor_id=current_user.id,
                actor_role=current_user.role,
            )
            db = _get_db(runtime)
            rec = db.get_document(doc_id)
            vis = rec.visibility if rec is not None else "private"
            owner = rec.owner_id if rec is not None else current_user.id
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except DocumentForbiddenError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (DocumentNotFoundError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except EmptyDocumentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return IngestResponse(
            file_name=outcome.file_name,
            doc_id=outcome.doc_id,
            checksum=outcome.checksum,
            chunks_indexed=outcome.chunks_indexed,
            skipped_unchanged=False,
            visibility=vis,
            owner_id=owner,
        )

    @application.post("/api/ingest", response_model=None)
    def ingest(
        request: Request,
        file: UploadFile = File(...),
        visibility: Literal["private", "shared"] = Form("private"),
        async_mode: Optional[bool] = Query(None, alias="async"),
        current_user: UserRecord = Depends(_get_current_user),
    ) -> Any:
        _enforce_rate_limit(
            request,
            "ingest",
            subject=current_user.id,
            limiter_attr="ingest_rate_limiter",
        )
        runtime = _get_ready_runtime(request)
        use_async = (
            bool(async_mode)
            if async_mode is not None
            else bool(getattr(runtime.settings, "INGEST_ASYNC_BY_DEFAULT", False))
        )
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

            if use_async:
                job = runtime.submit_upload_job(
                    staged_path,
                    safe_name,
                    owner_id=current_user.id,
                    visibility=visibility,
                    actor_role=current_user.role,
                )
                return JSONResponse(status_code=202, content=_to_job_summary(job).model_dump())

            outcome = runtime.ingest_uploaded_file(
                staged_path,
                safe_name,
                owner_id=current_user.id,
                visibility=visibility,
                actor_role=current_user.role,
            )
            return IngestResponse(
                file_name=outcome.file_name,
                doc_id=outcome.doc_id,
                checksum=outcome.checksum,
                chunks_indexed=outcome.chunks_indexed,
                skipped_unchanged=outcome.skipped_unchanged,
                visibility=visibility,
                owner_id=current_user.id,
            )
        except HTTPException:
            raise
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except DocumentForbiddenError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except EmptyDocumentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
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

    @application.delete("/api/documents/{doc_id}")
    def delete_document(
        request: Request,
        doc_id: str,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> Dict[str, Any]:
        runtime = _get_ready_runtime(request)
        try:
            runtime.delete_document(
                doc_id,
                actor_id=current_user.id,
                actor_role=current_user.role,
            )
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DocumentForbiddenError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"status": "deleted", "doc_id": doc_id}

    @application.get("/api/jobs", response_model=JobListResponse)
    def list_jobs(
        request: Request,
        limit: int = Query(50, ge=1, le=200),
        current_user: UserRecord = Depends(_get_current_user),
    ) -> JobListResponse:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        jobs = [_to_job_summary(j) for j in db.list_ingestion_jobs(current_user.id, limit=limit)]
        return JobListResponse(jobs=jobs, total_jobs=len(jobs))

    @application.get("/api/jobs/{job_id}", response_model=JobSummary)
    def get_job(
        request: Request,
        job_id: str,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> JobSummary:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        job = db.get_ingestion_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ingestion job not found.")
        if job.owner_id != current_user.id and current_user.role != "admin":
            raise HTTPException(status_code=403, detail="Access denied to this ingestion job.")
        return _to_job_summary(job)

    # -------------------------------------------------------------------------
    # Conversations & Scoped RAG Query
    # -------------------------------------------------------------------------

    @application.get("/api/conversations", response_model=ConversationListResponse)
    def list_conversations(
        request: Request,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> ConversationListResponse:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        convs = [
            ConversationSummary(
                id=c.id,
                title=c.title,
                created_at=c.created_at,
                updated_at=c.updated_at,
            )
            for c in db.list_conversations(current_user.id)
        ]
        return ConversationListResponse(conversations=convs, total_conversations=len(convs))

    @application.get("/api/conversations/{conversation_id}", response_model=ConversationDetailResponse)
    def get_conversation(
        request: Request,
        conversation_id: str,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> ConversationDetailResponse:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        conv = db.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        if conv.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Access denied to this conversation.")

        msgs = [
            MessageItem(
                id=m.id,
                role=m.role,
                content=m.content,
                rewritten_query=m.rewritten_query,
                evidence_found=m.evidence_found,
                citations=[ChunkMetadata(**c) for c in m.citations],
                context_used=m.context_used,
                retrieval_scores=m.retrieval_scores,
                telemetry=TokenTelemetry(**m.telemetry) if m.telemetry else None,
                created_at=m.created_at,
            )
            for m in db.list_messages(conv.id)
        ]
        return ConversationDetailResponse(
            conversation=ConversationSummary(
                id=conv.id,
                title=conv.title,
                created_at=conv.created_at,
                updated_at=conv.updated_at,
            ),
            messages=msgs,
        )

    @application.delete("/api/conversations/{conversation_id}")
    def delete_conversation(
        request: Request,
        conversation_id: str,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> Dict[str, Any]:
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)
        conv = db.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        if conv.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Access denied to this conversation.")
        db.delete_conversation(conversation_id, current_user.id)
        return {"status": "deleted", "conversation_id": conversation_id}

    @application.post("/api/query", response_model=ScopedRAGResponse)
    def query(
        request: Request,
        payload: QueryRequest,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> ScopedRAGResponse:
        _enforce_rate_limit(request, "query", subject=current_user.id)
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)

        cleaned_question, conv_id, rewritten, search_question, scope = _prepare_query_context(
            db, runtime, payload, current_user
        )

        try:
            rag_resp = runtime.query(
                search_question,
                access_scope=scope,
                generation_question=cleaned_question if rewritten else None,
            )
        except RuntimeClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            if _is_upstream_llm_error(exc):
                raise _map_llm_exception(exc) from exc
            raise

        return _persist_query_turn(
            db,
            conv_id=conv_id,
            user_id=current_user.id,
            cleaned_question=cleaned_question,
            rewritten=rewritten,
            scope_name=payload.scope,
            rag_resp=rag_resp,
        )

    @application.post("/api/query/stream")
    def query_stream(
        request: Request,
        payload: QueryRequest,
        current_user: UserRecord = Depends(_get_current_user),
    ) -> StreamingResponse:
        _enforce_rate_limit(request, "query", subject=current_user.id)
        runtime = _get_ready_runtime(request)
        db = _get_db(runtime)

        cleaned_question, conv_id, rewritten, search_question, scope = _prepare_query_context(
            db, runtime, payload, current_user
        )

        def event_generator() -> Iterator[str]:
            try:
                for event_kind, event_payload in runtime.stream_query(
                    search_question,
                    access_scope=scope,
                    generation_question=cleaned_question if rewritten else None,
                ):
                    if event_kind == "meta":
                        meta_payload = dict(event_payload)
                        meta_payload["scope"] = payload.scope
                        meta_payload["rewritten_query"] = rewritten
                        if conv_id is not None:
                            meta_payload["conversation_id"] = conv_id
                        yield _format_sse("meta", meta_payload)
                    elif event_kind == "delta":
                        yield _format_sse("delta", {"text": event_payload})
                    elif event_kind == "done":
                        final_resp = _persist_query_turn(
                            db,
                            conv_id=conv_id,
                            user_id=current_user.id,
                            cleaned_question=cleaned_question,
                            rewritten=rewritten,
                            scope_name=payload.scope,
                            rag_resp=event_payload,
                        )
                        yield _format_sse("done", final_resp.model_dump())
            except RuntimeClosedError as exc:
                yield _format_sse("error", {"status_code": 503, "detail": str(exc)})
            except Exception as exc:
                if _is_upstream_llm_error(exc):
                    http_exc = _map_llm_exception(exc)
                    yield _format_sse(
                        "error",
                        {"status_code": http_exc.status_code, "detail": http_exc.detail},
                    )
                else:
                    yield _format_sse(
                        "error",
                        {"status_code": 500, "detail": "An internal server error occurred."},
                    )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    static_root = (
        frontend_dir
        if frontend_dir is not None
        else Path(__file__).resolve().parents[2] / "frontend" / "out"
    )
    if cfg.SERVE_FRONTEND_DIST and (static_root / "index.html").is_file():
        application.mount(
            "/",
            StaticFiles(directory=str(static_root), html=True),
            name="frontend",
        )

    return application


app = create_app()
