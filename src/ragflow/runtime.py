"""Application composition root managing shared ragFlow runtime lifecycle."""
from __future__ import annotations

import inspect
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from loguru import logger

from ragflow.config import Settings, settings as default_settings
from ragflow.core.models import DocumentChunk, RAGResponse, RetrievalResult, TokenTelemetry
from ragflow.interfaces.contracts import (
    EmbeddingService,
    LLMClient,
    Reranker,
    SparseRetriever,
    StructuralSplitter,
    VectorStore,
)
from ragflow.pipelines._shared import (
    GROUNDING_SYSTEM_PROMPT,
    NO_EVIDENCE_ANSWER,
    build_grounded_context,
)
from ragflow.pipelines.advanced_rag import AdvancedRAGPipeline
from ragflow.pipelines.hybrid_ingestion import HybridIngestionPipeline
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.llms.factory import get_llm_client
from ragflow.services.rerankers.cross_encoder_reranker import CrossEncoderReranker
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.retrieval.context_expander import SiblingWindowContextExpander
from ragflow.services.retrieval.hybrid_engine import HybridRetrievalEngine, HybridRetrievalOutput
from ragflow.services.security.scope import AccessScope, chunk_is_accessible
from ragflow.services.security.validator import PathValidator, SecurityError
from ragflow.services.splitters.structure_splitter import StructureAwareSplitter
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore
from ragflow.storage.app_db import AppDatabase

_DOC_QUALIFIERS = r"(?:(?:this|the|these|my|our|all|each|uploaded|indexed)\s+)*"
_DOC_NOUNS = r"(?:documents?|docs?|files?|pdfs?|reports?|papers?|knowledge\s+base|kb)"

_OVERVIEW_PATTERNS = (
    re.compile(r"^\s*(?:summarize|summarise|summary|overview|tl;dr|tldr)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:give|provide|write)\s+(?:me\s+)?(?:an?\s+)?(?:summary|overview)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:summarize|summarise)\s+{_DOC_QUALIFIERS}"
        r"(?:documents?|docs?|files?|pdfs?|reports?|papers?|contents?|everything)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bwhat\s+(?:is|are)\s+{_DOC_QUALIFIERS}{_DOC_NOUNS}\s+(?:about|covering)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bwhat(?:'s|\s+is|\s+are)\s+(?:contained\s+)?(?:in|inside)\s+{_DOC_QUALIFIERS}{_DOC_NOUNS}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:main|key|high[- ]level|core)\s+(?:topics?|themes?|points?|takeaways?)\s+"
        rf"(?:(?:covered|discussed|mentioned|included)\s+)?(?:of|in|from)\s+{_DOC_QUALIFIERS}{_DOC_NOUNS}\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\blist\s+(?:the\s+)?(?:topics?|themes?|contents?|documents?|docs?|files?)\s+(?:of|in|from)\s+{_DOC_QUALIFIERS}{_DOC_NOUNS}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+(?:documents?|docs?|files?)\s+(?:do\s+i\s+have|are\s+uploaded|"
        r"are\s+available|are\s+indexed)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:résumer|résume|résumé|synthese|synthèse|aperçu)\b", re.IGNORECASE),
    re.compile(
        r"\bde\s+quoi\s+(?:parle|parlent|traite|traitent)\s+"
        r"(?:ce|ces|le|les|mon|mes)\s+(?:nouveaux\s+)?(?:documents?|fichiers?|pdfs?)\b",
        re.IGNORECASE,
    ),
)


def is_overview_query(question: str) -> bool:
    """Return True when the user asks for a corpus/document summary or topic overview."""
    cleaned = (question or "").strip()
    if not cleaned:
        return False
    return any(pattern.search(cleaned) for pattern in _OVERVIEW_PATTERNS)


class RuntimeClosedError(RuntimeError):
    """Raised when an operation is attempted on a closing or closed RagRuntime."""


class DocumentForbiddenError(PermissionError):
    """Raised when an authenticated actor lacks permission to modify or delete a document."""


class DocumentNotFoundError(LookupError):
    """Raised when a target document does not exist."""


class _ReadWriteLock:
    """Writer-preferring reader-writer lock for shared Qdrant + BM25 consistency."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writers_waiting = 0
        self._writer_active = False

    @contextmanager
    def read_lock(self) -> Iterator[None]:
        with self._cond:
            while self._writer_active or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers > 0:
                    self._cond.wait()
                self._writer_active = True
            finally:
                self._writers_waiting -= 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_active = False
                self._cond.notify_all()


@dataclass(frozen=True)
class IngestionOutcome:
    """Structured result returned after file or upload ingestion."""

    file_name: str
    doc_id: str
    checksum: str
    chunks_indexed: int
    skipped_unchanged: bool = False


class RagRuntime:
    """Shared in-process composition root for ingestion, retrieval, API, and CLI."""

    def __init__(
        self,
        *,
        app_settings: Settings,
        embedder: EmbeddingService,
        vector_store: VectorStore,
        sparse_retriever: SparseRetriever,
        reranker: Reranker,
        llm_client: LLMClient,
        ingestion_pipeline: HybridIngestionPipeline,
        rag_pipeline: AdvancedRAGPipeline,
        upload_dir: Path,
        enable_reranking: bool,
        app_db: Optional[AppDatabase] = None,
    ) -> None:
        self.settings = app_settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.sparse_retriever = sparse_retriever
        self.reranker = reranker
        self.llm_client = llm_client
        self.ingestion_pipeline = ingestion_pipeline
        self.rag_pipeline = rag_pipeline
        self.upload_dir = upload_dir
        self.enable_reranking = enable_reranking
        self.app_db = app_db

        self._rw_lock = _ReadWriteLock()
        self._ingest_prepare_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closing = False
        self._closed = False
        self._ready = True
        self._degraded = False
        self._degraded_reason: Optional[str] = None
        self._degraded_doc_ids: set[str] = set()

    @property
    def is_ready(self) -> bool:
        """Return True when runtime is initialized, not degraded/closing/closed."""
        return self._ready and not self._closing and not self._closed

    @property
    def is_degraded(self) -> bool:
        """Return True when Qdrant and BM25 failed mid-update without clean recovery."""
        return self._degraded

    @property
    def execution_provider(self) -> str:
        """Report active reranker execution provider when supported."""
        return str(getattr(self.reranker, "execution_provider", "custom"))

    def _get_chunk_registry(self) -> Dict[str, Any]:
        getter = getattr(self.sparse_retriever, "get_chunk_registry", None)
        if callable(getter):
            resolved = getter()
            if isinstance(resolved, dict):
                return resolved
        chunks = getattr(self.sparse_retriever, "chunks", None)
        return chunks if isinstance(chunks, dict) else {}

    def _get_vector_doc_counts(self) -> Optional[Dict[str, int]]:
        """Inspect per-doc vector counts if supported by the vector store."""
        fn = getattr(self.vector_store, "get_doc_chunk_counts", None)
        if callable(fn):
            return dict(fn())
        chunks = getattr(self.vector_store, "chunks", None)
        if isinstance(chunks, dict):
            counts: Dict[str, int] = {}
            for c in chunks.values():
                d_id = c.metadata.doc_id
                counts[d_id] = counts.get(d_id, 0) + 1
            return counts
        return None

    def _count_vector_doc_chunks(self, doc_id: str) -> Optional[int]:
        """Count stored vectors for a single doc_id if supported by the vector store."""
        fn = getattr(self.vector_store, "count_document_chunks", None)
        if callable(fn):
            return int(fn(doc_id))
        doc_counts = self._get_vector_doc_counts()
        if doc_counts is not None:
            return doc_counts.get(doc_id, 0)
        return None

    def _get_sparse_doc_counts(self) -> Dict[str, int]:
        registry = self._get_chunk_registry()
        counts: Dict[str, int] = {}
        for chunk in registry.values():
            d_id = chunk.metadata.doc_id
            counts[d_id] = counts.get(d_id, 0) + 1
        return counts

    def check_index_parity(self) -> Dict[str, Any]:
        """Compare per-document chunk counts across Qdrant and BM25."""
        sparse_counts = self._get_sparse_doc_counts()
        vector_counts = self._get_vector_doc_counts()
        if vector_counts is None:
            return {
                "supported": False,
                "in_sync": not self._degraded,
                "bm25_chunks": sum(sparse_counts.values()),
                "qdrant_points": None,
                "mismatched_docs": [],
            }

        all_doc_ids = sorted(set(sparse_counts.keys()) | set(vector_counts.keys()))
        mismatched = []
        for d_id in all_doc_ids:
            q_cnt = vector_counts.get(d_id, 0)
            b_cnt = sparse_counts.get(d_id, 0)
            if q_cnt != b_cnt:
                mismatched.append({"doc_id": d_id, "qdrant_chunks": q_cnt, "bm25_chunks": b_cnt})

        return {
            "supported": True,
            "in_sync": (not self._degraded) and (len(mismatched) == 0),
            "bm25_chunks": sum(sparse_counts.values()),
            "qdrant_points": sum(vector_counts.values()),
            "mismatched_docs": mismatched,
        }

    def _unchanged_chunk_count(self, doc_id: str, checksum: str) -> Optional[int]:
        """Return existing chunk count only if BOTH sparse and vector counts agree for `checksum`."""
        registry = self._get_chunk_registry()
        doc_chunks = [c for c in registry.values() if c.metadata.doc_id == doc_id]
        if not doc_chunks:
            return None
        if not all(c.metadata.checksum == checksum for c in doc_chunks):
            return None
        vector_count = self._count_vector_doc_chunks(doc_id)
        if vector_count is not None and vector_count != len(doc_chunks):
            logger.warning(
                f"RagRuntime: Index count mismatch for doc '{doc_id[:10]}' "
                f"(qdrant={vector_count}, bm25={len(doc_chunks)}); forcing re-ingestion"
            )
            return None
        return len(doc_chunks)

    @staticmethod
    def _supports_kwarg(fn: object, name: str) -> bool:
        try:
            sig = inspect.signature(fn)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        params = sig.parameters
        return name in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def _ingest_with_recovery(
        self,
        target_path: Path,
        doc_id: str,
        *,
        tenant_id: Optional[str] = None,
        visibility: Optional[str] = None,
        prepared_chunks: Optional[List[DocumentChunk]] = None,
    ) -> int:
        """
        Execute dual-index commit inside `write_lock()` with explicit failure detection
        and compensating recovery where safe (no simulated distributed 2PC).
        """
        registry = self._get_chunk_registry()
        prior_bm25_chunks = [
            c.model_copy(deep=True)
            for c in registry.values()
            if c.metadata.doc_id == doc_id
        ]
        prior_vector_count = self._count_vector_doc_chunks(doc_id)

        try:
            if prepared_chunks is not None and callable(
                getattr(self.ingestion_pipeline, "commit_chunks", None)
            ):
                count = self.ingestion_pipeline.commit_chunks(
                    prepared_chunks,
                    source_name=target_path.name,
                )
            elif (tenant_id is not None or visibility is not None) and self._supports_kwarg(
                self.ingestion_pipeline.ingest_file, "visibility"
            ):
                count = self.ingestion_pipeline.ingest_file(
                    target_path,
                    tenant_id=tenant_id,
                    visibility=visibility,
                )
            else:
                count = self.ingestion_pipeline.ingest_file(target_path)
        except Exception as exc:
            logger.error(
                f"RagRuntime: Ingestion failed for '{target_path.name}' (doc_id={doc_id[:10]}): {exc}"
            )
            # Determine whether Qdrant changed relative to pre-ingestion state
            try:
                current_vector_count = self._count_vector_doc_chunks(doc_id)
            except Exception:
                current_vector_count = None

            if not prior_bm25_chunks and (prior_vector_count in (0, None)):
                # Brand-new document failure: safe compensating purge of any partial Qdrant/BM25 state
                recovery_ok = True
                try:
                    self.vector_store.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])
                except Exception as rec_exc:
                    recovery_ok = False
                    logger.critical(f"RagRuntime: Failed compensating Qdrant purge for '{doc_id[:10]}': {rec_exc}")
                try:
                    self.sparse_retriever.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])
                except Exception as rec_exc:
                    recovery_ok = False
                    logger.critical(f"RagRuntime: Failed compensating BM25 purge for '{doc_id[:10]}': {rec_exc}")

                if not recovery_ok:
                    self._degraded = True
                    self._degraded_doc_ids.add(doc_id)
                    self._degraded_reason = (
                        f"Compensation failed for new document '{doc_id[:10]}': {exc}"
                    )
            else:
                # Updating an existing document: check if Qdrant remained untouched (parser/embed error)
                qdrant_unchanged = (
                    prior_vector_count is not None
                    and current_vector_count is not None
                    and prior_vector_count == current_vector_count
                )
                if qdrant_unchanged:
                    # Restore pre-existing BM25 chunks in case partial BM25 mutation occurred
                    try:
                        self.sparse_retriever.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])
                        if prior_bm25_chunks:
                            self.sparse_retriever.index_chunks(prior_bm25_chunks)
                    except Exception as rec_exc:
                        self._degraded = True
                        self._degraded_doc_ids.add(doc_id)
                        self._degraded_reason = (
                            f"Failed restoring BM25 snapshot for '{doc_id[:10]}': {rec_exc}"
                        )
                else:
                    # Qdrant committed v2 chunks before BM25 failed; cannot roll back vectors without v1 embeddings
                    self._degraded = True
                    self._degraded_doc_ids.add(doc_id)
                    self._degraded_reason = (
                        f"Dual-index divergence after Qdrant commit for doc '{doc_id[:10]}': {exc}. "
                        "Re-ingest the affected document to restore parity."
                    )
                    logger.critical(self._degraded_reason)
            raise

        self._degraded_doc_ids.discard(doc_id)
        if not self._degraded_doc_ids:
            parity = self.check_index_parity()
            if not parity["mismatched_docs"]:
                self._degraded = False
                self._degraded_reason = None
        return count

    def _resolve_cli_owner_id(self, owner_email: Optional[str]) -> Optional[str]:
        if self.app_db is None:
            return None
        if owner_email:
            user = self.app_db.get_user_by_email(owner_email)
            if user is None:
                raise ValueError(f"Owner user '{owner_email}' was not found in app database.")
            return user.id
        return self.app_db.ensure_system_user().id

    def _prepare_chunks_outside_write_lock(
        self,
        file_path: Path,
        *,
        tenant_id: Optional[str] = None,
        visibility: Optional[str] = None,
    ) -> Optional[List[DocumentChunk]]:
        prepare_fn = getattr(self.ingestion_pipeline, "prepare_chunks", None)
        commit_fn = getattr(self.ingestion_pipeline, "commit_chunks", None)
        if callable(prepare_fn) and callable(commit_fn):
            return prepare_fn(
                file_path,
                tenant_id=tenant_id,
                visibility=visibility,
            )
        return None

    def ingest_file(
        self,
        file_path: str | Path,
        *,
        visibility: str = "shared",
        owner_email: Optional[str] = None,
    ) -> IngestionOutcome:
        """Thread-safely ingest a local file without blocking readers during parse/embed."""
        self._ensure_open()
        if visibility not in {"shared", "private"}:
            raise ValueError(f"Invalid visibility '{visibility}'. Must be 'shared' or 'private'.")

        resolved = Path(file_path).resolve()
        checksum = PathValidator.compute_sha256(resolved)
        doc_id = PathValidator.compute_doc_id(resolved)
        file_size_bytes = resolved.stat().st_size
        owner_id = self._resolve_cli_owner_id(owner_email)

        with self._rw_lock.read_lock():
            self._ensure_open()
            existing_count = self._unchanged_chunk_count(doc_id, checksum)
            if existing_count is not None:
                if self.app_db is not None and owner_id is not None:
                    existing_doc = self.app_db.get_document(doc_id)
                    self.app_db.upsert_document(
                        doc_id=doc_id,
                        owner_id=existing_doc.owner_id if existing_doc else owner_id,
                        visibility=existing_doc.visibility if existing_doc else visibility,
                        file_name=resolved.name,
                        checksum=checksum,
                        file_size_bytes=file_size_bytes,
                        chunk_count=existing_count,
                        status="ready",
                    )
                logger.info(
                    f"RagRuntime: '{resolved.name}' unchanged (doc_id={doc_id[:10]}), skipping re-index"
                )
                return IngestionOutcome(
                    file_name=resolved.name,
                    doc_id=doc_id,
                    checksum=checksum,
                    chunks_indexed=existing_count,
                    skipped_unchanged=True,
                )

        with self._ingest_prepare_lock:
            self._ensure_open()
            prepared_chunks = self._prepare_chunks_outside_write_lock(
                resolved,
                tenant_id=owner_id or "default",
                visibility=visibility,
            )

            with self._rw_lock.write_lock():
                self._ensure_open()
                existing_count = self._unchanged_chunk_count(doc_id, checksum)
                if existing_count is not None:
                    if self.app_db is not None and owner_id is not None:
                        existing_doc = self.app_db.get_document(doc_id)
                        self.app_db.upsert_document(
                            doc_id=doc_id,
                            owner_id=existing_doc.owner_id if existing_doc else owner_id,
                            visibility=existing_doc.visibility if existing_doc else visibility,
                            file_name=resolved.name,
                            checksum=checksum,
                            file_size_bytes=file_size_bytes,
                            chunk_count=existing_count,
                            status="ready",
                        )
                    return IngestionOutcome(
                        file_name=resolved.name,
                        doc_id=doc_id,
                        checksum=checksum,
                        chunks_indexed=existing_count,
                        skipped_unchanged=True,
                    )

                count = self._ingest_with_recovery(
                    resolved,
                    doc_id,
                    tenant_id=owner_id or "default",
                    visibility=visibility,
                    prepared_chunks=prepared_chunks,
                )
                if self.app_db is not None and owner_id is not None:
                    existing_doc = self.app_db.get_document(doc_id)
                    self.app_db.upsert_document(
                        doc_id=doc_id,
                        owner_id=existing_doc.owner_id if existing_doc else owner_id,
                        visibility=existing_doc.visibility if existing_doc else visibility,
                        file_name=resolved.name,
                        checksum=checksum,
                        file_size_bytes=file_size_bytes,
                        chunk_count=count,
                        status="ready",
                    )
                return IngestionOutcome(
                    file_name=resolved.name,
                    doc_id=doc_id,
                    checksum=checksum,
                    chunks_indexed=count,
                    skipped_unchanged=False,
                )

    def ingest_uploaded_file(
        self,
        staged_path: Path,
        original_filename: str,
        *,
        owner_id: Optional[str] = None,
        visibility: str = "shared",
        actor_role: str = "user",
    ) -> IngestionOutcome:
        """Ingest a staged upload without holding the read/write lock during parse and embed."""
        self._ensure_open()
        if visibility not in {"shared", "private"}:
            raise ValueError(f"Invalid visibility '{visibility}'. Must be 'shared' or 'private'.")

        if owner_id is not None:
            scope_dir = (
                self.upload_dir / "shared"
                if visibility == "shared"
                else self.upload_dir / "private" / owner_id
            )
        else:
            scope_dir = self.upload_dir

        scope_dir.mkdir(parents=True, exist_ok=True)
        resolved_scope = scope_dir.resolve()
        if (
            not original_filename
            or original_filename in {".", ".."}
            or "/" in original_filename
            or "\\" in original_filename
            or Path(original_filename).name != original_filename
        ):
            raise SecurityError(f"Invalid upload target path for '{original_filename}'")
        canonical_path = resolved_scope / original_filename
        if canonical_path.parent != resolved_scope:
            raise SecurityError(f"Invalid upload target path for '{original_filename}'")

        checksum = PathValidator.compute_sha256(staged_path)
        file_size_bytes = staged_path.stat().st_size

        try:
            with self._ingest_prepare_lock:
                self._ensure_open()
                if canonical_path.is_symlink():
                    raise SecurityError(f"Invalid upload target path for '{original_filename}'")
                doc_id = PathValidator.compute_doc_id(canonical_path)

                with self._rw_lock.read_lock():
                    self._ensure_open()
                    existing_doc = (
                        self.app_db.get_document(doc_id) if self.app_db is not None else None
                    )
                    if (
                        existing_doc is not None
                        and owner_id is not None
                        and existing_doc.visibility == "shared"
                        and existing_doc.owner_id != owner_id
                        and actor_role != "admin"
                    ):
                        raise DocumentForbiddenError(
                            "Only the document owner or an admin can overwrite this shared document."
                        )

                    existing_count = self._unchanged_chunk_count(doc_id, checksum)
                    if existing_count is not None:
                        if self.app_db is not None and owner_id is not None:
                            self.app_db.upsert_document(
                                doc_id=doc_id,
                                owner_id=existing_doc.owner_id if existing_doc else owner_id,
                                visibility=visibility,
                                file_name=original_filename,
                                checksum=checksum,
                                file_size_bytes=file_size_bytes,
                                chunk_count=existing_count,
                                status="ready",
                            )
                        logger.info(
                            f"RagRuntime: Upload '{original_filename}' matches indexed checksum, skipping"
                        )
                        return IngestionOutcome(
                            file_name=original_filename,
                            doc_id=doc_id,
                            checksum=checksum,
                            chunks_indexed=existing_count,
                            skipped_unchanged=True,
                        )

                try:
                    staged_path.replace(canonical_path)
                    # Parse, split, and embed OUTSIDE _rw_lock.write_lock() so queries stay unblocked.
                    prepared_chunks = self._prepare_chunks_outside_write_lock(
                        canonical_path,
                        tenant_id=owner_id or "default",
                        visibility=visibility,
                    )

                    with self._rw_lock.write_lock():
                        self._ensure_open()
                        try:
                            count = self._ingest_with_recovery(
                                canonical_path,
                                doc_id,
                                tenant_id=owner_id or "default",
                                visibility=visibility,
                                prepared_chunks=prepared_chunks,
                            )
                        except Exception:
                            if self.app_db is not None and existing_doc is not None and self._degraded:
                                self.app_db.set_document_status(doc_id, "degraded")
                            raise

                        if self.app_db is not None and owner_id is not None:
                            try:
                                self.app_db.upsert_document(
                                    doc_id=doc_id,
                                    owner_id=existing_doc.owner_id if existing_doc else owner_id,
                                    visibility=visibility,
                                    file_name=original_filename,
                                    checksum=checksum,
                                    file_size_bytes=file_size_bytes,
                                    chunk_count=count,
                                    status="ready",
                                )
                            except Exception:
                                if existing_doc is None:
                                    # Prevent untracked orphan vectors/sparse chunks on new doc DB error
                                    try:
                                        self.vector_store.purge_document_chunks(
                                            doc_id=doc_id, keep_chunk_ids=[]
                                        )
                                    except Exception:
                                        pass
                                    try:
                                        self.sparse_retriever.purge_document_chunks(
                                            doc_id=doc_id, keep_chunk_ids=[]
                                        )
                                        self.sparse_retriever.save()
                                    except Exception:
                                        pass
                                raise

                        return IngestionOutcome(
                            file_name=original_filename,
                            doc_id=doc_id,
                            checksum=checksum,
                            chunks_indexed=count,
                            skipped_unchanged=False,
                        )
                finally:
                    if canonical_path.exists():
                        try:
                            canonical_path.unlink()
                        except OSError:
                            pass
        finally:
            if staged_path.exists():
                try:
                    staged_path.unlink()
                except OSError:
                    pass

    def delete_document(
        self,
        doc_id: str,
        *,
        actor_id: Optional[str] = None,
        actor_role: str = "user",
    ) -> bool:
        """Delete a document from Qdrant, BM25, and AppDatabase with ownership enforcement."""
        self._ensure_open()
        with self._rw_lock.write_lock():
            self._ensure_open()

            doc_record = self.app_db.get_document(doc_id) if self.app_db is not None else None
            if self.app_db is not None and doc_record is None:
                raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")
            if (
                doc_record is not None
                and actor_id is not None
                and doc_record.owner_id != actor_id
                and actor_role != "admin"
            ):
                raise DocumentForbiddenError(
                    "Only the document owner or an admin can delete this document."
                )

            registry = self._get_chunk_registry()
            prior_bm25_chunks = [
                c.model_copy(deep=True)
                for c in registry.values()
                if c.metadata.doc_id == doc_id
            ]
            prior_vector_count = self._count_vector_doc_chunks(doc_id)
            if self.app_db is None and not prior_bm25_chunks and (prior_vector_count in (0, None)):
                raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")

            try:
                self.sparse_retriever.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])
                self.sparse_retriever.save()
            except Exception as exc:
                # Qdrant has not been modified yet; restore BM25 in-memory snapshot.
                try:
                    self.sparse_retriever.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])
                    if prior_bm25_chunks:
                        self.sparse_retriever.index_chunks(prior_bm25_chunks)
                except Exception as rec_exc:
                    self._degraded = True
                    self._degraded_doc_ids.add(doc_id)
                    self._degraded_reason = (
                        f"BM25 delete & in-memory restore failed for doc '{doc_id[:10]}': {rec_exc}"
                    )
                    if self.app_db is not None and doc_record is not None:
                        self.app_db.set_document_status(doc_id, "degraded")
                raise exc

            try:
                self.vector_store.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])
            except Exception as exc:
                # Compensate by restoring BM25 snapshot + persisting so both stores stay in sync.
                try:
                    self.sparse_retriever.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=[])
                    if prior_bm25_chunks:
                        self.sparse_retriever.index_chunks(prior_bm25_chunks)
                    self.sparse_retriever.save()
                except Exception as rec_exc:
                    self._degraded = True
                    self._degraded_doc_ids.add(doc_id)
                    self._degraded_reason = (
                        f"Dual-index divergence during delete for doc '{doc_id[:10]}': "
                        f"Qdrant failed ({exc}) and BM25 restore failed ({rec_exc})."
                    )
                    if self.app_db is not None and doc_record is not None:
                        self.app_db.set_document_status(doc_id, "degraded")
                raise exc

            self._degraded_doc_ids.discard(doc_id)
            if not self._degraded_doc_ids:
                parity = self.check_index_parity()
                if not parity["mismatched_docs"]:
                    self._degraded = False
                    self._degraded_reason = None

            if self.app_db is not None:
                self.app_db.delete_document(doc_id)
            return True

    def _prepare_overview(
        self,
        question: str,
        access_scope: Optional[AccessScope],
    ) -> tuple[bool, Optional[str], Optional[str], List[Any], List[str]]:
        """Assemble grounded overview prompt + citations for earliest scoped chunks per document."""
        registry = self._get_chunk_registry()
        by_doc: Dict[str, List[DocumentChunk]] = {}
        for chunk in registry.values():
            if not chunk_is_accessible(chunk, access_scope):
                continue
            by_doc.setdefault(chunk.metadata.doc_id, []).append(chunk)

        if not by_doc:
            return False, None, None, [], []

        sorted_docs = sorted(
            by_doc.values(),
            key=lambda chunks: (chunks[0].metadata.file_name, chunks[0].metadata.doc_id),
        )
        for doc_chunks in sorted_docs:
            doc_chunks.sort(key=lambda c: (c.metadata.chunk_index, c.chunk_id))

        per_doc_cap = 3 if len(sorted_docs) <= 2 else 2
        total_cap = 8
        selected: List[DocumentChunk] = []
        for idx in range(per_doc_cap):
            for doc_chunks in sorted_docs:
                if idx < len(doc_chunks) and len(selected) < total_cap:
                    selected.append(doc_chunks[idx])

        context_block, citations, context_used = build_grounded_context(
            [RetrievalResult(chunk=c, similarity_score=1.0) for c in selected]
        )
        doc_names = ", ".join(doc_chunks[0].metadata.file_name for doc_chunks in sorted_docs)
        system_instruction = GROUNDING_SYSTEM_PROMPT.format(context_blocks=context_block)
        prompt = (
            f"Indexed Documents in Scope: {doc_names}\n\n"
            f"User Request: {question}\n\n"
            "Provide a clear, structured overview summarizing each document's main subject and key topics "
            "using ONLY the reference context, citing sources as [Source: <filename>, Page: <N>]."
        )
        return True, prompt, system_instruction, citations, context_used

    def _query_overview(
        self,
        question: str,
        access_scope: Optional[AccessScope],
    ) -> RAGResponse:
        """Answer document/corpus overview requests using earliest scoped chunks per document."""
        start_time = time.perf_counter()
        found, prompt, system_instruction, citations, context_used = self._prepare_overview(
            question, access_scope
        )
        if not found or prompt is None:
            return RAGResponse(
                query=question,
                answer=NO_EVIDENCE_ANSWER,
                citations=[],
                context_used=[],
                retrieval_scores=[],
                telemetry=TokenTelemetry(
                    latency_ms=round((time.perf_counter() - start_time) * 1000, 2)
                ),
                evidence_found=False,
            )

        llm = getattr(self.rag_pipeline, "llm_client", self.llm_client)
        answer, telemetry = llm.generate(
            prompt=prompt,
            system_instruction=system_instruction,
        )
        return RAGResponse(
            query=question,
            answer=answer,
            citations=citations,
            context_used=context_used,
            retrieval_scores=[],
            telemetry=telemetry,
            evidence_found=True,
        )

    def stream_query(
        self,
        question: str,
        *,
        access_scope: Optional[AccessScope] = None,
    ) -> Iterator[tuple[str, Any]]:
        """
        Execute retrieval + Evidence Gate under the read lock, release the lock, then
        stream LLM token deltas as ('meta'|'delta'|'done', payload) tuples.
        """
        self._ensure_open()
        t0 = time.perf_counter()

        fallback_response: Optional[RAGResponse] = None
        prompt: Optional[str] = None
        system_instruction: Optional[str] = None
        citations: List[Any] = []
        context_used: List[str] = []
        scores: List[float] = []
        evidence_found = False

        with self._rw_lock.read_lock():
            self._ensure_open()
            if is_overview_query(question):
                evidence_found, prompt, system_instruction, citations, context_used = (
                    self._prepare_overview(question, access_scope)
                )
            elif hasattr(self.rag_pipeline, "prepare_prompt"):
                (
                    evidence_found,
                    prompt,
                    system_instruction,
                    citations,
                    context_used,
                    scores,
                    _retrieval_out,
                ) = self.rag_pipeline.prepare_prompt(question, access_scope=access_scope)
            else:
                if access_scope is not None and self._supports_kwarg(
                    self.rag_pipeline.query, "access_scope"
                ):
                    fallback_response = self.rag_pipeline.query(question, access_scope=access_scope)
                else:
                    fallback_response = self.rag_pipeline.query(question)
                evidence_found = fallback_response.evidence_found
                citations = list(fallback_response.citations)
                context_used = list(fallback_response.context_used)
                scores = list(fallback_response.retrieval_scores)

        yield (
            "meta",
            {
                "evidence_found": evidence_found,
                "citations": [c.model_dump() for c in citations],
                "context_used": context_used,
                "retrieval_scores": scores,
            },
        )

        if fallback_response is not None:
            yield ("delta", fallback_response.answer)
            yield ("done", fallback_response)
            return

        if not evidence_found or prompt is None:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            resp = RAGResponse(
                query=question,
                answer=NO_EVIDENCE_ANSWER,
                citations=[],
                context_used=[],
                retrieval_scores=scores,
                telemetry=TokenTelemetry(latency_ms=latency_ms),
                evidence_found=False,
            )
            yield ("delta", NO_EVIDENCE_ANSWER)
            yield ("done", resp)
            return

        llm = getattr(self.rag_pipeline, "llm_client", self.llm_client)
        chunks_buf: List[str] = []
        telemetry: Optional[TokenTelemetry] = None
        if callable(getattr(llm, "generate_stream", None)):
            for delta, tok_tel in llm.generate_stream(prompt, system_instruction=system_instruction):
                if delta:
                    chunks_buf.append(delta)
                    yield ("delta", delta)
                if tok_tel is not None:
                    telemetry = tok_tel
            full_answer = "".join(chunks_buf)
            if telemetry is None:
                telemetry = TokenTelemetry()
        else:
            full_answer, telemetry = llm.generate(prompt=prompt, system_instruction=system_instruction)
            yield ("delta", full_answer)

        telemetry.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        resp = RAGResponse(
            query=question,
            answer=full_answer,
            citations=citations,
            context_used=context_used,
            retrieval_scores=scores,
            telemetry=telemetry,
            evidence_found=True,
        )
        yield ("done", resp)

    def query(
        self,
        question: str,
        *,
        access_scope: Optional[AccessScope] = None,
    ) -> RAGResponse:
        """Execute a grounded RAG query under the shared read lock."""
        resp, _ = self.query_with_details(question, access_scope=access_scope)
        return resp

    def query_with_details(
        self,
        question: str,
        *,
        access_scope: Optional[AccessScope] = None,
    ) -> tuple[RAGResponse, Optional[HybridRetrievalOutput]]:
        """Execute a grounded RAG query and return both RAGResponse and request-local telemetry."""
        self._ensure_open()
        with self._rw_lock.read_lock():
            self._ensure_open()
            if is_overview_query(question):
                return self._query_overview(question, access_scope), None
            if hasattr(self.rag_pipeline, "query_with_details"):
                if access_scope is not None and self._supports_kwarg(
                    self.rag_pipeline.query_with_details, "access_scope"
                ):
                    return self.rag_pipeline.query_with_details(question, access_scope=access_scope)
                return self.rag_pipeline.query_with_details(question)

            if access_scope is not None and self._supports_kwarg(
                self.rag_pipeline.query, "access_scope"
            ):
                resp = self.rag_pipeline.query(question, access_scope=access_scope)
            else:
                resp = self.rag_pipeline.query(question)
            return resp, getattr(self.rag_pipeline, "last_retrieval_output", None)

    def list_documents(self) -> List[Dict[str, Any]]:
        """List currently indexed unique documents from the shared sparse chunk registry."""
        self._ensure_open()
        with self._rw_lock.read_lock():
            self._ensure_open()
            registry = self._get_chunk_registry()
            grouped: Dict[str, Dict[str, Any]] = {}
            for chunk in registry.values():
                meta = chunk.metadata
                entry = grouped.get(meta.doc_id)
                if entry is None:
                    grouped[meta.doc_id] = {
                        "doc_id": meta.doc_id,
                        "file_name": meta.file_name,
                        "checksum": meta.checksum,
                        "chunk_count": 1,
                    }
                else:
                    entry["chunk_count"] += 1
            return sorted(grouped.values(), key=lambda d: (d["file_name"], d["doc_id"]))

    def info(self) -> Dict[str, Any]:
        """Return runtime model, provider, configuration, and per-document parity status."""
        self._ensure_open()
        with self._rw_lock.read_lock():
            self._ensure_open()
            parity = self.check_index_parity()
        status = "degraded" if self._degraded else ("ready" if self.is_ready else "closed")
        return {
            "status": status,
            "degraded": self._degraded,
            "degraded_reason": self._degraded_reason,
            "vector_store_mode": self.settings.VECTOR_STORE_MODE,
            "embedding_model": self.settings.EMBEDDING_MODEL_NAME,
            "reranker_model": self.settings.RERANKER_MODEL_NAME,
            "enable_reranking": self.enable_reranking,
            "execution_provider": self.execution_provider,
            "llm_provider": self.settings.LLM_PROVIDER,
            "llm_model": self.settings.LLM_MODEL_NAME,
            "indexed_chunks": parity["bm25_chunks"],
            "qdrant_points": parity["qdrant_points"],
            "index_in_sync": parity["in_sync"],
            "mismatched_docs": parity["mismatched_docs"],
        }

    def _ensure_open(self) -> None:
        if self._closing or self._closed:
            raise RuntimeClosedError("RagRuntime has already been closed or is shutting down.")

    def close(self) -> None:
        """
        Gracefully reject new operations, wait for in-flight readers/writers to finish,
        and idempotently close stateful resources such as QdrantLocalStore.
        """
        with self._close_lock:
            if self._closed:
                return
            # Immediately reject new incoming operations before draining _rw_lock
            self._closing = True
            self._ready = False

        with self._rw_lock.write_lock():
            with self._close_lock:
                if self._closed:
                    return
                self._closed = True
                close_fn = getattr(self.vector_store, "close", None)
                if callable(close_fn):
                    close_fn()
                if self.app_db is not None:
                    self.app_db.close()

    def __enter__(self) -> "RagRuntime":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def create_runtime(
    app_settings: Optional[Settings] = None,
    *,
    allowed_base_dir: Optional[Path | str] = None,
    enable_reranking: Optional[bool] = None,
    warmup: bool = True,
    embedder: Optional[EmbeddingService] = None,
    vector_store: Optional[VectorStore] = None,
    sparse_retriever: Optional[SparseRetriever] = None,
    reranker: Optional[Reranker] = None,
    splitter: Optional[StructuralSplitter] = None,
    llm_client: Optional[LLMClient] = None,
    app_db: Optional[AppDatabase] = None,
) -> RagRuntime:
    """
    Construct and warm a shared RagRuntime composition root.

    Guarantees partial initialization cleanup: if any later component or warmup step
    raises after QdrantLocalStore or AppDatabase opens, resources are closed before re-raising.
    """
    cfg = app_settings or default_settings
    upload_dir = Path(cfg.UPLOAD_STORAGE_PATH).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(allowed_base_dir).resolve() if allowed_base_dir is not None else upload_dir
    rerank_enabled = cfg.ENABLE_RERANKING if enable_reranking is None else enable_reranking

    created_db = app_db is None
    active_db = app_db or AppDatabase(cfg.app_db_path)

    created_store = vector_store is None
    active_store = vector_store or QdrantLocalStore(
        storage_path=cfg.qdrant_path,
        collection_name=cfg.QDRANT_COLLECTION_NAME,
    )

    try:
        active_embedder = embedder or FastEmbedService(model_name=cfg.EMBEDDING_MODEL_NAME)
        if warmup:
            _ = active_embedder.embed_query("warmup")

        active_sparse = sparse_retriever or BM25Retriever(
            k1=cfg.BM25_K1,
            b=cfg.BM25_B,
            storage_path=cfg.bm25_path,
        )

        active_reranker = reranker or CrossEncoderReranker(
            model_name=cfg.RERANKER_MODEL_NAME,
            threshold=cfg.RERANKER_SCORE_THRESHOLD,
        )
        if warmup and rerank_enabled:
            warmup_fn: Optional[Callable[[], Any]] = getattr(active_reranker, "warmup", None)
            if callable(warmup_fn):
                warmup_fn()

        active_llm = llm_client if llm_client is not None else get_llm_client(cfg.LLM_PROVIDER)
        active_splitter = splitter or StructureAwareSplitter(
            max_tokens=cfg.STRUCTURE_CHUNK_MAX_TOKENS,
            overlap_tokens=cfg.STRUCTURE_CHUNK_OVERLAP,
            embedding_model_name=cfg.EMBEDDING_MODEL_NAME,
        )
        validator = PathValidator(
            allowed_base_dir=base_dir,
            allowed_extensions=set(cfg.allowed_extensions_list),
            max_file_size_mb=cfg.MAX_FILE_SIZE_MB,
        )

        ingestion_pipeline = HybridIngestionPipeline(
            embedder=active_embedder,
            vector_store=active_store,
            sparse_retriever=active_sparse,
            splitter=active_splitter,
            validator=validator,
            batch_size=cfg.EMBEDDING_BATCH_SIZE,
        )

        expander = SiblingWindowContextExpander(
            window_size=cfg.CONTEXT_EXPANSION_WINDOW,
            enabled=cfg.ENABLE_CONTEXT_EXPANSION,
        )
        retrieval_engine = HybridRetrievalEngine(
            embedder=active_embedder,
            vector_store=active_store,
            sparse_retriever=active_sparse,
            reranker=active_reranker,
            context_expander=expander,
            dense_top_k=cfg.DENSE_TOP_K,
            sparse_top_k=cfg.SPARSE_TOP_K,
            rrf_top_k=cfg.RRF_TOP_K,
            rerank_top_k=cfg.RERANK_TOP_K,
            score_threshold=cfg.RERANKER_SCORE_THRESHOLD,
            enable_reranking=rerank_enabled,
        )
        rag_pipeline = AdvancedRAGPipeline(
            retrieval_engine=retrieval_engine,
            llm_client=active_llm,
        )

        return RagRuntime(
            app_settings=cfg,
            embedder=active_embedder,
            vector_store=active_store,
            sparse_retriever=active_sparse,
            reranker=active_reranker,
            llm_client=active_llm,
            ingestion_pipeline=ingestion_pipeline,
            rag_pipeline=rag_pipeline,
            upload_dir=upload_dir,
            enable_reranking=rerank_enabled,
            app_db=active_db,
        )
    except Exception:
        if created_store or hasattr(active_store, "close"):
            close_fn = getattr(active_store, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if created_db:
            try:
                active_db.close()
            except Exception:
                pass
        raise
