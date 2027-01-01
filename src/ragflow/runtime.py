"""Application composition root managing shared ragFlow runtime lifecycle."""
from __future__ import annotations

import inspect
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from loguru import logger

from ragflow.config import Settings, settings as default_settings
from ragflow.core.models import DocumentChunk, RAGResponse, RetrievalResult, TokenTelemetry
from ragflow.metrics import MetricsRegistry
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
from ragflow.services.retrieval.sqlite_fts5_retriever import SQLiteFTS5Retriever
from ragflow.services.security.scope import AccessScope, chunk_is_accessible
from ragflow.services.security.validator import PathValidator, SecurityError
from ragflow.services.splitters.structure_splitter import StructureAwareSplitter
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore, QdrantRemoteStore
from ragflow.storage.app_db import AppDatabase, IngestionJobRecord

_DOC_QUALIFIERS = r"(?:(?:this|the|these|my|our|all|each|uploaded|indexed)\s+)*"
_DOC_NOUNS = (
    r"(?:documents?|docs?|files?|pdfs?|reports?|papers?|knowledge\s+base|kb|"
    r"(?:chap(?:ter)?|chp|part|section|module|slide)s?(?:[\s._-]*\d+)?)"
)

_OVERVIEW_PATTERNS = (
    re.compile(r"^\s*(?:sum+[ae]?ri[sz]e|summ?ary|overview|tl;dr|tldr)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:give|provide|write)\s+(?:me\s+)?(?:an?\s+)?(?:summ?ary|overview)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:sum+[ae]?ri[sz]e)\s+{_DOC_QUALIFIERS}"
        r"(?:documents?|docs?|files?|pdfs?|reports?|papers?|contents?|everything|"
        r"(?:chap(?:ter)?|chp|part|section|module|slide)s?(?:[\s._-]*\d+)?)\b",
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


def _normalize_doc_ref_tokens(text: str) -> str:
    """Normalize shorthand chapter/doc references (e.g. 'chp 3' -> 'chap3') for file matching."""
    norm = re.sub(r"\b(?:chp|chap|chapter)[\s._-]*(\d+)\b", r"chap\1", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", norm).strip()


def _matches_overview_filename(question: str, file_name: str) -> bool:
    q_lower = question.lower()
    fname_lower = file_name.lower()
    if fname_lower in q_lower:
        return True
    stem = Path(fname_lower).stem
    if stem and len(stem) >= 3 and stem in q_lower:
        return True
    norm_q = _normalize_doc_ref_tokens(question)
    norm_stem = _normalize_doc_ref_tokens(stem)
    chap_refs = re.findall(r"\bchap\d+\b", norm_q)
    if chap_refs and any(ref in norm_stem.replace(" ", "") or ref in norm_stem for ref in chap_refs):
        return True
    return False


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


class EmptyDocumentError(ValueError):
    """Raised when an uploaded/ingested document produces zero extractable chunks."""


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
        self.metrics = MetricsRegistry()

        self._rw_lock = _ReadWriteLock()
        self._ingest_prepare_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._corpus_generation = 0
        self._retrieval_cache: OrderedDict[tuple[Any, ...], tuple[float, HybridRetrievalOutput]] = (
            OrderedDict()
        )
        self._closing = False
        self._closed = False
        self._ready = True
        self._degraded = False
        self._degraded_reason: Optional[str] = None
        self._degraded_doc_ids: set[str] = set()
        self._ingest_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ragflow-ingest",
        )
        if self.app_db is not None:
            try:
                recovered = self.app_db.mark_stale_jobs_failed()
                if recovered > 0:
                    logger.warning(f"RagRuntime: Marked {recovered} stale interrupted ingestion job(s) failed.")
            except Exception as exc:
                logger.warning(f"RagRuntime: Failed recovering stale ingestion jobs: {exc}")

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

    def _get_sparse_doc_chunks(self, doc_id: str) -> List[DocumentChunk]:
        targeted = getattr(self.sparse_retriever, "get_chunks_for_docs", None)
        if callable(targeted):
            resolved = targeted([doc_id])
            if isinstance(resolved, dict):
                return list(resolved.values())
        registry = self._get_chunk_registry()
        return [c for c in registry.values() if c.metadata.doc_id == doc_id]

    def _get_sparse_doc_counts(self) -> Dict[str, int]:
        fn = getattr(self.sparse_retriever, "get_doc_chunk_counts", None)
        if callable(fn):
            resolved = fn()
            if isinstance(resolved, dict):
                return {str(k): int(v) for k, v in resolved.items()}
        registry = self._get_chunk_registry()
        counts: Dict[str, int] = {}
        for chunk in registry.values():
            d_id = chunk.metadata.doc_id
            counts[d_id] = counts.get(d_id, 0) + 1
        return counts

    def is_document_in_sync(
        self,
        doc_id: str,
        *,
        expected_chunks: Optional[int] = None,
    ) -> bool:
        """O(1) single-document parity check without scrolling the full Qdrant collection."""
        if doc_id in self._degraded_doc_ids:
            return False
        sparse_count = self._get_sparse_doc_counts().get(doc_id)
        if sparse_count is None:
            sparse_count = 0
        if expected_chunks is not None and sparse_count != expected_chunks:
            return False
        vec_count = self._count_vector_doc_chunks(doc_id)
        if vec_count is None:
            return not self._degraded
        return vec_count == sparse_count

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
        doc_chunks = self._get_sparse_doc_chunks(doc_id)
        if not doc_chunks:
            return None
        if not all(c.metadata.checksum == checksum for c in doc_chunks):
            return None
        vector_count = self._count_vector_doc_chunks(doc_id)
        if vector_count is not None and vector_count != len(doc_chunks):
            logger.warning(
                f"RagRuntime: Index count mismatch for doc '{doc_id[:10]}' "
                f"(qdrant={vector_count}, sparse={len(doc_chunks)}); forcing re-ingestion"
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
        prior_bm25_chunks = [
            c.model_copy(deep=True)
            for c in self._get_sparse_doc_chunks(doc_id)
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
            self._invalidate_retrieval_cache()
            self.metrics.inc("ingest_failures_total")
            raise

        self._degraded_doc_ids.discard(doc_id)
        if self._degraded and not self._degraded_doc_ids:
            parity = self.check_index_parity()
            if not parity["mismatched_docs"]:
                self._degraded = False
                self._degraded_reason = None
        self._invalidate_retrieval_cache()
        self.metrics.inc("ingest_commits_total")
        return count

    def _invalidate_retrieval_cache(self) -> None:
        with self._cache_lock:
            self._corpus_generation += 1
            self._retrieval_cache.clear()

    def _cached_retrieve(
        self,
        question: str,
        access_scope: Optional[AccessScope],
    ) -> HybridRetrievalOutput:
        """Retrieve with a generation-stamped bounded TTL cache to avoid duplicate CPU reranks."""
        ttl = float(getattr(self.settings, "RETRIEVAL_CACHE_TTL_SECONDS", 300.0))
        max_entries = int(getattr(self.settings, "RETRIEVAL_CACHE_MAX_SIZE", 128))
        engine = self.rag_pipeline.retrieval_engine
        norm_q = " ".join(question.strip().split())

        if ttl <= 0 or max_entries <= 0:
            if access_scope is not None:
                return engine.retrieve(question, access_scope=access_scope)
            return engine.retrieve(question)

        scope_key = (
            (
                access_scope.user_id,
                access_scope.scope,
                tuple(sorted(access_scope.doc_ids)) if access_scope.doc_ids is not None else None,
            )
            if access_scope is not None
            else None
        )
        with self._cache_lock:
            gen_snapshot = self._corpus_generation
            key = (gen_snapshot, norm_q, scope_key, self.enable_reranking)
            cached = self._retrieval_cache.get(key)
            if cached is not None:
                ts, out = cached
                if (time.monotonic() - ts) <= ttl:
                    self._retrieval_cache.move_to_end(key)
                    self.metrics.inc("rag_cache_hits_total")
                    return out
                self._retrieval_cache.pop(key, None)

        self.metrics.inc("rag_cache_misses_total")
        if access_scope is not None:
            fresh = engine.retrieve(question, access_scope=access_scope)
        else:
            fresh = engine.retrieve(question)

        with self._cache_lock:
            if self._corpus_generation == gen_snapshot:
                self._retrieval_cache[key] = (time.monotonic(), fresh)
                self._retrieval_cache.move_to_end(key)
                while len(self._retrieval_cache) > max_entries:
                    self._retrieval_cache.popitem(last=False)
        return fresh

    def _resolve_cli_owner_id(self, owner_email: Optional[str]) -> Optional[str]:
        if self.app_db is None:
            return None
        if owner_email:
            user = self.app_db.get_user_by_email(owner_email)
            if user is None:
                raise ValueError(f"Owner user '{owner_email}' was not found in app database.")
            return user.id
        return self.app_db.ensure_system_user().id

    def _persist_retained_source(self, src_path: Path, doc_id: str, file_name: str) -> Optional[str]:
        """Archive a local copy inside `upload_dir` when RETAIN_SOURCE_FILES is enabled."""
        if not bool(getattr(self.settings, "RETAIN_SOURCE_FILES", True)):
            return None
        resolved_upload = self.upload_dir.resolve()
        src_resolved = src_path.resolve()
        try:
            rel = src_resolved.relative_to(resolved_upload)
            return rel.as_posix()
        except ValueError:
            pass

        obj_dir = resolved_upload / "objects" / doc_id
        obj_dir.mkdir(parents=True, exist_ok=True)
        dest = obj_dir / file_name
        tmp_dest = obj_dir / f".{file_name}.tmp"
        shutil.copy2(src_resolved, tmp_dest)
        tmp_dest.replace(dest)
        return dest.relative_to(resolved_upload).as_posix()

    def _resolve_stored_source(self, source_path: Optional[str]) -> Optional[Path]:
        if not source_path:
            return None
        resolved_upload = self.upload_dir.resolve()
        candidate = (resolved_upload / source_path).resolve()
        try:
            candidate.relative_to(resolved_upload)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def _unlink_stored_source(self, source_path: Optional[str]) -> None:
        resolved = self._resolve_stored_source(source_path)
        if resolved is None:
            return
        try:
            resolved.unlink()
            parent = resolved.parent
            if parent.parent == self.upload_dir.resolve() / "objects" and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass

    def resolve_retained_source_path(
        self,
        doc_id: str,
        *,
        actor_id: Optional[str] = None,
        actor_role: str = "user",
    ) -> tuple[Any, Path]:
        """Validate access and resolve the retained source file for download or re-indexing."""
        self._ensure_open()
        if self.app_db is None:
            raise DocumentNotFoundError("Document catalog is not available.")
        rec = self.app_db.get_document(doc_id)
        if rec is None:
            raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")
        if (
            rec.visibility == "private"
            and actor_id is not None
            and rec.owner_id != actor_id
            and actor_role != "admin"
        ):
            raise DocumentForbiddenError("Access denied to this document.")
        resolved = self._resolve_stored_source(rec.source_path)
        if resolved is None:
            raise FileNotFoundError(
                f"Source file for document '{rec.file_name}' is not retained or missing from disk."
            )
        return rec, resolved

    def _prepare_chunks_for_source(
        self,
        source_file: Path,
        *,
        target_doc_id: str,
        tenant_id: Optional[str] = None,
        visibility: Optional[str] = None,
        allowed_base_dir: Optional[Path] = None,
    ) -> Optional[List[DocumentChunk]]:
        """Parse/embed a file, allowing retained-object re-indexing with stable doc_id & chunk_ids."""
        if allowed_base_dir is not None and hasattr(self.ingestion_pipeline, "_base_validator"):
            from ragflow.pipelines._shared import PARSER_MAP, prepare_chunks_for_file

            orig_validator = self.ingestion_pipeline._base_validator
            retained_validator = PathValidator(
                allowed_base_dir=allowed_base_dir,
                allowed_extensions=set(getattr(orig_validator, "allowed_extensions", set(PARSER_MAP.keys()))),
                max_file_size_mb=self.settings.MAX_FILE_SIZE_MB,
            )
            chunks = prepare_chunks_for_file(
                file_path=source_file,
                base_validator=retained_validator,
                splitter=self.ingestion_pipeline.splitter,
                embedder=self.ingestion_pipeline.embedder,
                batch_size=self.ingestion_pipeline.batch_size,
                tenant_id=tenant_id,
                visibility=visibility,
            )
        else:
            chunks = self._prepare_chunks_outside_write_lock(
                source_file,
                tenant_id=tenant_id,
                visibility=visibility,
            )

        if not chunks:
            return chunks
        for c in chunks:
            if c.metadata.doc_id != target_doc_id:
                c.metadata.doc_id = target_doc_id
                unique_key = (
                    f"{target_doc_id}:{c.metadata.checksum}:{c.metadata.chunk_index}:{c.content}"
                )
                c.chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_key))
        return chunks

    def reindex_document(
        self,
        doc_id: str,
        *,
        actor_id: Optional[str] = None,
        actor_role: str = "user",
    ) -> IngestionOutcome:
        """Re-parse, re-embed, and re-commit a document from its retained source file."""
        self._ensure_open()
        with self._ingest_prepare_lock:
            self._ensure_open()
            rec, source_path = self.resolve_retained_source_path(
                doc_id,
                actor_id=actor_id,
                actor_role=actor_role,
            )
            if (
                actor_id is not None
                and rec.visibility == "shared"
                and rec.owner_id != actor_id
                and actor_role != "admin"
            ):
                raise DocumentForbiddenError(
                    "Only the document owner or an admin can re-index this shared document."
                )

            checksum = PathValidator.compute_sha256(source_path)
            file_size_bytes = source_path.stat().st_size
            prepared_chunks = self._prepare_chunks_for_source(
                source_path,
                target_doc_id=doc_id,
                tenant_id=rec.owner_id,
                visibility=rec.visibility,
                allowed_base_dir=self.upload_dir.resolve(),
            )
            if prepared_chunks is not None and not prepared_chunks:
                raise EmptyDocumentError(
                    f"No extractable text found in '{rec.file_name}'."
                )

            with self._rw_lock.write_lock():
                self._ensure_open()
                try:
                    count = self._ingest_with_recovery(
                        source_path,
                        doc_id,
                        tenant_id=rec.owner_id,
                        visibility=rec.visibility,
                        prepared_chunks=prepared_chunks,
                    )
                except Exception:
                    if self.app_db is not None and self._degraded:
                        self.app_db.set_document_status(doc_id, "degraded")
                    raise
                if count <= 0:
                    raise EmptyDocumentError(
                        f"No extractable text found in '{rec.file_name}'."
                    )
                if self.app_db is not None:
                    self.app_db.upsert_document(
                        doc_id=doc_id,
                        owner_id=rec.owner_id,
                        visibility=rec.visibility,
                        file_name=rec.file_name,
                        checksum=checksum,
                        file_size_bytes=file_size_bytes,
                        chunk_count=count,
                        status="ready",
                        source_path=rec.source_path,
                    )
                return IngestionOutcome(
                    file_name=rec.file_name,
                    doc_id=doc_id,
                    checksum=checksum,
                    chunks_indexed=count,
                    skipped_unchanged=False,
                )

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
            if prepared_chunks is not None and not prepared_chunks:
                raise EmptyDocumentError(
                    f"No extractable text found in '{resolved.name}'. "
                    "If this is a scanned or image-only PDF, run OCR before uploading."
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
                if count <= 0:
                    raise EmptyDocumentError(
                        f"No extractable text found in '{resolved.name}'. "
                        "If this is a scanned or image-only PDF, run OCR before uploading."
                    )
                if self.app_db is not None and owner_id is not None:
                    existing_doc = self.app_db.get_document(doc_id)
                    retained_rel = self._persist_retained_source(resolved, doc_id, resolved.name)
                    self.app_db.upsert_document(
                        doc_id=doc_id,
                        owner_id=existing_doc.owner_id if existing_doc else owner_id,
                        visibility=existing_doc.visibility if existing_doc else visibility,
                        file_name=resolved.name,
                        checksum=checksum,
                        file_size_bytes=file_size_bytes,
                        chunk_count=count,
                        status="ready",
                        source_path=retained_rel,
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
        _allow_closing: bool = False,
    ) -> IngestionOutcome:
        """Ingest a staged upload without holding the read/write lock during parse and embed."""
        check_open = self._ensure_not_closed if _allow_closing else self._ensure_open
        check_open()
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
                check_open()
                if canonical_path.is_symlink():
                    raise SecurityError(f"Invalid upload target path for '{original_filename}'")
                doc_id = PathValidator.compute_doc_id(canonical_path)

                with self._rw_lock.read_lock():
                    check_open()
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

                retain_source = bool(getattr(self.settings, "RETAIN_SOURCE_FILES", True))
                retained_rel = (
                    canonical_path.relative_to(self.upload_dir.resolve()).as_posix()
                    if retain_source
                    else None
                )
                backup_path = canonical_path.with_name(f".{canonical_path.name}.bak")
                if canonical_path.exists():
                    canonical_path.replace(backup_path)

                ingestion_committed = False
                try:
                    staged_path.replace(canonical_path)
                    # Parse, split, and embed OUTSIDE _rw_lock.write_lock() so queries stay unblocked.
                    prepared_chunks = self._prepare_chunks_outside_write_lock(
                        canonical_path,
                        tenant_id=owner_id or "default",
                        visibility=visibility,
                    )
                    if prepared_chunks is not None and not prepared_chunks:
                        raise EmptyDocumentError(
                            f"No extractable text found in '{original_filename}'. "
                            "If this is a scanned or image-only PDF, run OCR before uploading."
                        )

                    with self._rw_lock.write_lock():
                        check_open()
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

                        if count <= 0:
                            raise EmptyDocumentError(
                                f"No extractable text found in '{original_filename}'. "
                                "If this is a scanned or image-only PDF, run OCR before uploading."
                            )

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
                                    source_path=retained_rel,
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

                        ingestion_committed = True
                        return IngestionOutcome(
                            file_name=original_filename,
                            doc_id=doc_id,
                            checksum=checksum,
                            chunks_indexed=count,
                            skipped_unchanged=False,
                        )
                finally:
                    if ingestion_committed:
                        if backup_path.exists():
                            try:
                                backup_path.unlink()
                            except OSError:
                                pass
                        if not retain_source and canonical_path.exists():
                            try:
                                canonical_path.unlink()
                            except OSError:
                                pass
                    else:
                        if canonical_path.exists():
                            try:
                                canonical_path.unlink()
                            except OSError:
                                pass
                        if backup_path.exists():
                            try:
                                backup_path.replace(canonical_path)
                            except OSError:
                                pass
        finally:
            if staged_path.exists():
                try:
                    staged_path.unlink()
                except OSError:
                    pass

    def submit_upload_job(
        self,
        staged_path: Path,
        original_filename: str,
        *,
        owner_id: str,
        visibility: str = "shared",
        actor_role: str = "user",
    ) -> IngestionJobRecord:
        """Queue a staged upload for durable background ingestion and return its job record."""
        self._ensure_open()
        if self.app_db is None:
            raise RuntimeError("Application database is required for async ingestion jobs.")
        if visibility not in {"shared", "private"}:
            raise ValueError(f"Invalid visibility '{visibility}'. Must be 'shared' or 'private'.")
        if (
            not original_filename
            or original_filename in {".", ".."}
            or "/" in original_filename
            or "\\" in original_filename
            or Path(original_filename).name != original_filename
        ):
            raise SecurityError(f"Invalid upload target path for '{original_filename}'")

        scope_dir = (
            self.upload_dir / "shared"
            if visibility == "shared"
            else self.upload_dir / "private" / owner_id
        ).resolve()
        scope_dir.mkdir(parents=True, exist_ok=True)
        canonical_path = scope_dir / original_filename
        if canonical_path.parent != scope_dir:
            raise SecurityError(f"Invalid upload target path for '{original_filename}'")
        doc_id = PathValidator.compute_doc_id(canonical_path)

        existing_doc = self.app_db.get_document(doc_id)
        if (
            existing_doc is not None
            and existing_doc.visibility == "shared"
            and existing_doc.owner_id != owner_id
            and actor_role != "admin"
        ):
            raise DocumentForbiddenError(
                "Only the document owner or an admin can overwrite this shared document."
            )

        job_id = str(uuid.uuid4())
        jobs_dir = self.upload_dir.resolve() / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        job_stage = jobs_dir / f"{job_id}{Path(original_filename).suffix.lower()}"
        staged_path.replace(job_stage)

        try:
            job = self.app_db.create_ingestion_job(
                job_id=job_id,
                doc_id=doc_id,
                owner_id=owner_id,
                visibility=visibility,
                file_name=original_filename,
                status="queued",
            )
            self._ingest_executor.submit(
                self._run_upload_job,
                job_id,
                job_stage,
                original_filename,
                owner_id=owner_id,
                visibility=visibility,
                actor_role=actor_role,
            )
        except Exception:
            if job_stage.exists():
                try:
                    job_stage.unlink()
                except OSError:
                    pass
            raise
        return job

    def _run_upload_job(
        self,
        job_id: str,
        job_stage: Path,
        original_filename: str,
        *,
        owner_id: str,
        visibility: str,
        actor_role: str,
    ) -> None:
        if self.app_db is None:
            return
        try:
            self.app_db.update_ingestion_job(job_id, status="processing")
            outcome = self.ingest_uploaded_file(
                job_stage,
                original_filename,
                owner_id=owner_id,
                visibility=visibility,
                actor_role=actor_role,
                _allow_closing=True,
            )
            self.app_db.update_ingestion_job(
                job_id,
                status="ready",
                chunks_indexed=outcome.chunks_indexed,
                skipped_unchanged=outcome.skipped_unchanged,
                error_message=None,
            )
        except Exception as exc:
            logger.error(f"RagRuntime: Async ingestion job '{job_id}' failed: {exc}")
            try:
                self.app_db.update_ingestion_job(
                    job_id,
                    status="failed",
                    error_message=str(exc),
                )
            except Exception:
                pass
        finally:
            if job_stage.exists():
                try:
                    job_stage.unlink()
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

            prior_bm25_chunks = [
                c.model_copy(deep=True)
                for c in self._get_sparse_doc_chunks(doc_id)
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
            if self._degraded and not self._degraded_doc_ids:
                parity = self.check_index_parity()
                if not parity["mismatched_docs"]:
                    self._degraded = False
                    self._degraded_reason = None

            if self.app_db is not None:
                try:
                    self.app_db.delete_document(doc_id)
                except Exception as db_exc:
                    self._degraded = True
                    self._degraded_doc_ids.add(doc_id)
                    self._degraded_reason = (
                        f"SQLite catalog delete failed for doc '{doc_id[:10]}' after index purge: {db_exc}"
                    )
                    logger.critical(self._degraded_reason)
                    try:
                        self.app_db.set_document_status(doc_id, "degraded")
                    except Exception:
                        pass
                    self._invalidate_retrieval_cache()
                    raise
            if doc_record is not None:
                self._unlink_stored_source(doc_record.source_path)
            self._invalidate_retrieval_cache()
            return True

    def _get_overview_chunks(
        self,
        question: str,
        access_scope: Optional[AccessScope],
    ) -> Dict[str, List[DocumentChunk]]:
        """Fetch only the candidate documents' chunks needed for overview assembly."""
        targeted = getattr(self.sparse_retriever, "get_chunks_for_docs", None)
        if self.app_db is not None and callable(targeted) and access_scope is not None:
            vis_arg = None if access_scope.scope == "all" else access_scope.scope
            records = (
                self.app_db.list_accessible_documents(access_scope.user_id, visibility=vis_arg)
                if access_scope.user_id is not None
                else []
            )
            if access_scope.doc_ids is not None:
                allowed_ids = set(access_scope.doc_ids)
                records = [r for r in records if r.doc_id in allowed_ids]
            else:
                named = [r for r in records if _matches_overview_filename(question, r.file_name)]
                if named:
                    records = named
            records.sort(key=lambda r: (r.file_name, r.doc_id))
            target_ids = [r.doc_id for r in records[:16]]
            if not target_ids:
                return {}
            fetched = targeted(target_ids)
            by_doc: Dict[str, List[DocumentChunk]] = {}
            for chunk in fetched.values():
                if chunk_is_accessible(chunk, access_scope):
                    by_doc.setdefault(chunk.metadata.doc_id, []).append(chunk)
            return by_doc

        registry = self._get_chunk_registry()
        by_doc = {}
        for chunk in registry.values():
            if not chunk_is_accessible(chunk, access_scope):
                continue
            by_doc.setdefault(chunk.metadata.doc_id, []).append(chunk)
        return by_doc

    def _prepare_overview(
        self,
        question: str,
        access_scope: Optional[AccessScope],
        *,
        generation_question: Optional[str] = None,
    ) -> tuple[bool, Optional[str], Optional[str], List[Any], List[str]]:
        """Assemble grounded overview prompt across all scoped docs or mentioned filenames."""
        by_doc = self._get_overview_chunks(question, access_scope)

        if not by_doc:
            return False, None, None, [], []

        sorted_docs = sorted(
            by_doc.values(),
            key=lambda chunks: (chunks[0].metadata.file_name, chunks[0].metadata.doc_id),
        )
        for doc_chunks in sorted_docs:
            doc_chunks.sort(key=lambda c: (c.metadata.chunk_index, c.chunk_id))

        # Target specific file(s) if explicitly named in the overview question and no explicit doc_ids set.
        if access_scope is None or access_scope.doc_ids is None:
            named_docs = [
                dc for dc in sorted_docs if _matches_overview_filename(question, dc[0].metadata.file_name)
            ]
            if named_docs:
                sorted_docs = named_docs

        max_chunks = 16
        max_tokens = 3000
        selected: List[DocumentChunk] = []
        selected_ids: set[str] = set()
        running_tokens = 0

        # Build per-document sample ordering: spread across start/middle/end for 1-2 docs,
        # and sequential from index 0 (guaranteeing chunk 0 from every doc first!) for larger corpora.
        per_doc_order: List[List[DocumentChunk]] = []
        for doc_chunks in sorted_docs:
            if len(sorted_docs) <= 2 and len(doc_chunks) >= 4:
                n = len(doc_chunks)
                spread_idxs = [0, n // 2, n - 1]
                ordered = [doc_chunks[i] for i in dict.fromkeys(spread_idxs)]
                ordered.extend(c for i, c in enumerate(doc_chunks) if i not in spread_idxs)
                per_doc_order.append(ordered)
            else:
                per_doc_order.append(doc_chunks)

        max_len = max(len(d) for d in per_doc_order)
        for layer in range(max_len):
            for doc_ordered in per_doc_order:
                if layer >= len(doc_ordered):
                    continue
                candidate = doc_ordered[layer]
                if candidate.chunk_id in selected_ids:
                    continue
                cand_tokens = max(1, int(candidate.metadata.token_count or len(candidate.content.split())))
                # Always allow at least 1 chunk per document up to max_chunks; cap extras by token budget.
                if len(selected) >= max_chunks:
                    break
                if layer > 0 and running_tokens + cand_tokens > max_tokens:
                    continue
                selected.append(candidate)
                selected_ids.add(candidate.chunk_id)
                running_tokens += cand_tokens
            if len(selected) >= max_chunks:
                break

        context_block, citations, context_used = build_grounded_context(
            [RetrievalResult(chunk=c, similarity_score=1.0) for c in selected]
        )
        doc_names = ", ".join(doc_chunks[0].metadata.file_name for doc_chunks in sorted_docs)
        system_instruction = GROUNDING_SYSTEM_PROMPT.format(context_blocks=context_block)
        instruction_line = (
            f"\nFollow-up Instruction: {generation_question.strip()}"
            if generation_question
            and generation_question.strip()
            and generation_question.strip() != question.strip()
            else ""
        )
        prompt = (
            f"Indexed Documents in Scope: {doc_names}\n\n"
            f"User Request: {question}{instruction_line}\n\n"
            "Provide a clear, structured overview summarizing each document's main subject and key topics "
            "using ONLY the reference context, citing sources as [Source: <filename>, Page: <N>]."
        )
        return True, prompt, system_instruction, citations, context_used

    def _query_overview(
        self,
        question: str,
        access_scope: Optional[AccessScope],
        *,
        generation_question: Optional[str] = None,
    ) -> RAGResponse:
        """Answer document/corpus overview requests using earliest scoped chunks per document."""
        start_time = time.perf_counter()
        found, prompt, system_instruction, citations, context_used = self._prepare_overview(
            question,
            access_scope,
            generation_question=generation_question,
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
        generation_question: Optional[str] = None,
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
            self.metrics.inc("rag_queries_total")
            if is_overview_query(question):
                self.metrics.inc("rag_overview_queries_total")
                evidence_found, prompt, system_instruction, citations, context_used = (
                    self._prepare_overview(
                        question,
                        access_scope,
                        generation_question=generation_question,
                    )
                )
            elif (
                hasattr(self.rag_pipeline, "build_prompt_from_retrieval")
                and hasattr(self.rag_pipeline, "retrieval_engine")
                and "prepare_prompt" not in getattr(self.rag_pipeline, "__dict__", {})
            ):
                retrieval_out = self._cached_retrieve(question, access_scope)
                (
                    evidence_found,
                    prompt,
                    system_instruction,
                    citations,
                    context_used,
                    scores,
                ) = self.rag_pipeline.build_prompt_from_retrieval(
                    question,
                    retrieval_out,
                    generation_query=generation_question,
                )
            elif hasattr(self.rag_pipeline, "prepare_prompt"):
                prep_kwargs: Dict[str, Any] = {"access_scope": access_scope}
                if self._supports_kwarg(self.rag_pipeline.prepare_prompt, "generation_query"):
                    prep_kwargs["generation_query"] = generation_question
                (
                    evidence_found,
                    prompt,
                    system_instruction,
                    citations,
                    context_used,
                    scores,
                    _retrieval_out,
                ) = self.rag_pipeline.prepare_prompt(question, **prep_kwargs)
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
            self.metrics.inc("rag_evidence_rejections_total")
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
        generation_question: Optional[str] = None,
    ) -> RAGResponse:
        """Execute a grounded RAG query under the shared read lock."""
        resp, _ = self.query_with_details(
            question,
            access_scope=access_scope,
            generation_question=generation_question,
        )
        return resp

    def query_with_details(
        self,
        question: str,
        *,
        access_scope: Optional[AccessScope] = None,
        generation_question: Optional[str] = None,
    ) -> tuple[RAGResponse, Optional[HybridRetrievalOutput]]:
        """Execute a grounded RAG query and return both RAGResponse and request-local telemetry."""
        self._ensure_open()
        t0 = time.perf_counter()
        with self._rw_lock.read_lock():
            self._ensure_open()
            self.metrics.inc("rag_queries_total")
            if is_overview_query(question):
                self.metrics.inc("rag_overview_queries_total")
                ov_resp = self._query_overview(
                    question,
                    access_scope,
                    generation_question=generation_question,
                )
                if not ov_resp.evidence_found:
                    self.metrics.inc("rag_evidence_rejections_total")
                return ov_resp, None
            if (
                hasattr(self.rag_pipeline, "build_prompt_from_retrieval")
                and hasattr(self.rag_pipeline, "retrieval_engine")
                and "query_with_details" not in getattr(self.rag_pipeline, "__dict__", {})
            ):
                retrieval_out = self._cached_retrieve(question, access_scope)
                (
                    evidence_found,
                    prompt,
                    system_instruction,
                    citations,
                    context_used,
                    scores,
                ) = self.rag_pipeline.build_prompt_from_retrieval(
                    question,
                    retrieval_out,
                    generation_query=generation_question,
                )
                if not evidence_found or prompt is None:
                    self.metrics.inc("rag_evidence_rejections_total")
                    latency = round((time.perf_counter() - t0) * 1000, 2)
                    return (
                        RAGResponse(
                            query=question,
                            answer=NO_EVIDENCE_ANSWER,
                            citations=[],
                            context_used=[],
                            retrieval_scores=scores,
                            telemetry=TokenTelemetry(latency_ms=latency),
                            evidence_found=False,
                        ),
                        retrieval_out,
                    )
                llm = getattr(self.rag_pipeline, "llm_client", self.llm_client)
                answer, telemetry = llm.generate(prompt=prompt, system_instruction=system_instruction)
                telemetry.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                return (
                    RAGResponse(
                        query=question,
                        answer=answer,
                        citations=citations,
                        context_used=context_used,
                        retrieval_scores=scores,
                        telemetry=telemetry,
                        evidence_found=True,
                    ),
                    retrieval_out,
                )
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
        """List currently indexed unique documents from the shared sparse catalog."""
        self._ensure_open()
        with self._rw_lock.read_lock():
            self._ensure_open()
            stats_fn = getattr(self.sparse_retriever, "list_document_stats", None)
            if callable(stats_fn):
                return list(stats_fn())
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

    def _ensure_not_closed(self) -> None:
        if self._closed:
            raise RuntimeClosedError("RagRuntime has already been closed.")

    def close(self) -> None:
        """
        Gracefully reject new operations, wait for in-flight readers/writers to finish,
        and idempotently close stateful resources such as QdrantLocalStore.
        """
        with self._close_lock:
            if self._closed:
                return
            # Immediately reject new incoming operations before draining background workers & _rw_lock
            self._closing = True
            self._ready = False

        # Wait for queued/running async ingestion jobs to finish cleanly before closing stores
        self._ingest_executor.shutdown(wait=True, cancel_futures=False)

        with self._rw_lock.write_lock():
            with self._close_lock:
                if self._closed:
                    return
                self._closed = True
                close_fn = getattr(self.vector_store, "close", None)
                if callable(close_fn):
                    close_fn()
                sparse_close = getattr(self.sparse_retriever, "close", None)
                if callable(sparse_close):
                    try:
                        sparse_close()
                    except Exception:
                        pass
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
    if created_store:
        mode = cfg.VECTOR_STORE_MODE.strip().lower()
        if mode == "local":
            active_store: VectorStore = QdrantLocalStore(
                storage_path=cfg.qdrant_path,
                collection_name=cfg.QDRANT_COLLECTION_NAME,
            )
        elif mode == "remote":
            active_store = QdrantRemoteStore(
                url=cfg.QDRANT_URL,
                api_key=cfg.QDRANT_API_KEY or None,
                collection_name=cfg.QDRANT_COLLECTION_NAME,
                timeout=cfg.QDRANT_TIMEOUT_SECONDS,
            )
        else:
            raise ValueError(
                f"Unsupported VECTOR_STORE_MODE '{cfg.VECTOR_STORE_MODE}'. Expected 'local' or 'remote'."
            )
    else:
        assert vector_store is not None
        active_store = vector_store

    created_sparse = sparse_retriever is None
    active_sparse_ref: Optional[SparseRetriever] = None
    try:
        active_embedder = embedder or FastEmbedService(model_name=cfg.EMBEDDING_MODEL_NAME)
        if warmup:
            _ = active_embedder.embed_query("warmup")

        if created_sparse:
            sparse_mode = cfg.SPARSE_BACKEND.strip().lower()
            if sparse_mode == "sqlite_fts5":
                active_sparse: SparseRetriever = SQLiteFTS5Retriever(storage_path=cfg.bm25_path)
            elif sparse_mode in {"bm25", "bm25_json"}:
                active_sparse = BM25Retriever(
                    k1=cfg.BM25_K1,
                    b=cfg.BM25_B,
                    storage_path=cfg.bm25_path,
                )
            else:
                raise ValueError(
                    f"Unsupported SPARSE_BACKEND '{cfg.SPARSE_BACKEND}'. "
                    "Expected 'sqlite_fts5' or 'bm25_json'."
                )
            active_sparse_ref = active_sparse
        else:
            assert sparse_retriever is not None
            active_sparse = sparse_retriever
            active_sparse_ref = active_sparse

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
        if created_sparse and active_sparse_ref is not None:
            sparse_close = getattr(active_sparse_ref, "close", None)
            if callable(sparse_close):
                try:
                    sparse_close()
                except Exception:
                    pass
        if created_db:
            try:
                active_db.close()
            except Exception:
                pass
        raise
