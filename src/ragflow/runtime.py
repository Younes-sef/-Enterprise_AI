"""Application composition root managing shared ragFlow runtime lifecycle."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from loguru import logger

from ragflow.config import Settings, settings as default_settings
from ragflow.core.models import RAGResponse
from ragflow.interfaces.contracts import (
    EmbeddingService,
    LLMClient,
    Reranker,
    SparseRetriever,
    StructuralSplitter,
    VectorStore,
)
from ragflow.pipelines.advanced_rag import AdvancedRAGPipeline
from ragflow.pipelines.hybrid_ingestion import HybridIngestionPipeline
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.llms.factory import get_llm_client
from ragflow.services.rerankers.cross_encoder_reranker import CrossEncoderReranker
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.retrieval.context_expander import SiblingWindowContextExpander
from ragflow.services.retrieval.hybrid_engine import HybridRetrievalEngine
from ragflow.services.security.validator import PathValidator, SecurityError
from ragflow.services.splitters.structure_splitter import StructureAwareSplitter
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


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

        self._rw_lock = _ReadWriteLock()
        self._closed = False
        self._ready = True

    @property
    def is_ready(self) -> bool:
        """Return True when runtime components are initialized and not closed."""
        return self._ready and not self._closed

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

    def _unchanged_chunk_count(self, doc_id: str, checksum: str) -> Optional[int]:
        """Return existing chunk count if `doc_id` is already indexed with `checksum`."""
        registry = self._get_chunk_registry()
        doc_chunks = [c for c in registry.values() if c.metadata.doc_id == doc_id]
        if not doc_chunks:
            return None
        if all(c.metadata.checksum == checksum for c in doc_chunks):
            return len(doc_chunks)
        return None

    def ingest_file(self, file_path: str | Path) -> IngestionOutcome:
        """Thread-safely ingest a local file, skipping redundant work when unchanged."""
        self._ensure_open()
        resolved = Path(file_path).resolve()
        checksum = PathValidator.compute_sha256(resolved)
        doc_id = PathValidator.compute_doc_id(resolved)

        with self._rw_lock.write_lock():
            existing_count = self._unchanged_chunk_count(doc_id, checksum)
            if existing_count is not None:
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

            count = self.ingestion_pipeline.ingest_file(resolved)
            return IngestionOutcome(
                file_name=resolved.name,
                doc_id=doc_id,
                checksum=checksum,
                chunks_indexed=count,
                skipped_unchanged=False,
            )

    def ingest_uploaded_file(self, staged_path: Path, original_filename: str) -> IngestionOutcome:
        """Ingest a staged upload under canonical name and remove temporary files afterward."""
        self._ensure_open()
        canonical_path = (self.upload_dir / original_filename).resolve()
        if canonical_path.parent != self.upload_dir.resolve():
            raise SecurityError(f"Invalid upload target path for '{original_filename}'")

        checksum = PathValidator.compute_sha256(staged_path)
        doc_id = PathValidator.compute_doc_id(canonical_path)

        try:
            with self._rw_lock.write_lock():
                existing_count = self._unchanged_chunk_count(doc_id, checksum)
                if existing_count is not None:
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
                    count = self.ingestion_pipeline.ingest_file(canonical_path)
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

    def query(self, question: str) -> RAGResponse:
        """Execute a grounded RAG query under the shared read lock."""
        self._ensure_open()
        with self._rw_lock.read_lock():
            return self.rag_pipeline.query(question)

    def list_documents(self) -> List[Dict[str, Any]]:
        """List currently indexed unique documents from the shared sparse chunk registry."""
        self._ensure_open()
        with self._rw_lock.read_lock():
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
        """Return runtime model, provider, configuration, and index statistics."""
        self._ensure_open()
        with self._rw_lock.read_lock():
            indexed_chunks = len(self._get_chunk_registry())
        return {
            "status": "ready" if self.is_ready else "closed",
            "vector_store_mode": self.settings.VECTOR_STORE_MODE,
            "embedding_model": self.settings.EMBEDDING_MODEL_NAME,
            "reranker_model": self.settings.RERANKER_MODEL_NAME,
            "enable_reranking": self.enable_reranking,
            "execution_provider": self.execution_provider,
            "llm_provider": self.settings.LLM_PROVIDER,
            "llm_model": self.settings.LLM_MODEL_NAME,
            "indexed_chunks": indexed_chunks,
        }

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RagRuntime has already been closed.")

    def close(self) -> None:
        """Idempotently close shared stateful resources such as QdrantLocalStore."""
        if self._closed:
            return
        self._closed = True
        self._ready = False
        close_fn = getattr(self.vector_store, "close", None)
        if callable(close_fn):
            close_fn()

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
) -> RagRuntime:
    """
    Construct and warm a shared RagRuntime composition root.

    Guarantees partial initialization cleanup: if any later component or warmup step
    raises after QdrantLocalStore opens, `vector_store.close()` is called before re-raising.
    """
    cfg = app_settings or default_settings
    upload_dir = Path(cfg.UPLOAD_STORAGE_PATH).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(allowed_base_dir).resolve() if allowed_base_dir is not None else upload_dir
    rerank_enabled = cfg.ENABLE_RERANKING if enable_reranking is None else enable_reranking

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
        )
    except Exception:
        if created_store or hasattr(active_store, "close"):
            close_fn = getattr(active_store, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        raise
