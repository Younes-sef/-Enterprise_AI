import atexit
import os
import threading
from pathlib import Path
from typing import List, Optional, Sequence
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from ragflow.config import settings
from ragflow.core.models import ChunkMetadata, DocumentChunk, RetrievalResult
from ragflow.interfaces.contracts import VectorStore
from ragflow.services.security.scope import AccessScope


class QdrantLocalStore(VectorStore):
    """Qdrant Local vector database adapter with idempotent upserts, orphan purging, and refcounted lifecycle."""

    _instances: dict[str, QdrantClient] = {}
    _refcounts: dict[str, int] = {}
    _atexit_registered: bool = False
    _lock = threading.RLock()

    def __init__(
        self,
        storage_path: Path | str | None = None,
        collection_name: str | None = None,
        vector_size: int = 384,  # BAAI/bge-small-en-v1.5 dimension
    ):
        resolved_path = Path(storage_path or settings.qdrant_path).resolve()
        self.storage_path = os.path.normcase(str(resolved_path))
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME
        self.vector_size = vector_size
        self._closed = False

        with QdrantLocalStore._lock:
            if not QdrantLocalStore._atexit_registered:
                atexit.register(QdrantLocalStore.close_all)
                QdrantLocalStore._atexit_registered = True

            # Reuse existing client for the same canonical path within process to respect SQLite lock
            if self.storage_path not in QdrantLocalStore._instances:
                QdrantLocalStore._instances[self.storage_path] = QdrantClient(path=str(resolved_path))
                QdrantLocalStore._refcounts[self.storage_path] = 0

            QdrantLocalStore._refcounts[self.storage_path] = (
                QdrantLocalStore._refcounts.get(self.storage_path, 0) + 1
            )
            self.client = QdrantLocalStore._instances[self.storage_path]
        try:
            self._ensure_collection()
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "QdrantLocalStore":
        if self._closed:
            raise RuntimeError("Cannot enter context on a closed QdrantLocalStore.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Idempotently release this store's reference and close the client if no active owners remain."""
        with QdrantLocalStore._lock:
            if self._closed:
                return
            self._closed = True

            refcount = QdrantLocalStore._refcounts.get(self.storage_path, 0) - 1
            if refcount <= 0:
                QdrantLocalStore._refcounts.pop(self.storage_path, None)
                client = QdrantLocalStore._instances.pop(self.storage_path, None)
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass
            else:
                QdrantLocalStore._refcounts[self.storage_path] = refcount

    @classmethod
    def close_all(cls) -> None:
        """Close all cached QdrantClient instances cleanly."""
        with cls._lock:
            for client in list(cls._instances.values()):
                try:
                    client.close()
                except Exception:
                    pass
            cls._instances.clear()
            cls._refcounts.clear()

    def _ensure_open(self) -> None:
        if self._closed or self.storage_path not in QdrantLocalStore._instances:
            raise RuntimeError("QdrantLocalStore is closed.")

    def _ensure_collection(self) -> None:
        """Create Qdrant collection if not already initialized."""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Idempotently insert or update document chunks."""
        self._ensure_open()
        if not chunks:
            return 0

        points = []
        for chunk in chunks:
            if chunk.embedding is None:
                raise ValueError(f"Chunk '{chunk.chunk_id}' is missing embedding vector.")

            points.append(
                qmodels.PointStruct(
                    id=chunk.chunk_id,
                    vector=chunk.embedding,
                    payload={
                        "content": chunk.content,
                        "metadata": chunk.metadata.model_dump(),
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    def purge_document_chunks(
        self,
        doc_id: str,
        keep_chunk_ids: Sequence[str],
        scroll_batch_size: int = 500,
    ) -> int:
        """Purge all outdated or obsolete chunks for a single document via paginated scroll."""
        self._ensure_open()
        keep_set = set(keep_chunk_ids)

        scroll_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.doc_id",
                    match=qmodels.MatchValue(value=doc_id),
                )
            ]
        )

        # Collect all stale IDs across every scroll page before mutating the collection
        stale_ids: List[str] = []
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=scroll_batch_size,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            for p in points:
                pid = str(p.id)
                if pid not in keep_set:
                    stale_ids.append(pid)

            if next_offset is None or not points:
                break
            offset = next_offset

        for i in range(0, len(stale_ids), scroll_batch_size):
            batch_ids = stale_ids[i : i + scroll_batch_size]
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=qmodels.PointIdsList(points=batch_ids),
                wait=True,
            )
        return len(stale_ids)

    @staticmethod
    def _build_access_filter(access_scope: AccessScope) -> qmodels.Filter:
        shared_conds = [
            qmodels.FieldCondition(
                key="metadata.extra.visibility",
                match=qmodels.MatchValue(value="shared"),
            ),
            # Preserve legacy CLI/Phase 01-04 chunks lacking metadata.extra.visibility
            qmodels.IsEmptyCondition(
                is_empty=qmodels.PayloadField(key="metadata.extra.visibility")
            ),
        ]
        if access_scope.scope == "shared":
            return qmodels.Filter(should=shared_conds)

        user_id = access_scope.user_id or "__none__"
        private_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.extra.visibility",
                    match=qmodels.MatchValue(value="private"),
                ),
                qmodels.FieldCondition(
                    key="metadata.tenant_id",
                    match=qmodels.MatchValue(value=user_id),
                ),
            ]
        )
        if access_scope.scope == "private":
            return private_filter

        return qmodels.Filter(should=[*shared_conds, private_filter])

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: float = 0.0,
        access_scope: Optional[AccessScope] = None,
    ) -> List[RetrievalResult]:
        """Execute vector similarity search with threshold filtering and optional access scope."""
        self._ensure_open()
        query_filter = (
            self._build_access_filter(access_scope) if access_scope is not None else None
        )
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold if score_threshold > 0.0 else None,
            with_payload=True,
        ).points

        retrieval_results: List[RetrievalResult] = []
        for hit in results:
            payload = hit.payload or {}
            metadata_dict = payload.get("metadata", {})
            content = payload.get("content", "")

            metadata = ChunkMetadata(**metadata_dict)
            chunk = DocumentChunk(
                chunk_id=str(hit.id),
                content=content,
                metadata=metadata,
            )
            # Normalize Cosine distance score [-1.0, 1.0] to [0.0, 1.0]
            norm_score = max(0.0, min(1.0, float(hit.score)))
            retrieval_results.append(
                RetrievalResult(chunk=chunk, similarity_score=norm_score)
            )

        return retrieval_results

    def count_document_chunks(self, doc_id: str) -> int:
        """Count vectors currently stored in Qdrant for a specific doc_id."""
        self._ensure_open()
        count_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.doc_id",
                    match=qmodels.MatchValue(value=doc_id),
                )
            ]
        )
        return int(
            self.client.count(
                collection_name=self.collection_name,
                count_filter=count_filter,
                exact=True,
            ).count
        )

    def get_doc_chunk_counts(self, scroll_batch_size: int = 500) -> dict[str, int]:
        """Return per-document vector counts across the collection via paginated scroll."""
        self._ensure_open()
        counts: dict[str, int] = {}
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=scroll_batch_size,
                offset=offset,
                with_payload=["metadata.doc_id"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                meta = payload.get("metadata") or {}
                doc_id = meta.get("doc_id")
                if doc_id:
                    counts[doc_id] = counts.get(doc_id, 0) + 1
            if next_offset is None or not points:
                break
            offset = next_offset
        return counts
