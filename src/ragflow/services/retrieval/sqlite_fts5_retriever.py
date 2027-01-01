"""
Incremental multi-worker-safe SQLite FTS5 sparse lexical retriever.

Replaces full-corpus JSON rewrites with O(doc_chunks) SQLite WAL transactions,
true SQL-level pre-top_k access-scope filtering, and targeted sibling chunk lookup.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from loguru import logger

from ragflow.config import settings
from ragflow.core.models import ChunkMetadata, DocumentChunk, RetrievalResult
from ragflow.interfaces.contracts import SparseRetriever
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.security.scope import AccessScope, get_chunk_visibility


class SQLiteFTS5Retriever(SparseRetriever):
    """Durable SQLite (WAL) FTS5 sparse lexical backend implementing `SparseRetriever`."""

    def __init__(
        self,
        storage_path: Optional[str | Path] = None,
        db_filename: str = "sparse_fts5.db",
    ) -> None:
        self.storage_path = Path(storage_path or settings.BM25_STORAGE_PATH).resolve()
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_path / db_filename
        self._thread_local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.RLock()
        self._closed = False
        self._init_schema()
        self._maybe_import_legacy_json()

    def _get_conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("SQLiteFTS5Retriever is closed.")
        conn: Optional[sqlite3.Connection] = getattr(self._thread_local, "conn", None)
        if conn is not None:
            return conn
        with self._lock:
            if self._closed:
                raise RuntimeError("SQLiteFTS5Retriever is closed.")
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=10.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self._thread_local.conn = conn
            self._connections.append(conn)
            return conn

    def _init_schema(self) -> None:
        conn = self._get_conn()
        with self._lock:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sparse_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    visibility TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sparse_doc_order
                    ON sparse_chunks(doc_id, chunk_index);
                CREATE INDEX IF NOT EXISTS idx_sparse_scope
                    ON sparse_chunks(visibility, owner_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS sparse_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    tokens
                );
                """
            )

    def _maybe_import_legacy_json(self) -> None:
        """One-time migration from legacy bm25_index.json if SQLite store is empty."""
        legacy_file = self.storage_path / "bm25_index.json"
        if not legacy_file.exists():
            return
        conn = self._get_conn()
        row = conn.execute("SELECT COUNT(*) AS cnt FROM sparse_chunks").fetchone()
        if row and int(row["cnt"]) > 0:
            return
        try:
            with open(legacy_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            raw_chunks = payload.get("chunks", {})
            chunks = [DocumentChunk.model_validate(c) for c in raw_chunks.values()]
            if chunks:
                imported = self.index_chunks(chunks)
                logger.info(
                    f"SQLiteFTS5: Migrated {imported} chunks from legacy '{legacy_file.name}'"
                )
        except Exception as exc:
            logger.warning(f"SQLiteFTS5: Failed legacy import from '{legacy_file}': {exc}")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for conn in self._connections:
                try:
                    conn.close()
                except Exception:
                    pass
            self._connections.clear()
            self._thread_local = threading.local()

    # -------------------------------------------------------------------------
    # Indexing & Purge (O(doc_chunks) transactional mutations)
    # -------------------------------------------------------------------------

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        if not chunks:
            return 0
        conn = self._get_conn()
        indexed = 0
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for chunk in chunks:
                    tokens = BM25Retriever.tokenize(chunk.content)
                    if not tokens:
                        continue
                    cid = chunk.chunk_id
                    meta = chunk.metadata
                    vis = get_chunk_visibility(chunk)
                    owner_id = meta.tenant_id or "default"
                    meta_json = json.dumps(meta.model_dump(), ensure_ascii=False)
                    token_str = " ".join(tokens)

                    conn.execute("DELETE FROM sparse_chunks WHERE chunk_id = ?", (cid,))
                    conn.execute("DELETE FROM sparse_chunks_fts WHERE chunk_id = ?", (cid,))
                    conn.execute(
                        """
                        INSERT INTO sparse_chunks (
                            chunk_id, doc_id, chunk_index, visibility, owner_id,
                            checksum, file_name, content, metadata_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cid,
                            meta.doc_id,
                            meta.chunk_index,
                            vis,
                            owner_id,
                            meta.checksum,
                            meta.file_name,
                            chunk.content,
                            meta_json,
                        ),
                    )
                    conn.execute(
                        "INSERT INTO sparse_chunks_fts (chunk_id, doc_id, tokens) VALUES (?, ?, ?)",
                        (cid, meta.doc_id, token_str),
                    )
                    indexed += 1
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return indexed

    def purge_document_chunks(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        conn = self._get_conn()
        keep_set = set(keep_chunk_ids)
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                rows = conn.execute(
                    "SELECT chunk_id FROM sparse_chunks WHERE doc_id = ?",
                    (doc_id,),
                ).fetchall()
                stale_ids = [r["chunk_id"] for r in rows if r["chunk_id"] not in keep_set]
                if stale_ids:
                    placeholders = ",".join("?" for _ in stale_ids)
                    conn.execute(
                        f"DELETE FROM sparse_chunks WHERE chunk_id IN ({placeholders})",
                        stale_ids,
                    )
                    conn.execute(
                        f"DELETE FROM sparse_chunks_fts WHERE chunk_id IN ({placeholders})",
                        stale_ids,
                    )
                conn.execute("COMMIT")
                return len(stale_ids)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # -------------------------------------------------------------------------
    # Search (SQLite pre-top_k AccessScope + FTS5 BM25)
    # -------------------------------------------------------------------------

    @staticmethod
    def _build_fts_query(query: str) -> str:
        terms = list(dict.fromkeys(BM25Retriever.tokenize(query)))
        if not terms:
            return ""
        # Quote every term to neutralize FTS5 special characters or reserved words
        return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)

    @staticmethod
    def _build_scope_where(access_scope: Optional[AccessScope]) -> tuple[str, list[Any]]:
        if access_scope is None:
            return "1=1", []

        clauses: list[str] = []
        params: list[Any] = []

        if access_scope.scope == "shared":
            clauses.append("c.visibility = 'shared'")
        elif access_scope.scope == "private":
            if access_scope.user_id is None:
                clauses.append("0=1")
            else:
                clauses.append("(c.visibility = 'private' AND c.owner_id = ?)")
                params.append(access_scope.user_id)
        else:
            if access_scope.user_id is None:
                clauses.append("c.visibility = 'shared'")
            else:
                clauses.append("(c.visibility = 'shared' OR c.owner_id = ?)")
                params.append(access_scope.user_id)

        if access_scope.doc_ids is not None:
            if len(access_scope.doc_ids) == 0:
                clauses.append("0=1")
            else:
                placeholders = ",".join("?" for _ in access_scope.doc_ids)
                clauses.append(f"c.doc_id IN ({placeholders})")
                params.extend(access_scope.doc_ids)

        return " AND ".join(clauses), params

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> DocumentChunk:
        metadata = ChunkMetadata(**json.loads(row["metadata_json"]))
        return DocumentChunk(
            chunk_id=row["chunk_id"],
            content=row["content"],
            metadata=metadata,
        )

    def search(
        self,
        query: str,
        top_k: int = 25,
        access_scope: Optional[AccessScope] = None,
    ) -> List[RetrievalResult]:
        if access_scope is not None and access_scope.doc_ids is not None and len(access_scope.doc_ids) == 0:
            return []
        fts_query = self._build_fts_query(query)
        if not fts_query or top_k <= 0:
            return []

        scope_sql, scope_params = self._build_scope_where(access_scope)
        sql = f"""
            SELECT c.chunk_id, c.content, c.metadata_json, bm25(sparse_chunks_fts) AS raw_bm25
            FROM sparse_chunks_fts
            JOIN sparse_chunks c ON c.chunk_id = sparse_chunks_fts.chunk_id
            WHERE sparse_chunks_fts MATCH ? AND {scope_sql}
            ORDER BY raw_bm25 ASC
            LIMIT ?
        """
        conn = self._get_conn()
        rows = conn.execute(sql, [fts_query, *scope_params, int(top_k)]).fetchall()

        results: List[RetrievalResult] = []
        for row in rows:
            raw_pos = max(0.0, -float(row["raw_bm25"]))
            norm_score = min(1.0, raw_pos / (raw_pos + 1.0)) if raw_pos > 0 else 0.0
            results.append(
                RetrievalResult(
                    chunk=self._row_to_chunk(row),
                    similarity_score=round(norm_score, 6),
                )
            )
        return results

    # -------------------------------------------------------------------------
    # Lazy Lookup & Parity Helpers (Avoid Full-Corpus RAM Caching)
    # -------------------------------------------------------------------------

    def get_chunks_for_docs(self, doc_ids: Sequence[str]) -> Dict[str, DocumentChunk]:
        """Fetch chunks ONLY for the requested document IDs."""
        unique_ids = [d for d in dict.fromkeys(doc_ids) if d]
        if not unique_ids:
            return {}
        placeholders = ",".join("?" for _ in unique_ids)
        conn = self._get_conn()
        rows = conn.execute(
            f"""
            SELECT chunk_id, content, metadata_json
            FROM sparse_chunks
            WHERE doc_id IN ({placeholders})
            ORDER BY doc_id ASC, chunk_index ASC, chunk_id ASC
            """,
            unique_ids,
        ).fetchall()
        return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}

    def get_doc_chunk_counts(self) -> Dict[str, int]:
        """Return {doc_id: chunk_count} via an indexed SQLite GROUP BY."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT doc_id, COUNT(*) AS cnt FROM sparse_chunks GROUP BY doc_id"
        ).fetchall()
        return {r["doc_id"]: int(r["cnt"]) for r in rows}

    def list_document_stats(self) -> List[Dict[str, Any]]:
        """Return summary metadata per indexed document without materializing content strings."""
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT doc_id, file_name, checksum, COUNT(*) AS chunk_count
            FROM sparse_chunks
            GROUP BY doc_id
            ORDER BY file_name ASC, doc_id ASC
            """
        ).fetchall()
        return [
            {
                "doc_id": r["doc_id"],
                "file_name": r["file_name"],
                "checksum": r["checksum"],
                "chunk_count": int(r["chunk_count"]),
            }
            for r in rows
        ]

    def get_chunk_registry(self) -> Dict[str, DocumentChunk]:
        """Compatibility fallback returning all indexed chunks."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT chunk_id, content, metadata_json FROM sparse_chunks ORDER BY doc_id, chunk_index"
        ).fetchall()
        return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}

    # -------------------------------------------------------------------------
    # SparseRetriever Persistence Protocol Compatibility
    # -------------------------------------------------------------------------

    def save(self, storage_path: Optional[str] = None) -> None:
        """WAL checkpoint (mutations are already durably committed per operation)."""
        if self._closed:
            return
        conn = self._get_conn()
        with self._lock:
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass

    def load(self, storage_path: Optional[str] = None) -> None:
        """Verify/open SQLite sparse database (already incremental on disk)."""
        self._init_schema()
        self._maybe_import_legacy_json()
