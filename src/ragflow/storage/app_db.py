"""SQLite (WAL) application database for users, document catalog, and conversations."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DuplicateEmailError(ValueError):
    """Raised when registering an email address that already exists."""


@dataclass(frozen=True)
class UserRecord:
    id: str
    email: str
    password_hash: str
    role: str
    token_version: int
    created_at: str


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    owner_id: str
    owner_email: Optional[str]
    visibility: str
    file_name: str
    checksum: str
    file_size_bytes: int
    chunk_count: int
    status: str
    created_at: str
    updated_at: str
    source_path: Optional[str] = None


@dataclass(frozen=True)
class ConversationRecord:
    id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class MessageRecord:
    id: str
    conversation_id: str
    role: str
    content: str
    rewritten_query: Optional[str]
    evidence_found: Optional[bool]
    citations: List[Dict[str, Any]]
    context_used: List[str]
    retrieval_scores: List[float]
    telemetry: Optional[Dict[str, Any]]
    created_at: str


@dataclass(frozen=True)
class IngestionJobRecord:
    job_id: str
    doc_id: str
    owner_id: str
    visibility: str
    file_name: str
    status: str
    chunks_indexed: int
    skipped_unchanged: bool
    error_message: Optional[str]
    created_at: str
    updated_at: str


_CLI_SYSTEM_USER_ID = "cli-system"
_CLI_SYSTEM_EMAIL = "cli-system@local.ragflow"


class AppDatabase:
    """Thread-safe SQLite (WAL) repository for relational application state."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.RLock()
        self._closed = False
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("AppDatabase is closed.")
        conn: Optional[sqlite3.Connection] = getattr(self._thread_local, "conn", None)
        if conn is not None:
            return conn
        with self._lock:
            if self._closed:
                raise RuntimeError("AppDatabase is closed.")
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
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
                    token_version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL REFERENCES users(id),
                    visibility TEXT NOT NULL CHECK (visibility IN ('private', 'shared')),
                    file_name TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ready' CHECK (status IN ('pending', 'ready', 'degraded')),
                    source_path TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_owner ON documents(owner_id);
                CREATE INDEX IF NOT EXISTS idx_documents_visibility ON documents(visibility);

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    rewritten_query TEXT,
                    evidence_found INTEGER,
                    citations_json TEXT,
                    context_used_json TEXT,
                    retrieval_scores_json TEXT,
                    telemetry_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at ASC);

                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    job_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    visibility TEXT NOT NULL CHECK (visibility IN ('private', 'shared')),
                    file_name TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
                    chunks_indexed INTEGER NOT NULL DEFAULT 0,
                    skipped_unchanged INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_owner ON ingestion_jobs(owner_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON ingestion_jobs(status);
                """
            )
            doc_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "source_path" not in doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN source_path TEXT")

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
    # Users & Auth State
    # -------------------------------------------------------------------------

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> UserRecord:
        return UserRecord(
            id=row["id"],
            email=row["email"],
            password_hash=row["password_hash"],
            role=row["role"],
            token_version=int(row["token_version"]),
            created_at=row["created_at"],
        )

    def ensure_system_user(self) -> UserRecord:
        """Ensure a non-privileged local system owner exists for CLI-ingested shared docs."""
        now = _utc_now()
        conn = self._get_conn()
        with self._lock:
            existing = conn.execute(
                "SELECT * FROM users WHERE id = ?", (_CLI_SYSTEM_USER_ID,)
            ).fetchone()
            if existing is not None:
                return self._row_to_user(existing)
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM users WHERE id = ?", (_CLI_SYSTEM_USER_ID,)
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO users (id, email, password_hash, role, token_version, created_at)
                        VALUES (?, ?, ?, 'user', 1, ?)
                        """,
                        (_CLI_SYSTEM_USER_ID, _CLI_SYSTEM_EMAIL, "!disabled-system-account", now),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            row = conn.execute(
                "SELECT * FROM users WHERE id = ?", (_CLI_SYSTEM_USER_ID,)
            ).fetchone()
            assert row is not None
            return self._row_to_user(row)

    def create_user(self, email: str, password_hash: str) -> UserRecord:
        """Create a user atomically; the very first human user becomes 'admin'."""
        normalized_email = email.strip().lower()
        user_id = str(uuid.uuid4())
        now = _utc_now()
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                count_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM users WHERE id != ?",
                    (_CLI_SYSTEM_USER_ID,),
                ).fetchone()
                role = "admin" if (count_row and int(count_row["cnt"]) == 0) else "user"
                conn.execute(
                    """
                    INSERT INTO users (id, email, password_hash, role, token_version, created_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    """,
                    (user_id, normalized_email, password_hash, role, now),
                )
                conn.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                conn.execute("ROLLBACK")
                raise DuplicateEmailError(f"Email '{normalized_email}' is already registered.") from exc
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return UserRecord(
            id=user_id,
            email=normalized_email,
            password_hash=password_hash,
            role=role,
            token_version=1,
            created_at=now,
        )

    def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        normalized_email = email.strip().lower()
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE email = ?", (normalized_email,)).fetchone()
        return self._row_to_user(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._row_to_user(row) if row else None

    def list_users(self) -> List[UserRecord]:
        """List registered human accounts ordered by creation timestamp."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM users WHERE id != ? ORDER BY created_at ASC",
            (_CLI_SYSTEM_USER_ID,),
        ).fetchall()
        return [self._row_to_user(r) for r in rows]

    def increment_token_version(self, user_id: str) -> int:
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE users SET token_version = token_version + 1 WHERE id = ?",
                    (user_id,),
                )
                row = conn.execute("SELECT token_version FROM users WHERE id = ?", (user_id,)).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return int(row["token_version"]) if row else 0

    # -------------------------------------------------------------------------
    # Documents Catalog
    # -------------------------------------------------------------------------

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentRecord:
        keys = row.keys()
        return DocumentRecord(
            doc_id=row["doc_id"],
            owner_id=row["owner_id"],
            owner_email=row["owner_email"] if "owner_email" in keys else None,
            visibility=row["visibility"],
            file_name=row["file_name"],
            checksum=row["checksum"],
            file_size_bytes=int(row["file_size_bytes"]),
            chunk_count=int(row["chunk_count"]),
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            source_path=row["source_path"] if "source_path" in keys else None,
        )

    def get_document(self, doc_id: str) -> Optional[DocumentRecord]:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT d.*, u.email AS owner_email
            FROM documents d
            LEFT JOIN users u ON d.owner_id = u.id
            WHERE d.doc_id = ?
            """,
            (doc_id,),
        ).fetchone()
        return self._row_to_doc(row) if row else None

    def upsert_document(
        self,
        *,
        doc_id: str,
        owner_id: str,
        visibility: str,
        file_name: str,
        checksum: str,
        file_size_bytes: int,
        chunk_count: int,
        status: str = "ready",
        source_path: Optional[str] = None,
    ) -> DocumentRecord:
        now = _utc_now()
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, owner_id, visibility, file_name, checksum,
                        file_size_bytes, chunk_count, status, source_path, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        checksum = excluded.checksum,
                        file_size_bytes = excluded.file_size_bytes,
                        chunk_count = excluded.chunk_count,
                        status = excluded.status,
                        source_path = COALESCE(excluded.source_path, documents.source_path),
                        updated_at = excluded.updated_at
                    """,
                    (
                        doc_id,
                        owner_id,
                        visibility,
                        file_name,
                        checksum,
                        file_size_bytes,
                        chunk_count,
                        status,
                        source_path,
                        now,
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        doc = self.get_document(doc_id)
        assert doc is not None
        return doc

    def set_document_status(self, doc_id: str, status: str) -> None:
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE documents SET status = ?, updated_at = ? WHERE doc_id = ?",
                    (status, _utc_now(), doc_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def delete_document(self, doc_id: str) -> bool:
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_accessible_documents(
        self,
        user_id: str,
        visibility: Optional[str] = None,
    ) -> List[DocumentRecord]:
        conn = self._get_conn()
        if visibility == "shared":
            rows = conn.execute(
                """
                SELECT d.*, u.email AS owner_email
                FROM documents d LEFT JOIN users u ON d.owner_id = u.id
                WHERE d.visibility = 'shared'
                ORDER BY d.updated_at DESC, d.file_name ASC
                """
            ).fetchall()
        elif visibility == "private":
            rows = conn.execute(
                """
                SELECT d.*, u.email AS owner_email
                FROM documents d LEFT JOIN users u ON d.owner_id = u.id
                WHERE d.visibility = 'private' AND d.owner_id = ?
                ORDER BY d.updated_at DESC, d.file_name ASC
                """,
                (user_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT d.*, u.email AS owner_email
                FROM documents d LEFT JOIN users u ON d.owner_id = u.id
                WHERE d.visibility = 'shared' OR d.owner_id = ?
                ORDER BY d.updated_at DESC, d.file_name ASC
                """,
                (user_id,),
            ).fetchall()
        return [self._row_to_doc(r) for r in rows]

    # -------------------------------------------------------------------------
    # Conversations & Messages
    # -------------------------------------------------------------------------

    @staticmethod
    def _row_to_conv(row: sqlite3.Row) -> ConversationRecord:
        return ConversationRecord(
            id=row["id"],
            user_id=row["user_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_msg(row: sqlite3.Row) -> MessageRecord:
        return MessageRecord(
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            rewritten_query=row["rewritten_query"],
            evidence_found=(bool(row["evidence_found"]) if row["evidence_found"] is not None else None),
            citations=json.loads(row["citations_json"]) if row["citations_json"] else [],
            context_used=json.loads(row["context_used_json"]) if row["context_used_json"] else [],
            retrieval_scores=json.loads(row["retrieval_scores_json"]) if row["retrieval_scores_json"] else [],
            telemetry=json.loads(row["telemetry_json"]) if row["telemetry_json"] else None,
            created_at=row["created_at"],
        )

    def create_conversation(self, user_id: str, title: str) -> ConversationRecord:
        conv_id = str(uuid.uuid4())
        clean_title = (title.strip()[:80] or "New Conversation")
        now = _utc_now()
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO conversations (id, user_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (conv_id, user_id, clean_title, now, now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return ConversationRecord(
            id=conv_id,
            user_id=user_id,
            title=clean_title,
            created_at=now,
            updated_at=now,
        )

    def get_conversation(self, conversation_id: str) -> Optional[ConversationRecord]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        return self._row_to_conv(row) if row else None

    def list_conversations(self, user_id: str) -> List[ConversationRecord]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM conversations WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
        return [self._row_to_conv(r) for r in rows]

    def delete_conversation(self, conversation_id: str, user_id: str) -> bool:
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                    (conversation_id, user_id),
                )
                conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def add_message(
        self,
        *,
        conversation_id: str,
        role: str,
        content: str,
        rewritten_query: Optional[str] = None,
        evidence_found: Optional[bool] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
        context_used: Optional[List[str]] = None,
        retrieval_scores: Optional[List[float]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> MessageRecord:
        msg_id = str(uuid.uuid4())
        now = _utc_now()
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO messages (
                        id, conversation_id, role, content, rewritten_query,
                        evidence_found, citations_json, context_used_json,
                        retrieval_scores_json, telemetry_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        msg_id,
                        conversation_id,
                        role,
                        content,
                        rewritten_query,
                        (1 if evidence_found else 0) if evidence_found is not None else None,
                        json.dumps(citations) if citations is not None else None,
                        json.dumps(context_used) if context_used is not None else None,
                        json.dumps(retrieval_scores) if retrieval_scores is not None else None,
                        json.dumps(telemetry) if telemetry is not None else None,
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return MessageRecord(
            id=msg_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            rewritten_query=rewritten_query,
            evidence_found=evidence_found,
            citations=citations or [],
            context_used=context_used or [],
            retrieval_scores=retrieval_scores or [],
            telemetry=telemetry,
            created_at=now,
        )

    def list_messages(self, conversation_id: str) -> List[MessageRecord]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
            (conversation_id,),
        ).fetchall()
        return [self._row_to_msg(r) for r in rows]

    # -------------------------------------------------------------------------
    # Ingestion Jobs
    # -------------------------------------------------------------------------

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> IngestionJobRecord:
        return IngestionJobRecord(
            job_id=row["job_id"],
            doc_id=row["doc_id"],
            owner_id=row["owner_id"],
            visibility=row["visibility"],
            file_name=row["file_name"],
            status=row["status"],
            chunks_indexed=int(row["chunks_indexed"]),
            skipped_unchanged=bool(row["skipped_unchanged"]),
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_ingestion_job(
        self,
        *,
        job_id: Optional[str] = None,
        doc_id: str,
        owner_id: str,
        visibility: str,
        file_name: str,
        status: str = "queued",
    ) -> IngestionJobRecord:
        resolved_job_id = job_id or str(uuid.uuid4())
        now = _utc_now()
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO ingestion_jobs (
                        job_id, doc_id, owner_id, visibility, file_name,
                        status, chunks_indexed, skipped_unchanged, error_message,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 0, 0, NULL, ?, ?)
                    """,
                    (resolved_job_id, doc_id, owner_id, visibility, file_name, status, now, now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        rec = self.get_ingestion_job(resolved_job_id)
        assert rec is not None
        return rec

    def update_ingestion_job(
        self,
        job_id: str,
        *,
        status: str,
        chunks_indexed: Optional[int] = None,
        skipped_unchanged: Optional[bool] = None,
        error_message: Optional[str] = None,
    ) -> Optional[IngestionJobRecord]:
        now = _utc_now()
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM ingestion_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if existing is None:
                    conn.execute("COMMIT")
                    return None
                next_chunks = (
                    int(chunks_indexed)
                    if chunks_indexed is not None
                    else int(existing["chunks_indexed"])
                )
                next_skipped = (
                    (1 if skipped_unchanged else 0)
                    if skipped_unchanged is not None
                    else int(existing["skipped_unchanged"])
                )
                conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = ?, chunks_indexed = ?, skipped_unchanged = ?,
                        error_message = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (status, next_chunks, next_skipped, error_message, now, job_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self.get_ingestion_job(job_id)

    def get_ingestion_job(self, job_id: str) -> Optional[IngestionJobRecord]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM ingestion_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        return self._row_to_job(row) if row else None

    def list_ingestion_jobs(self, owner_id: str, limit: int = 50) -> List[IngestionJobRecord]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT * FROM ingestion_jobs
            WHERE owner_id = ?
            ORDER BY updated_at DESC, rowid DESC
            LIMIT ?
            """,
            (owner_id, max(1, int(limit))),
        ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def mark_stale_jobs_failed(self) -> int:
        now = _utc_now()
        conn = self._get_conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'failed',
                        error_message = COALESCE(error_message, 'Server restarted before ingestion completed.'),
                        updated_at = ?
                    WHERE status IN ('queued', 'processing')
                    """,
                    (now,),
                )
                conn.execute("COMMIT")
                return cur.rowcount
            except Exception:
                conn.execute("ROLLBACK")
                raise
