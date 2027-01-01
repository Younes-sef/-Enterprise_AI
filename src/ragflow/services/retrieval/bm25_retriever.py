"""
Phase 03 — Production Okapi BM25 Lexical Retrieval Engine.

Features:
- Standard Okapi BM25 formula with Robertson-Sparck Jones IDF.
- Multi-lingual tokenization preserving accents, numbers, formulas, and acronyms.
- Inverted index with posting lists: term -> {chunk_id: term_frequency}.
- Thread-safe disk persistence (JSON serialization).
- Incremental indexing and idempotent document purge.
"""
from __future__ import annotations

import json
import math
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

from loguru import logger

from ragflow.config import settings
from ragflow.core.models import DocumentChunk, RetrievalResult
from ragflow.interfaces.contracts import SparseRetriever
from ragflow.services.security.scope import AccessScope, chunk_is_accessible


class BM25Retriever(SparseRetriever):
    """
    Production-grade Okapi BM25 inverted index.

    Formula:
        Score(D, Q) = sum_{t in Q} IDF(t) * [f(t, D) * (k1 + 1)] / [f(t, D) + k1 * (1 - b + b * (|D| / avgdl))]
        IDF(t) = ln(1 + (N - DF(t) + 0.5) / (DF(t) + 0.5))
    """

    TOKEN_RE = re.compile(r"[\w\d\.\-_]+", re.UNICODE)

    def __init__(
        self,
        k1: Optional[float] = None,
        b: Optional[float] = None,
        storage_path: Optional[str | Path] = None,
    ):
        self.k1 = k1 if k1 is not None else settings.BM25_K1
        self.b = b if b is not None else settings.BM25_B
        self.storage_path = Path(storage_path or settings.BM25_STORAGE_PATH).resolve()

        # Inverted index state
        self.term_postings: Dict[str, Dict[str, int]] = {}  # term -> {chunk_id: tf}
        self.doc_lengths: Dict[str, int] = {}  # chunk_id -> doc length
        self.chunks: Dict[str, DocumentChunk] = {}  # chunk_id -> chunk
        self.doc_to_chunks: Dict[str, Set[str]] = {}  # doc_id -> set of chunk_ids
        self.total_tokens: int = 0
        self._lock = threading.RLock()

        # Auto-load existing index if present
        if self.storage_path.exists() and (self.storage_path / "bm25_index.json").exists():
            try:
                self.load()
            except Exception as e:
                logger.warning(f"Failed to auto-load BM25 index from {self.storage_path}: {e}")

    # -------------------------------------------------------------------------
    # Tokenization
    # -------------------------------------------------------------------------

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        """Normalize and tokenize text while trimming punctuation/divider runs cleanly."""
        if not text:
            return []
        cleaned = text.lower()
        tokens: List[str] = []
        for match in cls.TOKEN_RE.findall(cleaned):
            tok = match.strip("._-")
            if tok:
                tokens.append(tok)
        return tokens

    # -------------------------------------------------------------------------
    # Indexing & Mutation
    # -------------------------------------------------------------------------

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Idempotently index a sequence of chunks into the BM25 index."""
        with self._lock:
            indexed_count = 0
            for chunk in chunks:
                cid = chunk.chunk_id
                doc_id = chunk.metadata.doc_id

                # If chunk already indexed, remove old terms first
                if cid in self.doc_lengths:
                    self._remove_chunk_from_index(cid)

                terms = self.tokenize(chunk.content)
                doc_len = len(terms)
                if doc_len == 0:
                    continue

                self.doc_lengths[cid] = doc_len
                self.total_tokens += doc_len
                self.chunks[cid] = chunk

                if doc_id not in self.doc_to_chunks:
                    self.doc_to_chunks[doc_id] = set()
                self.doc_to_chunks[doc_id].add(cid)

                # Record term frequencies in postings
                tf_map: Dict[str, int] = {}
                for t in terms:
                    tf_map[t] = tf_map.get(t, 0) + 1

                for term, count in tf_map.items():
                    if term not in self.term_postings:
                        self.term_postings[term] = {}
                    self.term_postings[term][cid] = count

                indexed_count += 1

            logger.debug(f"BM25: Indexed {indexed_count} chunks. Total docs: {len(self.doc_lengths)}")
            return indexed_count

    def purge_document_chunks(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        """Purge stale chunks belonging to doc_id not in keep_chunk_ids."""
        with self._lock:
            keep_set = set(keep_chunk_ids)
            existing = self.doc_to_chunks.get(doc_id, set()).copy()
            purged = 0

            for cid in existing:
                if cid not in keep_set:
                    self._remove_chunk_from_index(cid)
                    purged += 1

            if doc_id in self.doc_to_chunks and not self.doc_to_chunks[doc_id]:
                del self.doc_to_chunks[doc_id]

            return purged

    def _remove_chunk_from_index(self, chunk_id: str) -> None:
        """Internal helper to safely remove a single chunk."""
        if chunk_id not in self.doc_lengths:
            return

        doc_len = self.doc_lengths.pop(chunk_id, 0)
        self.total_tokens = max(0, self.total_tokens - doc_len)

        chunk = self.chunks.pop(chunk_id, None)
        if chunk and chunk.metadata.doc_id in self.doc_to_chunks:
            self.doc_to_chunks[chunk.metadata.doc_id].discard(chunk_id)

        # Remove chunk from postings
        empty_terms = []
        for term, postings in self.term_postings.items():
            if chunk_id in postings:
                del postings[chunk_id]
                if not postings:
                    empty_terms.append(term)

        for term in empty_terms:
            del self.term_postings[term]

    # -------------------------------------------------------------------------
    # Search
    # -------------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 25,
        access_scope: Optional[AccessScope] = None,
    ) -> List[RetrievalResult]:
        """Execute BM25 lexical ranking with optional pre-top_k access-scope filtering."""
        if access_scope is not None and access_scope.doc_ids is not None and len(access_scope.doc_ids) == 0:
            return []
        with self._lock:
            query_terms = self.tokenize(query)
            num_docs = len(self.doc_lengths)

            if not query_terms or num_docs == 0:
                return []

            avgdl = self.total_tokens / num_docs if num_docs > 0 else 1.0
            scores: Dict[str, float] = {}

            for term in query_terms:
                postings = self.term_postings.get(term)
                if not postings:
                    continue

                df = len(postings)
                # Robertson-Sparck Jones IDF with floor protection
                idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                if idf <= 0.0:
                    idf = 0.001

                for cid, tf in postings.items():
                    if access_scope is not None:
                        chunk = self.chunks.get(cid)
                        if chunk is None or not chunk_is_accessible(chunk, access_scope):
                            continue
                    doc_len = self.doc_lengths[cid]
                    numerator = tf * (self.k1 + 1.0)
                    denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                    term_score = idf * (numerator / denominator)
                    scores[cid] = scores.get(cid, 0.0) + term_score

            # Sort candidate chunk IDs by score descending
            sorted_cids = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

            results: List[RetrievalResult] = []
            for cid, score in sorted_cids:
                chunk = self.chunks.get(cid)
                if chunk:
                    # Normalize BM25 score to [0.0, 1.0] to satisfy RetrievalResult contract
                    # Strictly monotonic mapping preserving exact rank order
                    norm_score = round(score / (score + 1.0), 4)
                    results.append(RetrievalResult(chunk=chunk, similarity_score=norm_score))

            return results

    # -------------------------------------------------------------------------
    # Disk Persistence
    # -------------------------------------------------------------------------

    def save(self, storage_path: Optional[str | Path] = None) -> None:
        """Serialize index state to disk (omitting unused dense embeddings to avoid bloat)."""
        with self._lock:
            target_dir = Path(storage_path or self.storage_path)
            target_dir.mkdir(parents=True, exist_ok=True)

            # Exclude dense embedding vectors: BM25 only needs chunk content and metadata
            serializable_chunks = {
                cid: c.model_dump(exclude={"embedding"}) for cid, c in self.chunks.items()
            }
            payload = {
                "k1": self.k1,
                "b": self.b,
                "doc_lengths": self.doc_lengths,
                "total_tokens": self.total_tokens,
                "term_postings": self.term_postings,
                "doc_to_chunks": {k: list(v) for k, v in self.doc_to_chunks.items()},
                "chunks": serializable_chunks,
            }

            tmp_file = target_dir / "bm25_index.tmp"
            final_file = target_dir / "bm25_index.json"

            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)

            tmp_file.replace(final_file)
            logger.debug(f"BM25: Persisted {len(self.doc_lengths)} chunks to {final_file}")

    def load(self, storage_path: Optional[str | Path] = None) -> None:
        """Load index state from disk."""
        with self._lock:
            target_file = Path(storage_path or self.storage_path) / "bm25_index.json"
            if not target_file.exists():
                raise FileNotFoundError(f"BM25 index file not found at '{target_file}'")

            with open(target_file, "r", encoding="utf-8") as f:
                payload = json.load(f)

            self.k1 = payload.get("k1", self.k1)
            self.b = payload.get("b", self.b)
            self.doc_lengths = payload.get("doc_lengths", {})
            self.total_tokens = payload.get("total_tokens", 0)
            self.term_postings = payload.get("term_postings", {})
            self.doc_to_chunks = {k: set(v) for k, v in payload.get("doc_to_chunks", {}).items()}

            raw_chunks = payload.get("chunks", {})
            self.chunks = {cid: DocumentChunk.model_validate(c) for cid, c in raw_chunks.items()}

            logger.info(f"BM25: Loaded {len(self.doc_lengths)} chunks from {target_file}")
