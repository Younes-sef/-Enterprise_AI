"""
Phase 03 — Hybrid Retrieval Engine.

Coordinates the complete multi-stage retrieval architecture:
1. Stage 1: Parallel Dense Search (Qdrant) + Sparse Search (BM25) (Top-25 each)
2. Stage 2: Reciprocal Rank Fusion (RRF, k=60) -> Top-30 unique candidates
3. Stage 3: Cross-Encoder Re-ranking -> Calibrated relevance logits
4. Stage 4: Calibrated Evidence Gate check (logit >= threshold)
5. Stage 5: Sibling Window Context Expansion for surviving Top-5 chunks
"""
from __future__ import annotations

import inspect
import time
from typing import Dict, List, Optional, Sequence
from pydantic import BaseModel, Field
from loguru import logger

from ragflow.config import settings
from ragflow.core.models import DocumentChunk, RerankedResult
from ragflow.interfaces.contracts import (
    ContextExpander,
    EmbeddingService,
    Reranker,
    SparseRetriever,
    VectorStore,
)
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.rerankers.cross_encoder_reranker import CrossEncoderReranker
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.retrieval.context_expander import SiblingWindowContextExpander
from ragflow.services.retrieval.rrf_fusion import reciprocal_rank_fusion
from ragflow.services.security.scope import AccessScope, chunk_is_accessible
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


class HybridRetrievalOutput(BaseModel):
    """Output model for the hybrid retrieval engine with per-stage timing breakdown."""
    results: List[RerankedResult] = Field(default_factory=list)
    evidence_found: bool = False
    top_score: float = -99.0
    latency_ms: float = 0.0
    embed_latency_ms: float = 0.0
    dense_latency_ms: float = 0.0
    sparse_latency_ms: float = 0.0
    rrf_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    expand_latency_ms: float = 0.0
    dense_count: int = 0
    sparse_count: int = 0
    fused_count: int = 0


class HybridRetrievalEngine:
    """
    Production-grade multi-stage retrieval orchestrator.
    """

    def __init__(
        self,
        embedder: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
        sparse_retriever: Optional[SparseRetriever] = None,
        reranker: Optional[Reranker] = None,
        context_expander: Optional[ContextExpander] = None,
        dense_top_k: Optional[int] = None,
        sparse_top_k: Optional[int] = None,
        rrf_top_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        enable_reranking: Optional[bool] = None,
    ):
        self.embedder = embedder or FastEmbedService()
        self.vector_store = vector_store or QdrantLocalStore()
        self.sparse_retriever = sparse_retriever or BM25Retriever()
        self.reranker = reranker or CrossEncoderReranker()
        self.context_expander = context_expander or SiblingWindowContextExpander()

        self.dense_top_k = dense_top_k or settings.DENSE_TOP_K
        self.sparse_top_k = sparse_top_k or settings.SPARSE_TOP_K
        self.rrf_top_k = rrf_top_k or settings.RRF_TOP_K
        self.rerank_top_k = rerank_top_k or settings.RERANK_TOP_K
        self.enable_reranking = (
            settings.ENABLE_RERANKING if enable_reranking is None else enable_reranking
        )
        self.score_threshold = (
            score_threshold if score_threshold is not None else settings.RERANKER_SCORE_THRESHOLD
        )

    @staticmethod
    def _supports_access_scope(fn: object) -> bool:
        try:
            sig = inspect.signature(fn)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        params = sig.parameters
        return "access_scope" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def retrieve(
        self,
        query: str,
        chunk_registry: Optional[Dict[str, DocumentChunk]] = None,
        access_scope: Optional[AccessScope] = None,
    ) -> HybridRetrievalOutput:
        """
        Execute end-to-end multi-stage hybrid retrieval.

        Pipeline:
            q -> Dense & Sparse -> RRF Fusion -> Cross-Encoder Rerank
              -> Evidence Gate -> Sibling Window Expansion
        """
        t0 = time.perf_counter()

        # Stage 1a: Query embedding + Dense vector search
        t_embed = time.perf_counter()
        query_vec = self.embedder.embed_query(query)
        embed_ms = (time.perf_counter() - t_embed) * 1000

        t_dense = time.perf_counter()
        if access_scope is not None and self._supports_access_scope(self.vector_store.search):
            dense_results = self.vector_store.search(
                query_vector=query_vec,
                top_k=self.dense_top_k,
                score_threshold=0.0,
                access_scope=access_scope,
            )
        else:
            dense_results = self.vector_store.search(
                query_vector=query_vec,
                top_k=self.dense_top_k,
                score_threshold=0.0,
            )
            if access_scope is not None:
                dense_results = [
                    r for r in dense_results if chunk_is_accessible(r.chunk, access_scope)
                ]
        dense_ms = (time.perf_counter() - t_dense) * 1000

        # Stage 1b: Sparse BM25 lexical search
        t_sparse = time.perf_counter()
        if access_scope is not None and self._supports_access_scope(self.sparse_retriever.search):
            sparse_results = self.sparse_retriever.search(
                query=query,
                top_k=self.sparse_top_k,
                access_scope=access_scope,
            )
        else:
            sparse_results = self.sparse_retriever.search(
                query=query,
                top_k=self.sparse_top_k,
            )
            if access_scope is not None:
                sparse_results = [
                    r for r in sparse_results if chunk_is_accessible(r.chunk, access_scope)
                ]
        sparse_ms = (time.perf_counter() - t_sparse) * 1000

        # Stage 2: Reciprocal Rank Fusion (RRF)
        t_rrf = time.perf_counter()
        fused_candidates = reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            k=settings.RRF_K,
            top_k=self.rrf_top_k,
        )
        rrf_ms = (time.perf_counter() - t_rrf) * 1000

        if not fused_candidates:
            latency = (time.perf_counter() - t0) * 1000
            return HybridRetrievalOutput(
                results=[],
                evidence_found=False,
                top_score=-99.0,
                latency_ms=round(latency, 2),
                embed_latency_ms=round(embed_ms, 2),
                dense_latency_ms=round(dense_ms, 2),
                sparse_latency_ms=round(sparse_ms, 2),
                rrf_latency_ms=round(rrf_ms, 2),
            )

        # Stage 3 & 4: Cross-Encoder Precision Re-ranking + Calibrated Evidence Gate
        if self.enable_reranking:
            t_rerank = time.perf_counter()
            reranked_results = self.reranker.rerank(
                query=query,
                results=fused_candidates,
                top_k=self.rerank_top_k,
            )
            rerank_ms = (time.perf_counter() - t_rerank) * 1000

            top_score = reranked_results[0].rerank_score if reranked_results else -99.0
            gate_threshold = self.score_threshold
            evidence_found = top_score >= gate_threshold
        else:
            rerank_ms = 0.0
            reranked_results = [
                RerankedResult(
                    chunk=r.chunk,
                    similarity_score=r.similarity_score,
                    rerank_score=r.similarity_score,
                    dense_score=getattr(r, "dense_score", None),
                    dense_rank=getattr(r, "dense_rank", None),
                    sparse_rank=getattr(r, "sparse_rank", None),
                    rrf_score=getattr(r, "rrf_score", None),
                )
                for r in fused_candidates[: self.rerank_top_k]
            ]
            # Fallback Evidence Gate uses best dense cosine similarity when cross-encoder is bypassed
            top_score = max(
                ((r.dense_score if r.dense_score is not None else 0.0) for r in reranked_results),
                default=0.0,
            )
            gate_threshold = settings.SCORE_THRESHOLD
            evidence_found = top_score >= gate_threshold

        if not evidence_found:
            latency = (time.perf_counter() - t0) * 1000
            logger.info(
                f"Evidence Gate: Query rejected (Top score: {top_score:.2f} < threshold: {gate_threshold:.2f}) "
                f"in {latency:.1f}ms (rerank: {rerank_ms:.1f}ms)"
            )
            return HybridRetrievalOutput(
                results=reranked_results,
                evidence_found=False,
                top_score=top_score,
                latency_ms=round(latency, 2),
                embed_latency_ms=round(embed_ms, 2),
                dense_latency_ms=round(dense_ms, 2),
                sparse_latency_ms=round(sparse_ms, 2),
                rrf_latency_ms=round(rrf_ms, 2),
                rerank_latency_ms=round(rerank_ms, 2),
                dense_count=len(dense_results),
                sparse_count=len(sparse_results),
                fused_count=len(fused_candidates),
            )

        # Stage 5: Sibling Window Context Expansion
        target_doc_ids = list(dict.fromkeys(r.chunk.metadata.doc_id for r in reranked_results))
        effective_registry = self._resolve_chunk_registry(chunk_registry, doc_ids=target_doc_ids)

        t_expand = time.perf_counter()
        expanded_results = self.context_expander.expand(
            results=reranked_results,
            chunk_registry=effective_registry,
        )
        expand_ms = (time.perf_counter() - t_expand) * 1000

        latency = (time.perf_counter() - t0) * 1000
        logger.info(
            f"HybridEngine: Found {len(expanded_results)} evidence chunks "
            f"(Top logit: {top_score:.2f}) in {latency:.1f}ms (rerank: {rerank_ms:.1f}ms)"
        )

        return HybridRetrievalOutput(
            results=expanded_results,
            evidence_found=True,
            top_score=top_score,
            latency_ms=round(latency, 2),
            embed_latency_ms=round(embed_ms, 2),
            dense_latency_ms=round(dense_ms, 2),
            sparse_latency_ms=round(sparse_ms, 2),
            rrf_latency_ms=round(rrf_ms, 2),
            rerank_latency_ms=round(rerank_ms, 2),
            expand_latency_ms=round(expand_ms, 2),
            dense_count=len(dense_results),
            sparse_count=len(sparse_results),
            fused_count=len(fused_candidates),
        )

    def _resolve_chunk_registry(
        self,
        chunk_registry: Optional[Dict[str, DocumentChunk]],
        *,
        doc_ids: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, DocumentChunk]]:
        """Resolve sibling chunk lookup dict lazily without coupling to a concrete sparse class."""
        if chunk_registry is not None:
            return chunk_registry
        if doc_ids is not None:
            targeted_getter = getattr(self.sparse_retriever, "get_chunks_for_docs", None)
            if callable(targeted_getter):
                resolved = targeted_getter(doc_ids)
                if isinstance(resolved, dict):
                    return resolved
        getter = getattr(self.sparse_retriever, "get_chunk_registry", None)
        if callable(getter):
            resolved = getter()
            if isinstance(resolved, dict):
                return resolved
        chunks = getattr(self.sparse_retriever, "chunks", None)
        if isinstance(chunks, dict):
            return chunks
        return None
