"""
Phase 03 — Reciprocal Rank Fusion (RRF).

Combines arbitrary candidate ranking streams (dense vector search, sparse BM25, etc.)
into a unified ranking list using score-scale-invariant reciprocal rank weighting.
"""
from __future__ import annotations

from typing import Dict, List, Sequence
from loguru import logger
from ragflow.config import settings
from ragflow.core.models import RerankedResult, RetrievalResult


def reciprocal_rank_fusion(
    dense_results: Sequence[RetrievalResult],
    sparse_results: Sequence[RetrievalResult],
    k: int | None = None,
    top_k: int | None = None,
) -> List[RerankedResult]:
    """
    Merge dense and sparse retrieval result sets via Reciprocal Rank Fusion.

    Formula:
        RRF_Score(d) = sum_{m in {dense, sparse}} 1.0 / (k + rank_m(d))
    where rank_m starts at 1.

    Args:
        dense_results: Ordered list from dense vector similarity search.
        sparse_results: Ordered list from sparse BM25 lexical search.
        k: Smoothing constant preventing high ranks from disproportionately dominating (default: 60).
        top_k: Number of fused results to return.

    Returns:
        List of RerankedResult sorted by rrf_score descending.
    """
    smooth_k = k if k is not None else settings.RRF_K
    limit_k = top_k if top_k is not None else settings.RRF_TOP_K

    rrf_scores: Dict[str, float] = {}
    dense_ranks: Dict[str, int] = {}
    dense_scores: Dict[str, float] = {}
    sparse_ranks: Dict[str, int] = {}
    chunk_map: Dict[str, RetrievalResult] = {}

    # 1. Process Dense Ranking
    for rank, r in enumerate(dense_results, 1):
        cid = r.chunk.chunk_id
        chunk_map[cid] = r
        dense_ranks[cid] = rank
        dense_scores[cid] = r.similarity_score
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (smooth_k + rank))

    # 2. Process Sparse Ranking
    for rank, r in enumerate(sparse_results, 1):
        cid = r.chunk.chunk_id
        chunk_map[cid] = r
        sparse_ranks[cid] = rank
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (smooth_k + rank))

    # 3. Sort unique candidates by RRF score descending
    sorted_items = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:limit_k]

    fused_results: List[RerankedResult] = []
    for cid, score in sorted_items:
        base = chunk_map[cid]
        fused_results.append(
            RerankedResult(
                chunk=base.chunk,
                similarity_score=score,
                rrf_score=score,
                dense_score=dense_scores.get(cid),
                dense_rank=dense_ranks.get(cid),
                sparse_rank=sparse_ranks.get(cid),
            )
        )

    logger.debug(
        f"RRF: Fused {len(dense_results)} dense + {len(sparse_results)} sparse "
        f"into {len(fused_results)} unique candidates (top score: {fused_results[0].rrf_score if fused_results else 0.0:.4f})"
    )
    return fused_results
