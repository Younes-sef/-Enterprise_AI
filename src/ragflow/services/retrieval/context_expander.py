"""
Phase 03 — Sliding Sibling Window Context Expander.

Resolves multi-slide and multi-paragraph fragmentation (e.g. TC-04 where solutions
are split across Slides 23, 24, and 25) by dynamically stitching contiguous sibling
chunks into a coherent context unit.
"""
from __future__ import annotations

import threading
from typing import Dict, List, Optional, Sequence, Set, Tuple
from loguru import logger
from ragflow.config import settings
from ragflow.core.models import DocumentChunk, RerankedResult, RetrievalResult
from ragflow.interfaces.contracts import ContextExpander


class SiblingWindowContextExpander(ContextExpander):
    """
    Expands selected chunks with adjacent sibling chunks (+- window).

    Preserves:
    - Chronological flow: ensures C_{i-1} precedes C_i, and C_i precedes C_{i+1}.
    - Global deduplication: ensures no chunk ID appears across multiple windows.
    - Original provenance: retains the matched chunk's `page_number` while recording
      spanned pages in `metadata.extra["all_page_numbers"]`.
    """

    def __init__(
        self,
        window_size: Optional[int] = None,
        enabled: Optional[bool] = None,
        max_expanded_tokens: int = 1200,
    ):
        self.window_size = (
            window_size if window_size is not None else settings.CONTEXT_EXPANSION_WINDOW
        )
        self.enabled = (
            enabled if enabled is not None else settings.ENABLE_CONTEXT_EXPANSION
        )
        self.max_expanded_tokens = max_expanded_tokens
        self._cached_registry_sig: Optional[Tuple[int, Tuple[Tuple[str, int], ...]]] = None
        self._cached_doc_index_map: Optional[Dict[str, Dict[int, DocumentChunk]]] = None
        self._lock = threading.RLock()

    def _get_doc_index_map(
        self, chunk_registry: Dict[str, DocumentChunk]
    ) -> Dict[str, Dict[int, DocumentChunk]]:
        """Return cached doc_id -> {chunk_index: DocumentChunk} map if registry is unchanged."""
        with self._lock:
            signature = (
                id(chunk_registry),
                tuple((cid, id(chunk)) for cid, chunk in chunk_registry.items()),
            )
            if self._cached_registry_sig == signature and self._cached_doc_index_map is not None:
                return self._cached_doc_index_map

            doc_index_map: Dict[str, Dict[int, DocumentChunk]] = {}
            for chunk in chunk_registry.values():
                d_id = chunk.metadata.doc_id
                if d_id not in doc_index_map:
                    doc_index_map[d_id] = {}
                doc_index_map[d_id][chunk.metadata.chunk_index] = chunk

            self._cached_registry_sig = signature
            self._cached_doc_index_map = doc_index_map
            return doc_index_map

    def expand(
        self,
        results: Sequence[RetrievalResult],
        chunk_registry: Optional[Dict[str, DocumentChunk]] = None,
    ) -> List[RerankedResult]:
        """
        Expand top retrieval results with neighboring sibling chunks.

        Args:
            results: Top surviving results from re-ranking stage (ordered by relevance).
            chunk_registry: Optional lookup dict (chunk_id -> DocumentChunk)
                           containing indexed chunks for sibling lookup.

        Returns:
            List of RerankedResult with deduplicated expanded context.
        """
        if not results:
            return []

        if not self.enabled or self.window_size <= 0:
            return [
                r
                if isinstance(r, RerankedResult)
                else RerankedResult(chunk=r.chunk, similarity_score=r.similarity_score)
                for r in results
            ]

        doc_index_map = self._get_doc_index_map(chunk_registry) if chunk_registry else {}

        expanded_results: List[RerankedResult] = []
        emitted_cids: Set[str] = set()

        for res in results:
            chunk = res.chunk
            meta = chunk.metadata
            doc_id = meta.doc_id
            chunk_idx = meta.chunk_index

            if chunk.chunk_id in emitted_cids:
                continue

            available_indices = doc_index_map.get(doc_id, {})
            if not available_indices:
                emitted_cids.add(chunk.chunk_id)
                expanded_results.append(
                    res
                    if isinstance(res, RerankedResult)
                    else RerankedResult(chunk=chunk, similarity_score=res.similarity_score)
                )
                continue

            anchor_section = str(meta.extra.get("section_title") or "").strip() if meta.extra else ""
            candidate_indices = [chunk_idx]
            for offset in range(1, self.window_size + 1):
                if chunk_idx - offset >= 0:
                    candidate_indices.append(chunk_idx - offset)
                candidate_indices.append(chunk_idx + offset)

            selected: List[DocumentChunk] = []
            running_tokens = 0
            for idx in candidate_indices:
                sibling = available_indices.get(idx)
                if not sibling or sibling.chunk_id in emitted_cids:
                    continue
                if idx != chunk_idx:
                    sib_section = (
                        str(sibling.metadata.extra.get("section_title") or "").strip()
                        if sibling.metadata.extra
                        else ""
                    )
                    if anchor_section and sib_section and sib_section != anchor_section:
                        continue
                    sib_tokens = max(0, int(sibling.metadata.token_count))
                    if self.max_expanded_tokens > 0 and (running_tokens + sib_tokens > self.max_expanded_tokens):
                        continue
                selected.append(sibling)
                emitted_cids.add(sibling.chunk_id)
                running_tokens += max(0, int(sibling.metadata.token_count))

            selected.sort(key=lambda c: c.metadata.chunk_index)

            stitched_contents: List[str] = []
            sibling_cids: List[str] = []
            page_numbers: Set[int] = set()
            distinct_pages = {
                s.metadata.page_number
                for s in selected
                if s.metadata.page_number is not None
            }
            tag_pages = len(distinct_pages) > 1
            for sibling in selected:
                sibling_cids.append(sibling.chunk_id)
                text_part = sibling.content.strip()
                if tag_pages and sibling.metadata.page_number is not None:
                    text_part = f"[Page {sibling.metadata.page_number}]\n{text_part}"
                stitched_contents.append(text_part)
                if sibling.metadata.page_number is not None:
                    page_numbers.add(sibling.metadata.page_number)

            if not sibling_cids:
                continue

            consolidated_content = "\n\n---\n\n".join(stitched_contents)

            # Preserve the original matched chunk's page_number; record spanned pages in extra
            expanded_meta = meta.model_copy(deep=True)
            if page_numbers:
                expanded_meta.extra["all_page_numbers"] = sorted(page_numbers)

            expanded_chunk = DocumentChunk(
                chunk_id=chunk.chunk_id,
                content=consolidated_content,
                metadata=expanded_meta,
                embedding=chunk.embedding,
            )

            rerank_score = getattr(res, "rerank_score", res.similarity_score)
            dense_score = getattr(res, "dense_score", None)
            dense_rank = getattr(res, "dense_rank", None)
            sparse_rank = getattr(res, "sparse_rank", None)
            rrf_score = getattr(res, "rrf_score", None)

            expanded_results.append(
                RerankedResult(
                    chunk=expanded_chunk,
                    similarity_score=res.similarity_score,
                    rerank_score=rerank_score,
                    dense_score=dense_score,
                    dense_rank=dense_rank,
                    sparse_rank=sparse_rank,
                    rrf_score=rrf_score,
                    is_expanded=len(sibling_cids) > 1,
                    sibling_chunk_ids=sibling_cids,
                    raw_content=chunk.content,
                )
            )

        logger.debug(
            f"ContextExpander: Expanded {len(results)} chunks into {len(expanded_results)} consolidated windows"
        )
        return expanded_results
