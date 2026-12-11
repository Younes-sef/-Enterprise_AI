"""
Stage 3 — Structure-Aware Chunking.

Converts a ParsedDocument into DocumentChunks that respect:
1. Table integrity:  Tables are never split; each is its own chunk.
2. Header context:   Each chunk carries its section_title.
3. Size constraint:  Text blocks exceeding STRUCTURE_CHUNK_MAX_TOKENS are split
                     using the existing RecursiveTokenSplitter as a fallback.

This splitter satisfies both StructuralSplitter (Phase 02) and
the existing TextSplitter protocol (Phase 01) so the IngestionPipeline
can accept it without modification.
"""
from __future__ import annotations

import uuid
from typing import Iterator

from loguru import logger

from ragflow.config import settings
from ragflow.core.models import ChunkMetadata, ChunkType, DocumentChunk, ParsedDocument
from ragflow.interfaces.contracts import StructuralSplitter
from ragflow.services.security.validator import PathValidator
from ragflow.services.splitters.token_splitter import RecursiveTokenSplitter


class StructureAwareSplitter(StructuralSplitter):
    """
    Main Phase 02 splitter.

    Architectural decisions:
    - Tables and headers get their own chunk to preserve relational context.
    - Text blocks are chunked via RecursiveTokenSplitter (Phase 01, unchanged).
    - Each chunk carries section_title and chunk_type in ChunkMetadata.extra.
    - chunk_id is deterministic UUIDv5(doc_id + chunk_index + content).
    """

    def __init__(
        self,
        max_tokens: int | None = None,
        overlap_tokens: int | None = None,
        embedding_model_name: str | None = None,
    ):
        self._max_tokens      = max_tokens      or settings.STRUCTURE_CHUNK_MAX_TOKENS
        self._overlap_tokens  = overlap_tokens  or settings.STRUCTURE_CHUNK_OVERLAP
        self._emb_model       = embedding_model_name or settings.EMBEDDING_MODEL_NAME

        # Reuse Phase 01 recursive splitter as the token-aware fallback
        self._fallback = RecursiveTokenSplitter(
            chunk_size_tokens=self._max_tokens,
            chunk_overlap_tokens=self._overlap_tokens,
            embedding_model_name=self._emb_model,
        )

    # ------------------------------------------------------------------
    # StructuralSplitter protocol
    # ------------------------------------------------------------------

    def split_document(self, document: ParsedDocument) -> Iterator[DocumentChunk]:
        """Yield chunks in order, one per structural block (with fallback splitting)."""
        checksum = document.checksum
        doc_id = PathValidator.compute_doc_id(document.source) if document.source else checksum
        global_index = 0

        for block in document.blocks:
            if not block.content.strip():
                continue

            if block.block_type == ChunkType.TABLE:
                # Tables: emit as a single atomic chunk (never split)
                yield self._make_chunk(
                    doc_id=doc_id,
                    content=block.content,
                    index=global_index,
                    document=document,
                    block_type=ChunkType.TABLE,
                    section_title=block.section_title,
                    page_number=block.page_number,
                )
                global_index += 1

            elif block.block_type == ChunkType.HEADER:
                # Headers: small, emit as single chunk carrying the heading label
                yield self._make_chunk(
                    doc_id=doc_id,
                    content=block.content,
                    index=global_index,
                    document=document,
                    block_type=ChunkType.HEADER,
                    section_title=block.section_title,
                    page_number=block.page_number,
                )
                global_index += 1

            else:
                # Text: delegate to recursive token splitter for size enforcement
                block_meta = {
                    "doc_id":    doc_id,
                    "checksum":  checksum,
                    "source":    document.source,
                    "file_name": document.file_name,
                }
                for sub_chunk in self._fallback.split(block.content, block_meta):
                    # Re-create chunk with enriched metadata
                    enriched = self._make_chunk(
                        doc_id=doc_id,
                        content=sub_chunk.content,
                        index=global_index,
                        document=document,
                        block_type=ChunkType.TEXT,
                        section_title=block.section_title,
                        page_number=block.page_number,
                        token_count=sub_chunk.metadata.token_count,
                    )
                    yield enriched
                    global_index += 1

        logger.debug(f"StructureAwareSplitter: yielded {global_index} chunks for '{document.file_name}'")

    # ------------------------------------------------------------------
    # TextSplitter protocol compatibility
    # (IngestionPipeline calls .split(text, doc_metadata) — bridged below)
    # ------------------------------------------------------------------

    def split(self, text: str, doc_metadata: dict) -> Iterator[DocumentChunk]:  # type: ignore[override]
        """
        Bridge to satisfy the Phase 01 TextSplitter protocol.

        When called through the old IngestionPipeline interface (plain text),
        delegates directly to the token-aware fallback splitter.
        """
        yield from self._fallback.split(text, doc_metadata)

    # ------------------------------------------------------------------
    # Private factory
    # ------------------------------------------------------------------

    def _make_chunk(
        self,
        *,
        doc_id: str,
        content: str,
        index: int,
        document: ParsedDocument,
        block_type: ChunkType,
        section_title: str | None,
        page_number: int | None,
        token_count: int | None = None,
    ) -> DocumentChunk:
        unique_key = f"{doc_id}:{document.checksum}:{index}:{content}"
        chunk_id   = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_key))

        if token_count is None:
            # Approximate token count without calling tiktoken for non-text blocks
            token_count = len(content.split())

        metadata = ChunkMetadata(
            doc_id=doc_id,
            source=document.source,
            file_name=document.file_name,
            page_number=page_number,
            chunk_index=index,
            token_count=token_count,
            checksum=document.checksum,
            embedding_model=self._emb_model,
            extra={
                "chunk_type":    block_type.value,
                "section_title": section_title or "",
            },
        )

        return DocumentChunk(
            chunk_id=chunk_id,
            content=content,
            metadata=metadata,
        )
