"""Shared internal helpers for Phase 02 and Phase 03 pipelines."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

from loguru import logger

from ragflow.core.models import ChunkMetadata, DocumentChunk, ParsedDocument, RetrievalResult
from ragflow.interfaces.contracts import (
    AdvancedDocumentParser,
    EmbeddingService,
    StructuralSplitter,
    VectorStore,
)
from ragflow.services.loaders.advanced_pdf_parser import AdvancedPDFParser
from ragflow.services.loaders.text_parsers import DocxParser, MarkdownParser, PlainTextParser
from ragflow.services.security.validator import PathValidator

PARSER_MAP: dict[str, type[AdvancedDocumentParser]] = {
    ".pdf": AdvancedPDFParser,
    ".md": MarkdownParser,
    ".txt": PlainTextParser,
    ".docx": DocxParser,
}

GROUNDING_SYSTEM_PROMPT = """You are an enterprise AI assistant answering questions strictly based on the provided reference context.

Context:
{context_blocks}

Instructions:
1. Answer the question using ONLY information explicitly mentioned in the context.
2. Always write your answer in the language explicitly requested by the user (for example, "in English", "en français"), or otherwise in the same language as the user's Question. If the context documents are in a different language, translate facts faithfully into the user's language while preserving exact source citations.
3. Cite your sources inline using `[Source: <file_name>, Page: <page_number>]`, taking the file name and page number strictly from the `[Source: ...]` header above each context block (never infer page numbers from body text or slide numbers; if a header lists `Pages: A, B`, cite a specific page number from that list like `Page: A`).
4. If the context does not contain enough factual information to answer, state clearly:
   "I cannot answer this question based on the provided documents."
5. Do NOT extrapolate or assume information not in the text.
"""

NO_EVIDENCE_ANSWER = (
    "No relevant reference documents were found to answer this query with sufficient confidence."
)


def prepare_chunks_for_file(
    file_path: str | Path,
    base_validator: PathValidator,
    splitter: StructuralSplitter,
    embedder: EmbeddingService,
    batch_size: int,
    *,
    tenant_id: str | None = None,
    visibility: str | None = None,
) -> List[DocumentChunk]:
    """Validate, parse, structurally chunk, and batch embed without touching vector/sparse stores."""
    path = Path(file_path)
    ext = path.suffix.lower()

    parser_cls = PARSER_MAP.get(ext)
    if parser_cls is None:
        raise ValueError(f"Unsupported file extension '{ext}'. Supported: {list(PARSER_MAP)}")

    # Preserve caller's base directory and byte size policy while scoping extension to this file
    validator = PathValidator(
        allowed_base_dir=base_validator.allowed_base_dir,
        allowed_extensions={ext},
    )
    validator.max_file_size_bytes = base_validator.max_file_size_bytes
    parser: AdvancedDocumentParser = parser_cls(validator=validator)  # type: ignore[call-arg]

    document: ParsedDocument = parser.parse(file_path)

    all_chunks = list(splitter.split_document(document))
    if not all_chunks:
        logger.warning(f"No chunks produced from '{path.name}'. Skipping.")
        return []

    if tenant_id is not None or visibility is not None:
        for chunk in all_chunks:
            if tenant_id is not None:
                chunk.metadata.tenant_id = tenant_id
            if visibility is not None:
                chunk.metadata.extra["visibility"] = visibility

    logger.info(f"Chunked '{path.name}' → {len(all_chunks)} chunks")

    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        embeddings = embedder.embed_batch([c.content for c in batch])
        for chunk, emb in zip(batch, embeddings):
            chunk.embedding = emb

    return all_chunks


def prepare_and_index_vectors(
    file_path: str | Path,
    base_validator: PathValidator,
    splitter: StructuralSplitter,
    embedder: EmbeddingService,
    batch_size: int,
    vector_store: VectorStore,
    *,
    tenant_id: str | None = None,
    visibility: str | None = None,
) -> tuple[List[DocumentChunk], int, int]:
    """Validate, parse, structurally chunk, batch embed, purge stale vectors, and upsert."""
    all_chunks = prepare_chunks_for_file(
        file_path=file_path,
        base_validator=base_validator,
        splitter=splitter,
        embedder=embedder,
        batch_size=batch_size,
        tenant_id=tenant_id,
        visibility=visibility,
    )
    if not all_chunks:
        return [], 0, 0

    doc_id = all_chunks[0].metadata.doc_id
    new_ids = [c.chunk_id for c in all_chunks]
    purged = vector_store.purge_document_chunks(doc_id=doc_id, keep_chunk_ids=new_ids)
    if purged:
        logger.debug(f"Purged {purged} stale chunks for doc '{doc_id}'")

    indexed = vector_store.upsert_chunks(all_chunks)
    return all_chunks, purged, indexed


def build_grounded_context(
    results: Sequence[RetrievalResult],
) -> tuple[str, List[ChunkMetadata], List[str]]:
    """Format retrieval results into citation-tagged context blocks and metadata lists."""
    context_blocks: List[str] = []
    citations: List[ChunkMetadata] = []
    context_used: List[str] = []

    for r in results:
        meta = r.chunk.metadata
        citations.append(meta)
        context_used.append(r.chunk.content)

        pages = meta.extra.get("all_page_numbers")
        if pages and len(pages) > 1:
            page_str = f", Pages: {', '.join(str(p) for p in pages)}"
        elif meta.page_number is not None:
            page_str = f", Page: {meta.page_number}"
        else:
            page_str = ""

        context_blocks.append(f"[Source: {meta.file_name}{page_str}]\n{r.chunk.content}")

    return "\n\n".join(context_blocks), citations, context_used
