"""
Stage 1 — Advanced PDF Parser.

Uses pdfplumber for precise bounding-box layout extraction which preserves:
- Reading order across multi-column layouts (sorted by y then x per column).
- Native table detection serialised to Markdown.
- Per-page metadata (page_number).

Falls back to raw text extraction when no structured data is found.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pdfplumber
from loguru import logger

from ragflow.core.models import ChunkType, ParsedBlock, ParsedDocument
from ragflow.interfaces.contracts import AdvancedDocumentParser
from ragflow.services.cleaners.text_cleaner import clean_blocks_aligned
from ragflow.services.loaders._table_utils import rows_to_markdown_table
from ragflow.services.security.validator import PathValidator


class AdvancedPDFParser(AdvancedDocumentParser):
    """
    Layout-aware PDF parser using pdfplumber.

    Architectural decisions:
    - pdfplumber gives access to individual word bounding-boxes and table rectangles.
    - Tables are extracted first per page, then remaining text is sorted in
      reading order (top→bottom, left→right within a column band).
    - Text blocks (one per page) are cleaned before returning.
    """

    def __init__(self, validator: Optional[PathValidator] = None):
        self.validator = validator or PathValidator(
            allowed_extensions={".pdf"}
        )

    def parse(self, file_path: str | Path) -> ParsedDocument:
        verified = self.validator.validate_file_path(file_path)
        checksum = PathValidator.compute_sha256(verified)
        all_blocks: List[ParsedBlock] = []
        page_count = 0

        with pdfplumber.open(str(verified)) as pdf:
            page_count = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                page_blocks = self._extract_page(page, page_num)
                all_blocks.extend(page_blocks)

        # Clean running headers/footers across text blocks while keeping 1-to-1 alignment
        text_contents = [b.content for b in all_blocks if b.block_type == ChunkType.TEXT]
        cleaned_texts = clean_blocks_aligned(text_contents, page_count)

        # Rebuild blocks without shifting page_number when a cleaned text block becomes empty
        cleaned_iter = iter(cleaned_texts)
        final_blocks: List[ParsedBlock] = []
        for block in all_blocks:
            if block.block_type == ChunkType.TEXT:
                cleaned = next(cleaned_iter)
                if cleaned.strip():
                    final_blocks.append(block.model_copy(update={"content": cleaned}))
            else:
                final_blocks.append(block)

        logger.info(f"PDF parsed: {verified.name} | {page_count} pages | {len(final_blocks)} blocks")

        return ParsedDocument(
            file_name=verified.name,
            source=str(verified),
            checksum=checksum,
            page_count=page_count,
            blocks=final_blocks,
            raw_metadata={"extension": ".pdf", "file_size": verified.stat().st_size},
        )

    # ------------------------------------------------------------------
    # Page-level extraction
    # ------------------------------------------------------------------

    def _extract_page(self, page: pdfplumber.page.Page, page_num: int) -> List[ParsedBlock]:
        blocks: List[ParsedBlock] = []

        # 1. Extract tables first (table bounding boxes take priority)
        table_bboxes = []
        tables = page.find_tables()
        for table in tables:
            markdown = self._table_to_markdown(table.extract())
            if markdown:
                blocks.append(ParsedBlock(
                    block_type=ChunkType.TABLE,
                    content=markdown,
                    table_markdown=markdown,
                    page_number=page_num,
                ))
                table_bboxes.append(table.bbox)  # (x0, top, x1, bottom)

        # 2. Extract text words, excluding words inside table bounding boxes
        words = page.extract_words(x_tolerance=3, y_tolerance=3) or []
        text_words = [
            w for w in words
            if not self._inside_any_bbox(w, table_bboxes)
        ]

        # 3. Sort words in reading order: top→bottom, left→right
        text = self._words_to_reading_order_text(text_words, page.width)
        if text.strip():
            blocks.append(ParsedBlock(
                block_type=ChunkType.TEXT,
                content=text,
                page_number=page_num,
            ))

        return blocks

    # ------------------------------------------------------------------
    # Table utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _table_to_markdown(table_data: Optional[list]) -> str:
        """Convert pdfplumber table (list of rows) to a Markdown table string."""
        return rows_to_markdown_table(table_data, min_rows=2)

    # ------------------------------------------------------------------
    # Reading-order reconstruction
    # ------------------------------------------------------------------

    @staticmethod
    def _inside_any_bbox(word: dict, bboxes: list) -> bool:
        """Return True if the word centre falls inside any table bounding box."""
        wx = (word["x0"] + word["x1"]) / 2
        wy = (word["top"] + word["bottom"]) / 2
        for (x0, top, x1, bottom) in bboxes:
            if x0 <= wx <= x1 and top <= wy <= bottom:
                return True
        return False

    @staticmethod
    def _words_to_reading_order_text(words: list, page_width: float) -> str:
        """
        Reconstruct reading-order text from word bounding boxes.

        Strategy:
        - Group words into visual lines (5pt top tolerance) and sort each line by x0.
        - Only split into left/right columns when a real vertical center gutter exists
          (no words cross the page midpoint and multi-line content appears on both sides).
        - Otherwise reconstruct single-column reading order cleanly without slicing lines.
        """
        if not words:
            return ""

        def group_lines(ws: list) -> List[List[dict]]:
            if not ws:
                return []
            ordered = sorted(ws, key=lambda w: (w["top"], w["x0"]))
            lines: List[List[dict]] = []
            current_line: List[dict] = []
            current_top = ordered[0]["top"]
            for w in ordered:
                if abs(w["top"] - current_top) > 5:
                    lines.append(sorted(current_line, key=lambda item: item["x0"]))
                    current_line = []
                    current_top = w["top"]
                current_line.append(w)
            if current_line:
                lines.append(sorted(current_line, key=lambda item: item["x0"]))
            return lines

        def format_lines(lines: List[List[dict]]) -> str:
            return "\n".join(" ".join(w["text"] for w in line) for line in lines if line)

        all_lines = group_lines(words)
        mid = page_width / 2.0
        min_gutter = max(18.0, page_width * 0.04)

        has_midpoint_bridge = False
        for line in all_lines:
            if any(w["x0"] < mid < w["x1"] for w in line):
                has_midpoint_bridge = True
                break
            for prev_w, next_w in zip(line, line[1:]):
                if prev_w["x1"] <= mid <= next_w["x0"] and (next_w["x0"] - prev_w["x1"]) < min_gutter:
                    has_midpoint_bridge = True
                    break
            if has_midpoint_bridge:
                break

        if not has_midpoint_bridge:
            left_words = [w for w in words if w["x1"] <= mid]
            right_words = [w for w in words if w["x0"] >= mid]
            left_lines = group_lines(left_words)
            right_lines = group_lines(right_words)
            if len(left_lines) >= 2 and len(right_lines) >= 2:
                parts = [format_lines(left_lines), format_lines(right_lines)]
                return "\n\n".join(p for p in parts if p)

        return format_lines(all_lines)
