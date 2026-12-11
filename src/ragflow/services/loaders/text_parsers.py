"""
Stage 1 — Advanced Markdown / DOCX / TXT Parser.

Handles:
- Markdown:  Detects ATX headings (#, ##, ###) and builds a section hierarchy.
- DOCX:      Uses python-docx to extract paragraph styles (Heading 1-3), tables.
- TXT:       Passthrough to the cleaner.

All parsers return a ParsedDocument so the chunking stage is format-agnostic.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from loguru import logger

from ragflow.core.models import ChunkType, ParsedBlock, ParsedDocument
from ragflow.interfaces.contracts import AdvancedDocumentParser
from ragflow.services.cleaners.text_cleaner import clean_blocks
from ragflow.services.loaders._table_utils import rows_to_markdown_table
from ragflow.services.security.validator import PathValidator


# ---------------------------------------------------------------------------
# Markdown parser
# ---------------------------------------------------------------------------

class MarkdownParser(AdvancedDocumentParser):
    """Parses Markdown files preserving heading hierarchy as section_title metadata."""

    HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    def __init__(self, validator: Optional[PathValidator] = None):
        self.validator = validator or PathValidator(allowed_extensions={".md"})

    def parse(self, file_path: str | Path) -> ParsedDocument:
        verified = self.validator.validate_file_path(file_path)
        checksum = PathValidator.compute_sha256(verified)
        raw_text = verified.read_text(encoding="utf-8", errors="replace")

        blocks = self._extract_blocks(raw_text)
        logger.info(f"Markdown parsed: {verified.name} | {len(blocks)} blocks")

        return ParsedDocument(
            file_name=verified.name,
            source=str(verified),
            checksum=checksum,
            page_count=1,
            blocks=blocks,
            raw_metadata={"extension": ".md"},
        )

    def _extract_blocks(self, text: str) -> list[ParsedBlock]:
        """Split Markdown into sections bounded by headings and extract tables."""
        sections: list[ParsedBlock] = []
        last_end = 0
        current_title: Optional[str] = None

        for match in self.HEADING_RE.finditer(text):
            # Flush previous section content
            body = text[last_end:match.start()].strip()
            if body:
                sections.extend(self._parse_body_blocks(body, current_title))

            # Record this heading
            current_title = match.group(2).strip()
            sections.append(ParsedBlock(
                block_type=ChunkType.HEADER,
                content=current_title,
                section_title=current_title,
                page_number=1,
            ))
            last_end = match.end()

        # Remaining body after last heading
        tail = text[last_end:].strip()
        if tail:
            sections.extend(self._parse_body_blocks(tail, current_title))

        # If no headings found, treat whole document body
        if not sections:
            sections.extend(self._parse_body_blocks(text.strip(), None))

        return sections

    def _parse_body_blocks(self, body: str, section_title: Optional[str]) -> list[ParsedBlock]:
        """Parse body text into text blocks and table blocks."""
        lines = body.splitlines()
        blocks: list[ParsedBlock] = []

        current_text_lines: list[str] = []
        current_table_lines: list[str] = []

        def flush_text():
            if current_text_lines:
                content = "\n".join(current_text_lines).strip()
                if content:
                    blocks.append(ParsedBlock(
                        block_type=ChunkType.TEXT,
                        content=content,
                        section_title=section_title,
                        page_number=1,
                    ))
                current_text_lines.clear()

        def flush_table():
            if current_table_lines:
                content = "\n".join(current_table_lines).strip()
                if content:
                    blocks.append(ParsedBlock(
                        block_type=ChunkType.TABLE,
                        content=content,
                        table_markdown=content,
                        section_title=section_title,
                        page_number=1,
                    ))
                current_table_lines.clear()

        def flush_pending_table() -> None:
            if not current_table_lines:
                return
            is_real_table = any(
                re.match(r"^\|(\s*:?-+:?\s*\|)+$", row.strip())
                for row in current_table_lines
            )
            if is_real_table and len(current_table_lines) >= 2:
                flush_text()
                flush_table()
            else:
                current_text_lines.extend(current_table_lines)
                current_table_lines.clear()

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
                current_table_lines.append(line)
            else:
                flush_pending_table()
                current_text_lines.append(line)

        flush_pending_table()
        flush_text()
        return blocks


# ---------------------------------------------------------------------------
# Plain-text parser
# ---------------------------------------------------------------------------

class PlainTextParser(AdvancedDocumentParser):
    """Minimal parser for .txt files — cleans and wraps in ParsedDocument."""

    def __init__(self, validator: Optional[PathValidator] = None):
        self.validator = validator or PathValidator(allowed_extensions={".txt"})

    def parse(self, file_path: str | Path) -> ParsedDocument:
        verified = self.validator.validate_file_path(file_path)
        checksum = PathValidator.compute_sha256(verified)
        raw_text = verified.read_text(encoding="utf-8", errors="replace")
        cleaned = clean_blocks([raw_text])
        content = cleaned[0] if cleaned else ""

        blocks = [ParsedBlock(block_type=ChunkType.TEXT, content=content, page_number=1)] if content else []
        logger.info(f"TXT parsed: {verified.name} | {len(blocks)} block(s)")

        return ParsedDocument(
            file_name=verified.name,
            source=str(verified),
            checksum=checksum,
            page_count=1,
            blocks=blocks,
            raw_metadata={"extension": ".txt"},
        )


# ---------------------------------------------------------------------------
# DOCX parser
# ---------------------------------------------------------------------------

class DocxParser(AdvancedDocumentParser):
    """
    DOCX parser using python-docx.

    Extracts:
    - Paragraphs with Heading styles → ChunkType.HEADER blocks.
    - Body paragraphs → ChunkType.TEXT blocks (with section_title context).
    - Tables → ChunkType.TABLE blocks (Markdown serialisation).
    """

    HEADING_STYLES = {"Heading 1", "Heading 2", "Heading 3", "Heading 4", "Title"}

    def __init__(self, validator: Optional[PathValidator] = None):
        self.validator = validator or PathValidator(allowed_extensions={".docx"})

    def parse(self, file_path: str | Path) -> ParsedDocument:
        try:
            import docx  # python-docx
        except ImportError as exc:
            raise RuntimeError("python-docx is required for DOCX parsing: pip install python-docx") from exc

        verified = self.validator.validate_file_path(file_path)
        checksum = PathValidator.compute_sha256(verified)
        doc = docx.Document(str(verified))

        blocks: list[ParsedBlock] = []
        current_title: Optional[str] = None
        paragraph_buffer: list[str] = []

        def flush_buffer():
            if paragraph_buffer:
                content = "\n".join(paragraph_buffer).strip()
                if content:
                    blocks.append(ParsedBlock(
                        block_type=ChunkType.TEXT,
                        content=content,
                        section_title=current_title,
                        page_number=None,
                    ))
                paragraph_buffer.clear()

        for element in doc.element.body:
            tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag

            if tag == "p":
                para = docx.text.paragraph.Paragraph(element, doc)
                style_name = para.style.name if para.style else ""
                text = para.text.strip()
                if not text:
                    continue

                if style_name in self.HEADING_STYLES:
                    flush_buffer()
                    current_title = text
                    blocks.append(ParsedBlock(
                        block_type=ChunkType.HEADER,
                        content=text,
                        section_title=text,
                        page_number=None,
                    ))
                else:
                    paragraph_buffer.append(text)

            elif tag == "tbl":
                flush_buffer()
                table = docx.table.Table(element, doc)
                markdown = self._docx_table_to_markdown(table)
                if markdown:
                    blocks.append(ParsedBlock(
                        block_type=ChunkType.TABLE,
                        content=markdown,
                        table_markdown=markdown,
                        section_title=current_title,
                        page_number=None,
                    ))

        flush_buffer()
        logger.info(f"DOCX parsed: {verified.name} | {len(blocks)} blocks")

        return ParsedDocument(
            file_name=verified.name,
            source=str(verified),
            checksum=checksum,
            page_count=0,  # DOCX has no native page boundary concept
            blocks=blocks,
            raw_metadata={"extension": ".docx"},
        )

    @staticmethod
    def _docx_table_to_markdown(table) -> str:
        """Serialise a python-docx Table to Markdown."""
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        return rows_to_markdown_table(rows, min_rows=1)
