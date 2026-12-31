"""
Phase 02 — Unit Tests for Advanced Document Processing.

Covers:
- MarkdownParser: heading detection, section_title propagation
- PlainTextParser: passthrough cleaning
- DocxParser._docx_table_to_markdown: table serialisation edge cases
- text_cleaner.clean_blocks: footer stripping, dehyphenation, whitespace
- StructureAwareSplitter: table atomicity, text fallback, header emission
- Security: PathValidator extension enforcement
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ragflow.core.models import ChunkType, ParsedBlock, ParsedDocument
from ragflow.services.cleaners.text_cleaner import (
    _dehyphenate,
    _detect_repeating_phrases,
    _normalize_whitespace,
    clean_blocks,
    clean_blocks_aligned,
)
from ragflow.services.loaders.text_parsers import MarkdownParser, PlainTextParser
from ragflow.services.security.validator import PathValidator, SecurityError
from ragflow.services.splitters.structure_splitter import StructureAwareSplitter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(blocks: list[ParsedBlock], checksum: str = "abc123") -> ParsedDocument:
    return ParsedDocument(
        file_name="test.md",
        source="/tmp/test.md",
        checksum=checksum,
        page_count=1,
        blocks=blocks,
    )


# ---------------------------------------------------------------------------
# MarkdownParser
# ---------------------------------------------------------------------------

class TestMarkdownParser:
    def test_extracts_header_blocks(self, tmp_path: Path):
        md = tmp_path / "doc.md"
        md.write_text("# Title\n\nSome body text.\n\n## Section 2\n\nMore text.")
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".md"})
        parser = MarkdownParser(validator=validator)
        doc = parser.parse(md)

        headers = [b for b in doc.blocks if b.block_type == ChunkType.HEADER]
        assert len(headers) == 2
        assert headers[0].content == "Title"
        assert headers[1].content == "Section 2"

    def test_section_title_propagated_to_text_blocks(self, tmp_path: Path):
        md = tmp_path / "doc.md"
        md.write_text("# My Section\n\nBody text under section.")
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".md"})
        parser = MarkdownParser(validator=validator)
        doc = parser.parse(md)

        text_blocks = [b for b in doc.blocks if b.block_type == ChunkType.TEXT]
        assert len(text_blocks) >= 1
        assert text_blocks[-1].section_title == "My Section"

    def test_no_headings_becomes_single_text_block(self, tmp_path: Path):
        md = tmp_path / "plain.md"
        md.write_text("Just plain text, no headings here.")
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".md"})
        parser = MarkdownParser(validator=validator)
        doc = parser.parse(md)

        assert len(doc.blocks) == 1
        assert doc.blocks[0].block_type == ChunkType.TEXT

    def test_deep_heading_levels(self, tmp_path: Path):
        md = tmp_path / "deep.md"
        md.write_text("### H3 Heading\n\nContent.\n\n#### H4 Heading\n\nMore.")
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".md"})
        parser = MarkdownParser(validator=validator)
        doc = parser.parse(md)

        headers = [b for b in doc.blocks if b.block_type == ChunkType.HEADER]
        assert len(headers) == 2


# ---------------------------------------------------------------------------
# PlainTextParser
# ---------------------------------------------------------------------------

class TestPlainTextParser:
    def test_simple_txt(self, tmp_path: Path):
        txt = tmp_path / "sample.txt"
        txt.write_text("Hello world. This is a plain text file.")
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".txt"})
        parser = PlainTextParser(validator=validator)
        doc = parser.parse(txt)

        assert len(doc.blocks) == 1
        assert doc.blocks[0].block_type == ChunkType.TEXT
        assert "Hello world" in doc.blocks[0].content

    def test_empty_txt_produces_no_blocks(self, tmp_path: Path):
        txt = tmp_path / "empty.txt"
        txt.write_text("   \n\n   ")
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".txt"})
        parser = PlainTextParser(validator=validator)
        doc = parser.parse(txt)
        # Empty file → no blocks
        assert len(doc.blocks) == 0


# ---------------------------------------------------------------------------
# text_cleaner
# ---------------------------------------------------------------------------

class TestTextCleaner:
    def test_strips_repeating_footer_phrase(self):
        footer = "Page 1 of 10"
        blocks = [
            f"Content of page {i}\n{footer}" for i in range(5)
        ]
        cleaned = clean_blocks(blocks, page_count=5)
        for block in cleaned:
            assert footer not in block

    def test_detects_repeating_phrases(self):
        footer = "Confidential"
        blocks = [f"Body text.\n{footer}" for _ in range(4)]
        phrases = _detect_repeating_phrases(blocks, page_count=4)
        assert "Confidential" in phrases

    def test_ignores_long_phrases(self):
        # A phrase longer than MAX_FOOTER_PHRASE_TOKENS (20) should NOT be detected
        long_phrase = " ".join([f"word{i}" for i in range(25)])
        blocks = [f"{long_phrase}\nBody." for _ in range(5)]
        phrases = _detect_repeating_phrases(blocks, page_count=5)
        assert long_phrase not in phrases

    def test_dehyphenate_rejoins_words(self):
        text = "architec-\nture is impor-\ntant"
        result = _dehyphenate(text)
        assert "architecture" in result
        assert "important" in result

    def test_normalize_collapses_blank_lines(self):
        text = "line 1\n\n\n\n\nline 2"
        result = _normalize_whitespace(text)
        assert "\n\n\n" not in result

    def test_clean_blocks_returns_nonempty(self):
        blocks = ["  ", "\n\n", "  Real content.  "]
        cleaned = clean_blocks(blocks)
        assert len(cleaned) == 1
        assert cleaned[0] == "Real content."


# ---------------------------------------------------------------------------
# StructureAwareSplitter
# ---------------------------------------------------------------------------

class TestStructureAwareSplitter:
    def _splitter(self) -> StructureAwareSplitter:
        return StructureAwareSplitter(max_tokens=100, overlap_tokens=10)

    def test_table_block_is_atomic_single_chunk(self):
        table_md = "| A | B |\n|---|---|\n| 1 | 2 |"
        doc = _make_doc([
            ParsedBlock(block_type=ChunkType.TABLE, content=table_md, section_title="Pricing")
        ])
        chunks = list(self._splitter().split_document(doc))
        assert len(chunks) == 1
        assert chunks[0].metadata.extra["chunk_type"] == "table"
        assert table_md in chunks[0].content

    def test_header_block_becomes_single_chunk(self):
        doc = _make_doc([
            ParsedBlock(block_type=ChunkType.HEADER, content="Introduction", section_title="Introduction")
        ])
        chunks = list(self._splitter().split_document(doc))
        assert len(chunks) == 1
        assert chunks[0].metadata.extra["chunk_type"] == "header"
        assert "Introduction" in chunks[0].content

    def test_long_text_block_splits_via_fallback(self):
        # ~200-word text should exceed max_tokens=100 and produce multiple chunks
        long_text = " ".join(["word"] * 200)
        doc = _make_doc([
            ParsedBlock(block_type=ChunkType.TEXT, content=long_text, section_title="Long Section")
        ])
        chunks = list(self._splitter().split_document(doc))
        assert len(chunks) >= 2

    def test_section_title_propagated_to_all_sub_chunks(self):
        long_text = " ".join(["word"] * 200)
        doc = _make_doc([
            ParsedBlock(block_type=ChunkType.TEXT, content=long_text, section_title="My Section")
        ])
        chunks = list(self._splitter().split_document(doc))
        for chunk in chunks:
            assert chunk.metadata.extra["section_title"] == "My Section"

    def test_empty_blocks_are_skipped(self):
        doc = _make_doc([
            ParsedBlock(block_type=ChunkType.TEXT, content="   ", section_title=None),
            ParsedBlock(block_type=ChunkType.TEXT, content="Real content.", section_title="S"),
        ])
        chunks = list(self._splitter().split_document(doc))
        assert len(chunks) == 1

    def test_deterministic_chunk_ids(self):
        """Same document twice should produce identical chunk IDs (idempotency)."""
        doc = _make_doc([
            ParsedBlock(block_type=ChunkType.TEXT, content="Hello world.", section_title="A")
        ])
        ids_first  = [c.chunk_id for c in self._splitter().split_document(doc)]
        ids_second = [c.chunk_id for c in self._splitter().split_document(doc)]
        assert ids_first == ids_second

    def test_source_doc_id_stable_across_checksum_versions(self):
        """Modified content changes checksum and chunk_ids while preserving source doc_id."""
        doc_v1 = _make_doc(
            [ParsedBlock(block_type=ChunkType.TEXT, content="Version one body.", section_title="A")],
            checksum="checksum_v1",
        )
        doc_v2 = _make_doc(
            [ParsedBlock(block_type=ChunkType.TEXT, content="Version two body.", section_title="A")],
            checksum="checksum_v2",
        )
        chunks_v1 = list(self._splitter().split_document(doc_v1))
        chunks_v2 = list(self._splitter().split_document(doc_v2))

        assert chunks_v1[0].metadata.doc_id == chunks_v2[0].metadata.doc_id
        assert chunks_v1[0].metadata.checksum == "checksum_v1"
        assert chunks_v2[0].metadata.checksum == "checksum_v2"
        assert chunks_v1[0].chunk_id != chunks_v2[0].chunk_id

    def test_mixed_document_ordering(self):
        """Block order must be preserved in output chunks."""
        doc = _make_doc([
            ParsedBlock(block_type=ChunkType.HEADER, content="Intro", section_title="Intro"),
            ParsedBlock(block_type=ChunkType.TEXT, content="Some body text here.", section_title="Intro"),
            ParsedBlock(block_type=ChunkType.TABLE, content="| A |\n|---|\n| 1 |", section_title="Intro"),
        ])
        chunks = list(self._splitter().split_document(doc))
        types = [c.metadata.extra["chunk_type"] for c in chunks]
        assert types[0] == "header"
        assert "table" in types


# ---------------------------------------------------------------------------
# DocxParser: _docx_table_to_markdown (static, no file I/O needed)
# ---------------------------------------------------------------------------

class TestDocxTableToMarkdown:
    def _convert(self, rows: list[list[str]]) -> str:
        from ragflow.services.loaders.text_parsers import DocxParser

        class FakeCell:
            def __init__(self, text): self.text = text

        class FakeRow:
            def __init__(self, texts): self.cells = [FakeCell(t) for t in texts]

        class FakeTable:
            def __init__(self, rows_data): self.rows = [FakeRow(r) for r in rows_data]

        return DocxParser._docx_table_to_markdown(FakeTable(rows))

    def test_basic_table(self):
        result = self._convert([["Name", "Age"], ["Alice", "30"], ["Bob", "25"]])
        assert "| Name | Age |" in result
        assert "| Alice | 30 |" in result
        # Separator row contains "---" cells (may have spaces: "| --- | --- |")
        assert "---" in result

    def test_empty_table_returns_empty_string(self):
        result = self._convert([])
        assert result == ""

    def test_short_rows_padded(self):
        # Row 2 has fewer cols than header — should be padded
        result = self._convert([["A", "B", "C"], ["x"]])
        assert result.count("|") > 0  # still produces valid Markdown
        assert "x" in result

    def test_none_cell_treated_as_empty(self):
        """Cells with empty text should produce empty cell in table."""
        result = self._convert([["Col1", "Col2"], ["", "value"]])
        assert "value" in result


# ---------------------------------------------------------------------------
# Security: PathValidator extension enforcement
# ---------------------------------------------------------------------------

class TestSecurityExtensionEnforcement:
    def test_md_parser_rejects_pdf_extension(self, tmp_path: Path):
        fake = tmp_path / "malicious.pdf"
        fake.write_text("I am actually a PDF")
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".md"})
        parser = MarkdownParser(validator=validator)
        with pytest.raises((ValueError, PermissionError, SecurityError)):
            parser.parse(fake)

    def test_txt_parser_rejects_md_extension(self, tmp_path: Path):
        fake = tmp_path / "file.md"
        fake.write_text("# Heading")
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".txt"})
        parser = PlainTextParser(validator=validator)
        with pytest.raises((ValueError, PermissionError, SecurityError)):
            parser.parse(fake)


# ---------------------------------------------------------------------------
# AdvancedPDFParser Utilities
# ---------------------------------------------------------------------------

class TestPDFParserUtilities:
    def test_pdf_table_to_markdown_basic(self):
        from ragflow.services.loaders.advanced_pdf_parser import AdvancedPDFParser
        table = [
            ["Metric", "Target"],
            ["Latency", "< 250ms"],
            ["Availability", "99.9%"],
        ]
        md = AdvancedPDFParser._table_to_markdown(table)
        assert "| Metric | Target |" in md
        assert "| Latency | < 250ms |" in md
        assert "---" in md

    def test_pdf_table_empty_or_single_row(self):
        from ragflow.services.loaders.advanced_pdf_parser import AdvancedPDFParser
        assert AdvancedPDFParser._table_to_markdown([]) == ""
        assert AdvancedPDFParser._table_to_markdown([["Header"]]) == ""

    def test_pdf_table_none_cells(self):
        from ragflow.services.loaders.advanced_pdf_parser import AdvancedPDFParser
        table = [
            ["Col A", "Col B"],
            [None, "Value B"],
        ]
        md = AdvancedPDFParser._table_to_markdown(table)
        assert "|  | Value B |" in md

    def test_inside_any_bbox(self):
        from ragflow.services.loaders.advanced_pdf_parser import AdvancedPDFParser
        bboxes = [(10.0, 10.0, 100.0, 50.0)]
        inside_word = {"x0": 20.0, "x1": 40.0, "top": 15.0, "bottom": 25.0}
        outside_word = {"x0": 120.0, "x1": 150.0, "top": 15.0, "bottom": 25.0}

        assert AdvancedPDFParser._inside_any_bbox(inside_word, bboxes) is True
        assert AdvancedPDFParser._inside_any_bbox(outside_word, bboxes) is False

    def test_words_to_reading_order_two_columns(self):
        from ragflow.services.loaders.advanced_pdf_parser import AdvancedPDFParser
        page_width = 600.0
        # Multi-line left column (x <= 250) and right column (x >= 350) separated by a real gutter
        words = [
            {"x0": 350.0, "x1": 450.0, "top": 50.0, "bottom": 60.0, "text": "RightLine1"},
            {"x0": 50.0, "x1": 150.0, "top": 50.0, "bottom": 60.0, "text": "LeftLine1"},
            {"x0": 350.0, "x1": 450.0, "top": 70.0, "bottom": 80.0, "text": "RightLine2"},
            {"x0": 50.0, "x1": 150.0, "top": 70.0, "bottom": 80.0, "text": "LeftLine2"},
        ]
        text = AdvancedPDFParser._words_to_reading_order_text(words, page_width)
        assert text == "LeftLine1\nLeftLine2\n\nRightLine1\nRightLine2"

    def test_words_to_reading_order_single_column_spanning_midpoint_and_jitter(self):
        from ragflow.services.loaders.advanced_pdf_parser import AdvancedPDFParser
        page_width = 600.0
        # Single-column line spanning midpoint with slight vertical font jitter must stay intact
        words = [
            {"x0": 50.0, "x1": 120.0, "top": 50.5, "bottom": 60.0, "text": "PC1"},
            {"x0": 126.0, "x1": 210.0, "top": 50.0, "bottom": 60.0, "text": "communicates"},
            {"x0": 216.0, "x1": 315.0, "top": 49.0, "bottom": 60.0, "text": "directly"},
            {"x0": 321.0, "x1": 390.0, "top": 50.2, "bottom": 60.0, "text": "over"},
            {"x0": 396.0, "x1": 460.0, "top": 50.0, "bottom": 60.0, "text": "VLAN10"},
            {"x0": 50.0, "x1": 140.0, "top": 75.0, "bottom": 85.0, "text": "NextLine"},
        ]
        text = AdvancedPDFParser._words_to_reading_order_text(words, page_width)
        assert text == "PC1 communicates directly over VLAN10\nNextLine"

    def test_text_cleaner_strips_pua_glyphs(self):
        from ragflow.services.cleaners.text_cleaner import clean_blocks
        cleaned = clean_blocks(["Hello\uf0e0 World\uf0b7 item"])
        assert cleaned == ["Hello World item"]


# ---------------------------------------------------------------------------
# DocxParser Full Document
# ---------------------------------------------------------------------------

class TestDocxParserIntegration:
    def test_docx_parse_with_headings_and_tables(self, tmp_path: Path):
        import docx
        from ragflow.services.loaders.text_parsers import DocxParser

        doc_file = tmp_path / "sample.docx"
        d = docx.Document()
        d.add_heading("System Architecture", level=1)
        d.add_paragraph("This is the main architecture description.")
        tbl = d.add_table(rows=2, cols=2)
        tbl.rows[0].cells[0].text = "Component"
        tbl.rows[0].cells[1].text = "Role"
        tbl.rows[1].cells[0].text = "Qdrant"
        tbl.rows[1].cells[1].text = "Vector DB"
        d.save(str(doc_file))

        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".docx"})
        parser = DocxParser(validator=validator)
        parsed = parser.parse(doc_file)

        assert parsed.file_name == "sample.docx"
        assert len(parsed.blocks) >= 3

        types = [b.block_type for b in parsed.blocks]
        assert ChunkType.HEADER in types
        assert ChunkType.TEXT in types
        assert ChunkType.TABLE in types


# ---------------------------------------------------------------------------
# AdvancedPDFParser: Page & Citation Alignment Regression Tests
# ---------------------------------------------------------------------------

class _FakePDFTable:
    def __init__(self, rows, bbox=(10.0, 100.0, 200.0, 160.0)):
        self._rows = rows
        self.bbox = bbox

    def extract(self):
        return self._rows


class _FakePDFPage:
    def __init__(self, lines: list[str], tables: list[_FakePDFTable] | None = None, width: float = 600.0):
        self._lines = lines
        self._tables = tables or []
        self.width = width

    def find_tables(self):
        return self._tables

    def extract_words(self, x_tolerance=3, y_tolerance=3):
        words = []
        y = 20.0
        for line in self._lines:
            x = 20.0
            for token in line.split():
                words.append({
                    "x0": x,
                    "x1": x + 30.0,
                    "top": y,
                    "bottom": y + 10.0,
                    "text": token,
                })
                x += 35.0
            y += 15.0
        return words


class _FakePDFDocument:
    def __init__(self, pages: list[_FakePDFPage]):
        self.pages = pages

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestPDFPageAlignment:
    def _parse_fake_pdf(self, tmp_path: Path, monkeypatch, pages: list[_FakePDFPage], name: str = "synthetic.pdf"):
        from ragflow.services.loaders.advanced_pdf_parser import AdvancedPDFParser

        pdf_file = tmp_path / name
        pdf_file.write_bytes(b"%PDF-1.4\n%synthetic\n")
        monkeypatch.setattr(
            "ragflow.services.loaders.advanced_pdf_parser.pdfplumber.open",
            lambda _path: _FakePDFDocument(pages),
        )
        validator = PathValidator(allowed_base_dir=tmp_path, allowed_extensions={".pdf"})
        parser = AdvancedPDFParser(validator=validator)
        return parser.parse(pdf_file)

    def test_clean_blocks_aligned_preserves_length_with_empties(self):
        blocks = ["Footer\nAlpha", "Footer", "Footer", "Footer\nBeta"]
        aligned = clean_blocks_aligned(blocks, page_count=4)
        assert aligned == ["Alpha", "", "", "Beta"]
        # Existing clean_blocks contract remains unchanged (drops empties)
        assert clean_blocks(blocks, page_count=4) == ["Alpha", "Beta"]

    def test_multiple_pages_without_empty_blocks(self, tmp_path: Path, monkeypatch):
        pages = [
            _FakePDFPage(["Page one body"]),
            _FakePDFPage(["Page two body"]),
            _FakePDFPage(["Page three body"]),
        ]
        parsed = self._parse_fake_pdf(tmp_path, monkeypatch, pages)
        assert [(b.page_number, b.content) for b in parsed.blocks] == [
            (1, "Page one body"),
            (2, "Page two body"),
            (3, "Page three body"),
        ]

    def test_empty_cleaned_block_between_valid_pages_does_not_shift_pages(self, tmp_path: Path, monkeypatch):
        footer = "CONFIDENTIAL COURSE HEADER"
        pages = [
            _FakePDFPage([footer, "Slide one unique content"]),
            _FakePDFPage([footer]),  # Only repeated footer -> becomes empty after cleaning
            _FakePDFPage([footer, "Slide three unique content"]),
            _FakePDFPage([footer, "Slide four unique content"]),
        ]
        parsed = self._parse_fake_pdf(tmp_path, monkeypatch, pages)
        assert [(b.page_number, b.content) for b in parsed.blocks] == [
            (1, "Slide one unique content"),
            (3, "Slide three unique content"),
            (4, "Slide four unique content"),
        ]

    def test_multiple_empty_blocks_across_pages_with_tables_and_chunking(self, tmp_path: Path, monkeypatch):
        footer = "REPEATED FOOTER LINE"
        tbl = _FakePDFTable([["ColA", "ColB"], ["Val1", "Val2"]])
        pages = [
            _FakePDFPage([footer, "Page one text"]),
            _FakePDFPage([footer]),  # Empty after footer strip
            _FakePDFPage([footer, "Page three text"]),
            _FakePDFPage([footer], tables=[tbl]),  # Table on page 4, text becomes empty
            _FakePDFPage(["   "]),  # Whitespace-only page
            _FakePDFPage([footer, "Page six text"]),
        ]
        parsed = self._parse_fake_pdf(tmp_path, monkeypatch, pages)
        assert [(b.page_number, b.block_type, b.content[:15]) for b in parsed.blocks] == [
            (1, ChunkType.TEXT, "Page one text"),
            (3, ChunkType.TEXT, "Page three text"),
            (4, ChunkType.TABLE, "| ColA | ColB |"),
            (6, ChunkType.TEXT, "Page six text"),
        ]

        chunks = list(StructureAwareSplitter(max_tokens=100, overlap_tokens=10).split_document(parsed))
        assert [(c.metadata.page_number, c.metadata.extra["chunk_type"]) for c in chunks] == [
            (1, "text"),
            (3, "text"),
            (4, "table"),
            (6, "text"),
        ]
        assert "Page three text" in chunks[1].content
        assert "Page six text" in chunks[3].content


