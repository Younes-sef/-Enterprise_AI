"""
Stage 2 — Text Cleaning & Artifact Removal.

Strips running headers/footers, normalises whitespace and hyphenated line-breaks.
Pure, stateless, side-effect-free functions.
"""
import re
from collections import Counter
from typing import List

from loguru import logger

from ragflow.config import settings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean_blocks_aligned(raw_blocks: List[str], page_count: int = 1) -> List[str]:
    """
    Clean raw blocks while preserving strict 1-to-1 positional alignment.

    Unlike `clean_blocks`, empty cleaned blocks are retained as `""` at their
    original index so callers zipping against source block metadata never drift.
    """
    footer_phrases = _detect_repeating_phrases(raw_blocks, page_count)
    if footer_phrases:
        logger.debug(f"Stripping {len(footer_phrases)} header/footer phrase(s).")

    aligned: List[str] = []
    for block in raw_blocks:
        text = _strip_footer_phrases(block, footer_phrases)
        text = _normalize_whitespace(text)
        text = _dehyphenate(text)
        aligned.append(text)

    return aligned


def clean_blocks(raw_blocks: List[str], page_count: int = 1) -> List[str]:
    """
    Apply the full cleaning pipeline to a list of per-block text strings.

    Steps:
      1. Identify and remove recurring header/footer phrases.
      2. Normalise whitespace and de-hyphenate broken words.

    Args:
        raw_blocks: List of text blocks (one per PDF page or DOCX paragraph).
        page_count:  Total number of document pages (used for repeat-ratio calc).

    Returns:
        Cleaned list of non-empty strings.
    """
    return [text for text in clean_blocks_aligned(raw_blocks, page_count) if text]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _detect_repeating_phrases(blocks: List[str], page_count: int) -> set[str]:
    """
    Return phrases that repeat across many blocks (heuristic for headers/footers).

    A phrase is considered a running header/footer when:
    - It appears on at least MIN_FOOTER_REPEAT_PAGES different blocks.
    - It is short enough (≤ MAX_FOOTER_PHRASE_TOKENS words).
    """
    min_repeats = settings.MIN_FOOTER_REPEAT_PAGES
    max_words   = settings.MAX_FOOTER_PHRASE_TOKENS

    # Collect the first and last line of every block as candidates
    candidates: List[str] = []
    for block in blocks:
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if lines:
            candidates.append(lines[0])
        if len(lines) > 1:
            candidates.append(lines[-1])

    freq = Counter(candidates)
    footer_phrases: set[str] = set()
    for phrase, count in freq.items():
        word_count = len(phrase.split())
        if count >= min_repeats and 0 < word_count <= max_words:
            footer_phrases.add(phrase)

    return footer_phrases


def _strip_footer_phrases(text: str, phrases: set[str]) -> str:
    """Remove known header/footer lines from text."""
    if not phrases:
        return text
    lines = text.splitlines()
    cleaned = [l for l in lines if l.strip() not in phrases]
    return "\n".join(cleaned)


def _normalize_whitespace(text: str) -> str:
    """Strip PDF Private-Use-Area font glyphs, collapse blank lines, normalise tabs/spaces."""
    # Remove Private-Use-Area symbol glyphs (e.g., Wingdings arrows like \uf0e0) without extra spaces
    text = re.sub(r"[ \t]*[\ue000-\uf8ff]+[ \t]*", " ", text)
    # Collapse 3+ blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Replace tabs with spaces
    text = text.replace("\t", "    ")
    # Strip leading/trailing spaces produced at line edges by stripped glyphs
    lines = [l.rstrip() for l in text.splitlines()]
    return "\n".join(lines).strip()


def _dehyphenate(text: str) -> str:
    """
    Rejoin words split across lines with a hyphen.
    Example: 'architec-\nture' -> 'architecture'
    """
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)
