"""Internal Markdown table formatting utilities shared by document parsers."""
from __future__ import annotations

from typing import Sequence


def rows_to_markdown_table(rows: Sequence[Sequence[object]] | None, *, min_rows: int = 1) -> str:
    """Normalize table cells and serialize rows into a pipe-delimited Markdown table."""
    if not rows or len(rows) < min_rows:
        return ""

    normalized: list[list[str]] = [
        ["" if cell is None else str(cell).replace("\n", " ").strip() for cell in row]
        for row in rows
    ]
    header = normalized[0]
    if not header:
        return ""

    separator = ["---"] * len(header)
    md_rows = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in normalized[1:]:
        padded = list(row)
        while len(padded) < len(header):
            padded.append("")
        md_rows.append("| " + " | ".join(padded[: len(header)]) + " |")

    return "\n".join(md_rows)
