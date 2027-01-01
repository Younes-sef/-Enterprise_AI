"""Access-scope models and helpers for shared + private document retrieval isolation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

from ragflow.core.models import DocumentChunk


def normalize_doc_ids(doc_ids: Optional[Sequence[str]]) -> Optional[tuple[str, ...]]:
    """Normalize an optional doc_id sequence into a deduplicated immutable tuple."""
    if doc_ids is None:
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in doc_ids:
        item = str(raw).strip()
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return tuple(cleaned)


@dataclass(frozen=True)
class AccessScope:
    """Retrieval visibility filter scoped to an authenticated user and optional doc_ids."""

    user_id: Optional[str] = None
    scope: Literal["all", "shared", "private"] = "all"
    doc_ids: Optional[tuple[str, ...]] = None


def get_chunk_visibility(chunk: DocumentChunk) -> str:
    """Return 'shared' or 'private' for a chunk (legacy chunks default to 'shared')."""
    raw = chunk.metadata.extra.get("visibility") if chunk.metadata.extra else None
    return raw if raw in {"shared", "private"} else "shared"


def chunk_is_accessible(chunk: DocumentChunk, access_scope: Optional[AccessScope]) -> bool:
    """Evaluate pre-top_k chunk visibility and optional doc_ids for access control."""
    if access_scope is None:
        return True

    vis = get_chunk_visibility(chunk)
    owner = chunk.metadata.tenant_id

    if access_scope.scope == "shared":
        allowed = vis == "shared"
    elif access_scope.scope == "private":
        allowed = (
            vis == "private"
            and access_scope.user_id is not None
            and owner == access_scope.user_id
        )
    elif vis == "shared":
        allowed = True
    else:
        allowed = access_scope.user_id is not None and owner == access_scope.user_id

    if not allowed:
        return False

    if access_scope.doc_ids is not None:
        return chunk.metadata.doc_id in access_scope.doc_ids
    return True
