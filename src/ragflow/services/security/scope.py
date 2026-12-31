"""Access-scope models and helpers for shared + private document retrieval isolation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from ragflow.core.models import DocumentChunk


@dataclass(frozen=True)
class AccessScope:
    """Retrieval visibility filter scoped to an authenticated user."""

    user_id: Optional[str] = None
    scope: Literal["all", "shared", "private"] = "all"


def get_chunk_visibility(chunk: DocumentChunk) -> str:
    """Return 'shared' or 'private' for a chunk (legacy chunks default to 'shared')."""
    raw = chunk.metadata.extra.get("visibility") if chunk.metadata.extra else None
    return raw if raw in {"shared", "private"} else "shared"


def chunk_is_accessible(chunk: DocumentChunk, access_scope: Optional[AccessScope]) -> bool:
    """Evaluate pre-top_k chunk visibility for shared + private access control."""
    if access_scope is None:
        return True

    vis = get_chunk_visibility(chunk)
    owner = chunk.metadata.tenant_id

    if access_scope.scope == "shared":
        return vis == "shared"
    if access_scope.scope == "private":
        return (
            vis == "private"
            and access_scope.user_id is not None
            and owner == access_scope.user_id
        )
    # scope == "all"
    if vis == "shared":
        return True
    return access_scope.user_id is not None and owner == access_scope.user_id
