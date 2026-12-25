"""The knowledge base search: extracted formulas, tables and images whose text holds what was typed.

Each kind of item has a table of its own, searched on its own text columns within one workspace.
"""
from __future__ import annotations

from typing import Any, List, NamedTuple, Optional, Sequence

from sqlalchemy import text
from sqlalchemy.orm import Session

EVERYTHING = "*"  # what the page sends when nothing is typed
LIKE_ESCAPE = "\\"

_FORMULAS = text("""
    SELECT f.id, 'formula' AS kb_type,
           LEFT(f.latex, 100) AS title,
           LEFT(COALESCE(f.ascii_math, f.latex), 300) AS content_snippet,
           1.0 AS relevance_score, 1.0 AS quality_score, f.created_at
    FROM kb_formulas f
    WHERE f.workspace_id = :workspace_id
      AND (CAST(:pattern AS text) IS NULL
           OR f.latex ILIKE :pattern OR f.ascii_math ILIKE :pattern)
    ORDER BY f.created_at DESC
    LIMIT :limit
""")
_TABLES = text("""
    SELECT t.id, 'table' AS kb_type,
           'Table' AS title,
           LEFT(COALESCE(t.markdown_representation, ''), 300) AS content_snippet,
           1.0 AS relevance_score, 1.0 AS quality_score, t.created_at
    FROM kb_tables t
    WHERE t.workspace_id = :workspace_id
      AND (CAST(:pattern AS text) IS NULL
           OR t.markdown_representation ILIKE :pattern OR t.caption ILIKE :pattern)
    ORDER BY t.created_at DESC
    LIMIT :limit
""")
_IMAGES = text("""
    SELECT i.id, 'image' AS kb_type,
           COALESCE(i.alt_text, 'Image') AS title,
           LEFT(COALESCE(i.description, i.detected_text, ''), 300) AS content_snippet,
           1.0 AS relevance_score, 1.0 AS quality_score, i.created_at
    FROM kb_images i
    WHERE i.workspace_id = :workspace_id
      AND (CAST(:pattern AS text) IS NULL
           OR i.description ILIKE :pattern OR i.detected_text ILIKE :pattern
           OR i.alt_text ILIKE :pattern OR i.caption ILIKE :pattern)
    ORDER BY i.created_at DESC
    LIMIT :limit
""")


class _Kind(NamedTuple):
    name: str
    statement: Any
    untitled: str  # the title of an item that has none


_KINDS = (_Kind("formula", _FORMULAS, "Formula"), _Kind("table", _TABLES, "Table"), _Kind("image", _IMAGES, "Image"))


def contains_pattern(query: Optional[str]) -> Optional[str]:
    """The ILIKE pattern for text holding ``query`` exactly as typed, or None to match everything."""
    words = (query or "").strip()
    if not words or words == EVERYTHING:
        return None
    escaped = words.replace(LIKE_ESCAPE, LIKE_ESCAPE * 2)
    for wildcard in ("%", "_"):
        escaped = escaped.replace(wildcard, LIKE_ESCAPE + wildcard)
    return f"%{escaped}%"


def matching_items(db: Session, workspace_id: Any, query: Optional[str], kb_types: Optional[Sequence[str]],
                   limit: int) -> List[dict]:
    """The newest ``limit`` items of the workspace that hold ``query``, newest first, as the search
    answers them. ``kb_types`` narrows the kinds; none given searches all."""
    params = {"workspace_id": workspace_id, "limit": limit, "pattern": contains_pattern(query)}
    found = [
        {
            "id": row.id,
            "kb_type": row.kb_type,
            "title": row.title or kind.untitled,
            "content_snippet": row.content_snippet or "",
            "relevance_score": float(row.relevance_score),
            "quality_score": float(row.quality_score),
            "created_at": row.created_at,
        }
        for kind in _KINDS if not kb_types or kind.name in kb_types
        for row in db.execute(kind.statement, params).fetchall()
    ]
    return sorted(found, key=lambda item: item["created_at"], reverse=True)[:limit]


__all__ = ["contains_pattern", "matching_items"]
