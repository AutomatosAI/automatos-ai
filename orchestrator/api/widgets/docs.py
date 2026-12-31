"""
Widget Docs API — Team-Scoped Document Search
==============================================

REST endpoints for document search and retrieval with PRD-124 team-based
access control.  All queries honour the ``team_access`` column so agents
and widgets only see documents tagged for their team.

Prefix: ``/docs`` (mounted under ``/api/widgets``)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.widgets.auth import WidgetAuthContext, require_permission
from core.database.database import get_db
from core.team_access import TEAM_FILTER_CLAUSE, effective_team as _effective_team_raw

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/docs", tags=["Widget Docs"])

SEARCH_DEFAULT_LIMIT = 10
SEARCH_MAX_LIMIT = 50
SNIPPET_MAX_CHARS = 200
UNTITLED_DOCUMENT = "Untitled"

_SEARCH_SELECT_FROM = (
    "SELECT d.id, COALESCE(NULLIF(d.original_filename, ''), d.filename) AS title, "
    "COALESCE(matched_chunk.content, first_chunk.content, '') AS snippet_source, "
    "d.team_access "
    "FROM documents d "
    "LEFT JOIN LATERAL ("
    "SELECT dc.content FROM document_chunks dc "
    "WHERE dc.document_id = d.id AND dc.content ILIKE :q ESCAPE '\\' "
    "ORDER BY dc.chunk_index ASC LIMIT 1"
    ") matched_chunk ON TRUE "
    "LEFT JOIN LATERAL ("
    "SELECT dc.content FROM document_chunks dc "
    "WHERE dc.document_id = d.id "
    "ORDER BY dc.chunk_index ASC LIMIT 1"
    ") first_chunk ON matched_chunk.content IS NULL "
    "WHERE d.workspace_id = CAST(:ws AS uuid) "
    "AND (COALESCE(NULLIF(d.original_filename, ''), d.filename) ILIKE :q ESCAPE '\\' "
    "OR matched_chunk.content IS NOT NULL)"
)
_SEARCH_ORDER_LIMIT = "ORDER BY d.upload_date DESC NULLS LAST, d.id DESC LIMIT :limit"
_SEARCH_SQL = " ".join((_SEARCH_SELECT_FROM, _SEARCH_ORDER_LIMIT))
_TEAM_SEARCH_SQL = " ".join((_SEARCH_SELECT_FROM, TEAM_FILTER_CLAUSE, _SEARCH_ORDER_LIMIT))

_CATEGORIES_WHERE = (
    "SELECT tag, COUNT(*) AS cnt "
    "FROM documents, UNNEST(team_access) AS tag "
    "WHERE workspace_id = CAST(:ws AS uuid)"
)
_CATEGORIES_GROUP_ORDER = "GROUP BY tag ORDER BY cnt DESC, tag ASC"
_CATEGORIES_SQL = " ".join((_CATEGORIES_WHERE, _CATEGORIES_GROUP_ORDER))
_TEAM_CATEGORIES_SQL = " ".join((_CATEGORIES_WHERE, TEAM_FILTER_CLAUSE, _CATEGORIES_GROUP_ORDER))

_DETAIL_SQL = (
    "SELECT id, COALESCE(NULLIF(original_filename, ''), filename) AS title, "
    "team_access, doc_metadata, upload_date "
    "FROM documents "
    "WHERE id = :doc_id AND workspace_id = CAST(:ws AS uuid)"
)
_TEAM_DETAIL_SQL = " ".join((_DETAIL_SQL, TEAM_FILTER_CLAUSE))
_CHUNKS_SQL = (
    "SELECT content FROM document_chunks "
    "WHERE document_id = :doc_id ORDER BY chunk_index ASC"
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class DocsSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query")
    limit: int = Field(default=SEARCH_DEFAULT_LIMIT, ge=1, le=SEARCH_MAX_LIMIT, description="Max results")
    team: Optional[str] = Field(None, description="Team filter override")


class DocsSearchItem(BaseModel):
    id: str
    title: str
    snippet: str
    tags: Optional[List[str]] = None


class DocsSearchResponse(BaseModel):
    query: str
    results: List[DocsSearchItem]
    total: int


class DocsDetailResponse(BaseModel):
    id: str
    title: str
    content: str
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None


class DocsCategoryItem(BaseModel):
    tag: str
    count: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _effective_team(auth: WidgetAuthContext, request_team: Optional[str]) -> Optional[str]:
    """API key team overrides request-level team parameter (normalized)."""
    return _effective_team_raw(auth.team, request_team)


def _escape_like(value: str) -> str:
    """Escape SQL LIKE wildcards so literal '%', '_' and '\\' match as characters."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# ---------------------------------------------------------------------------
# POST /docs/search
# ---------------------------------------------------------------------------

@router.post("/search", response_model=DocsSearchResponse)
def docs_search(
    body: DocsSearchRequest,
    auth: WidgetAuthContext = Depends(require_permission("documents:read")),
    db: Session = Depends(get_db),
) -> DocsSearchResponse:
    """Search workspace documents by filename and chunk text, scoped by team_access."""
    team = _effective_team(auth, body.team)
    params: Dict[str, Any] = {
        "ws": str(auth.workspace_id),
        "q": f"%{_escape_like(body.query)}%",
        "limit": body.limit,
    }
    if team:
        params["team"] = team

    rows = db.execute(text(_TEAM_SEARCH_SQL if team else _SEARCH_SQL), params).fetchall()

    results = [
        DocsSearchItem(
            id=str(row.id),
            title=row.title or UNTITLED_DOCUMENT,
            snippet=(row.snippet_source or "")[:SNIPPET_MAX_CHARS],
            tags=list(row.team_access) if row.team_access else [],
        )
        for row in rows
    ]

    return DocsSearchResponse(query=body.query, results=results, total=len(results))


# ---------------------------------------------------------------------------
# GET /docs/categories
# ---------------------------------------------------------------------------

@router.get("/categories", response_model=List[DocsCategoryItem])
def docs_categories(
    team: Optional[str] = Query(None, description="Team filter"),
    auth: WidgetAuthContext = Depends(require_permission("documents:read")),
    db: Session = Depends(get_db),
) -> List[DocsCategoryItem]:
    """Return distinct tags from team-scoped documents."""
    effective = _effective_team(auth, team)
    params: Dict[str, Any] = {"ws": str(auth.workspace_id)}
    if effective:
        params["team"] = effective

    rows = db.execute(
        text(_TEAM_CATEGORIES_SQL if effective else _CATEGORIES_SQL),
        params,
    ).fetchall()

    return [DocsCategoryItem(tag=row.tag, count=row.cnt) for row in rows]


# ---------------------------------------------------------------------------
# GET /docs/{document_id}
# ---------------------------------------------------------------------------

@router.get("/{document_id}", response_model=DocsDetailResponse)
def docs_detail(
    document_id: int,
    team: Optional[str] = Query(None, description="Team filter"),
    auth: WidgetAuthContext = Depends(require_permission("documents:read")),
    db: Session = Depends(get_db),
) -> DocsDetailResponse:
    """Retrieve a single document with chunk content reassembled, 404 if team-blocked."""
    effective = _effective_team(auth, team)
    params: Dict[str, Any] = {"ws": str(auth.workspace_id), "doc_id": document_id}
    if effective:
        params["team"] = effective

    row = db.execute(
        text(_TEAM_DETAIL_SQL if effective else _DETAIL_SQL),
        params,
    ).fetchone()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    chunk_rows = db.execute(text(_CHUNKS_SQL), {"doc_id": document_id}).fetchall()
    content = "\n\n".join(r.content for r in chunk_rows if r.content)

    return DocsDetailResponse(
        id=str(row.id),
        title=row.title or UNTITLED_DOCUMENT,
        content=content,
        tags=list(row.team_access) if row.team_access else [],
        metadata=row.doc_metadata if isinstance(row.doc_metadata, dict) else None,
        created_at=row.upload_date.isoformat() if row.upload_date else None,
    )
