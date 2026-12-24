"""The real BM25 sparse leg (PRD-188 S3) — the reader the index never had.

``document_chunks.search_vector`` (tsvector + GIN + maintenance trigger on
every insert/update, migration 20260218) has been paid for on every chunk
write since RAG v3 — and until this module, nothing live read it: "hybrid
search" fused vector variants against themselves. This leg turns that dead
cost into the lexical half of real dense+sparse hybrid: exact-term queries
(SKUs, error codes, names — where pure-vector fails hardest) rank by Postgres
``ts_rank`` and fuse into the same RRF as the dense candidates.

Scope: workspace-scoped through the resolved :class:`RetrievalFilters` from
``build_retrieval_filters`` — the PRD-157 fail-closed choke point. No
workspace ⇒ ``[]`` without touching the database. Team restrictions are NOT
re-implemented here: sparse candidates carry ``document_id`` and flow through
the same downstream ``_filter_by_team`` the dense candidates do — one policy,
one place.

Do NOT resurrect ``EnhancedVectorStore._hybrid_search`` — that dead reader is
the vector-substrate kill-list's to delete; this is the clean, small one.
"""
import asyncio
import json
import logging
from typing import Any, Dict, List

from sqlalchemy import text

from modules.rag.retrieval_filters import RetrievalFilters

logger = logging.getLogger(__name__)

_BM25_SQL = text("""
    SELECT dc.id,
           dc.document_id,
           dc.chunk_index,
           dc.content,
           dc.metadata,
           dc.parent_content,
           dc.headers,
           d.filename AS source_file,
           ts_rank(dc.search_vector, plainto_tsquery('english', :query)) AS score
    FROM document_chunks dc
    JOIN documents d ON d.id = dc.document_id
    WHERE d.workspace_id = CAST(:workspace_id AS uuid)
      AND dc.search_vector @@ plainto_tsquery('english', :query)
    ORDER BY score DESC, dc.id
    LIMIT :limit
""")


async def _fetch_rows(query: str, workspace_id: str, limit: int) -> List[Any]:
    """The matching chunks, read in a worker thread on a connection from the app's pool."""
    return await asyncio.to_thread(_read_rows, query, workspace_id, limit)


def _read_rows(query: str, workspace_id: str, limit: int) -> List[Any]:
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        params = {"query": query, "workspace_id": workspace_id, "limit": limit}
        return list(db.execute(_BM25_SQL, params).mappings().all())
    finally:
        db.close()


def _as_dict(value: Any, default: Dict) -> Dict:
    """A JSON column as a dict, whether the driver decoded it or handed over its text."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        try:
            loaded = json.loads(value)
            return loaded if isinstance(loaded, dict) else default
        except (ValueError, TypeError):
            return default
    return default


async def bm25_search(query: str, filters: RetrievalFilters, limit: int = 20) -> List[Dict]:
    """Workspace-scoped lexical candidates in the dense leg's exact shape.

    Fail-closed: an empty query or a scope without a workspace returns ``[]``
    before any database work. ``similarity`` is the max-normalised ``ts_rank``
    of the result set (relative lexical strength on the [0,1] scale downstream
    scoring expects); the RRF fusion is rank-based, so the normalisation never
    changes fusion order — it only keeps the metadata honest.
    """
    if not query or not query.strip():
        return []
    if filters is None or not filters.workspace_id:
        logger.warning("bm25_search without workspace scope — failing closed to []")
        return []

    rows = await _fetch_rows(query, str(filters.workspace_id), limit)
    if not rows:
        return []

    top_score = max(float(r["score"]) for r in rows) or 1.0
    candidates: List[Dict] = []
    for r in rows:
        source_file = r["source_file"] or "unknown"
        metadata = _as_dict(r["metadata"], {})
        candidates.append(
            {
                "id": f"pg-chunk-{r['id']}",
                "content": r["content"] or "",
                "source_file": source_file,
                "document_id": r["document_id"],
                "file_type": source_file.rsplit(".", 1)[-1] if "." in source_file else "",
                "similarity": float(r["score"]) / top_score,
                "metadata": {**metadata, "chunk_index": r["chunk_index"], "retrieval_leg": "bm25"},
                "parent_content": r["parent_content"],
                "headers": _as_dict(r["headers"], {}),
            }
        )
    logger.debug(
        f"BM25 sparse leg: {len(candidates)} candidates (workspace={filters.workspace_id})"
    )
    return candidates
