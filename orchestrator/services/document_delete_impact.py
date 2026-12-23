"""What deleting one knowledge document removes (``GET /api/documents/{id}/delete-impact``, PRD-299 wave 4).

Moved out of ``api/documents.py`` so the route and ``platform_list_documents`` (with ``document_id``) read one
function. For the document it is given (the caller has already found it in its workspace, by its own reach rule):

- ``vector_chunks``: its rows in ``document_chunks``;
- ``embeddings``: those of them that carry an embedding, where the chunk store keeps one (a store with no
  ``embedding`` column counts none);
- ``references``: how many times it was used (``document_usage`` rows), where that table exists; a count of
  rows, never who used it;
- ``storage_freed_mb``: its file's size in megabytes, unrounded (each caller words it).

Reads only: no row is written, and a missing table or column is looked up first rather than tried.
"""
from __future__ import annotations

from typing import Any, Dict

from sqlalchemy import text

BYTES_PER_MB = 1024 * 1024
CHUNKS_TABLE = "document_chunks"
USAGE_TABLE = "document_usage"
EMBEDDING_COLUMN = "embedding"

_TABLE_EXISTS = text("SELECT to_regclass(:table) IS NOT NULL")
_COLUMN_EXISTS = text(
    "SELECT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() "
    "AND table_name = :table AND column_name = :column)"
)
_CHUNKS = text("SELECT COUNT(*) FROM document_chunks WHERE document_id = :document_id")
_EMBEDDED = text("SELECT COUNT(*) FROM document_chunks WHERE document_id = :document_id AND embedding IS NOT NULL")
_USES = text("SELECT COUNT(DISTINCT id) FROM document_usage WHERE document_id = :document_id")


def _exists(db: Any, table: str) -> bool:
    return bool(db.execute(_TABLE_EXISTS, {"table": table}).scalar())


def _has_column(db: Any, table: str, column: str) -> bool:
    return bool(db.execute(_COLUMN_EXISTS, {"table": table, "column": column}).scalar())


def _count(db: Any, statement: Any, document_id: int) -> int:
    return int(db.execute(statement, {"document_id": document_id}).scalar() or 0)


def delete_impact(db: Any, document: Any) -> Dict[str, Any]:
    """What deleting ``document`` (a ``Document`` row) removes: see the module. A new dict."""
    chunks = _count(db, _CHUNKS, document.id) if _exists(db, CHUNKS_TABLE) else 0
    embedded = (_count(db, _EMBEDDED, document.id)
                if chunks and _has_column(db, CHUNKS_TABLE, EMBEDDING_COLUMN) else 0)
    references = _count(db, _USES, document.id) if _exists(db, USAGE_TABLE) else 0
    size = document.file_size or 0
    return {"vector_chunks": chunks, "embeddings": embedded, "references": references,
            "storage_freed_mb": size / BYTES_PER_MB}


__all__ = ["BYTES_PER_MB", "delete_impact"]
