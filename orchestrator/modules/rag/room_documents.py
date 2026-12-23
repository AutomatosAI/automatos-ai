"""PRD-289 Wave 1 (§5.6, US-106): a room's turn retrieves only the documents the room may read.

A search in a room's turn (``core.security.room_turn``) is ``shared_only``
(``modules.rag.retrieval_filters``): only documents no team limits and no person keeps. Every candidate
source of ``RAGService._retrieve_impl`` (the dense search, the owner leg, the BM25 leg, the multi-query
fusion, the team post-filter, the re-ranker) meets at ``_expand_to_parent_context``, which every search
with candidates passes through before its passages are chosen. ``keeps_a_rooms_documents`` wraps it: in a
room's turn the candidates are narrowed there, through ``allowed_document_ids`` (the same fail-closed
helper), and a candidate that names no document is dropped, since the rule cannot be read for it. A check
that fails keeps nothing. Any other turn's candidates pass as they came.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from core.security.surface import reads_only_the_shared

logger = logging.getLogger(__name__)

Expand = Callable[..., Awaitable[List[Dict[str, Any]]]]


def rooms_candidates(service: Any, candidates: List[Dict[str, Any]], workspace_id: Optional[str],
                     filters: Any) -> List[Dict[str, Any]]:
    """The candidates whose document the room may read (``filters``, a room's); [] when it can't be read."""
    from core.database.database import SessionLocal
    from modules.rag.retrieval_filters import allowed_document_ids

    named = [(candidate, service._candidate_doc_id(candidate)) for candidate in candidates]
    db = SessionLocal()
    try:
        allowed = allowed_document_ids(db, {doc_id for _, doc_id in named if doc_id}, filters)
    finally:
        db.close()
    return [candidate for candidate, doc_id in named if doc_id and doc_id in allowed]


def keeps_a_rooms_documents(expand: Expand) -> Expand:
    """Wrap ``RAGService._expand_to_parent_context``: in a room's turn, only the candidates of documents
    the room may read go on."""
    @functools.wraps(expand)
    async def wrapped(self: Any, candidates: List[Dict[str, Any]], expand_window: int = 1,
                      workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if reads_only_the_shared() and candidates:
            candidates = await _narrowed(self, candidates, workspace_id)
        return await expand(self, candidates, expand_window, workspace_id=workspace_id)
    return wrapped


async def _narrowed(service: Any, candidates: List[Dict[str, Any]],
                    workspace_id: Optional[str]) -> List[Dict[str, Any]]:
    from modules.rag.retrieval_filters import build_retrieval_filters

    try:
        filters = build_retrieval_filters(workspace_id=workspace_id or getattr(service, "_workspace_id", None))
        return await asyncio.to_thread(rooms_candidates, service, candidates, workspace_id, filters)
    except Exception:  # noqa: BLE001 — fail closed (RetrievalScopeError too): a room reads nothing it can't check
        logger.exception("[rooms] a room's document check failed; no passage is kept")
        return []


__all__ = ["keeps_a_rooms_documents", "rooms_candidates"]
