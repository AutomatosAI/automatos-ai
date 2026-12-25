"""PRD-299 wave 4: ``platform_reprocess_all_documents``, its handler and the rule a server key's call is put to first.

Every document the caller reads is rebuilt from its stored source (chunks and embeddings made again), in the
background, by the loop ``POST /api/documents/reprocess-all`` runs (``services.document_reprocess_all``). It asks a
person in the registry for every caller: it makes an embedding call per chunk across the knowledge base with nobody
choosing each document.

Which documents: those of the workspace the caller reads, and of those only the ones not being processed now (a
document a single reprocess or an upload is rebuilding is skipped, not taken over: two rebuilds of one document's
chunks at once clear each other's). One whose processing began longer ago than ``document_status.STUCK_AFTER`` was
left by a stopped worker: it counts, and the loop takes it. What the caller reads:

- a server key's turn, and a room's, reads only what no team limits and no person keeps
  (``services.document_key_access.reachable_by``): a team's or a person's document is never rebuilt and never
  counted;
- an agent with a team, and a widget turn with a team lock, reads its team's documents and those shared with every
  team (the PRD-124 rule ``platform_search_documents`` keeps);
- any other turn reads every document of the workspace.

A call that would rebuild none is refused with the route's own sentence; on a key's turn nobody is asked about it
(``key_rule``, which ``key_pre_ask`` puts the call to). The handler chooses the documents again when it runs. The
rebuild it starts is the workspace's own (``as_the_workspaces_own``). Its answer: that it started, and how many
documents it is rebuilding.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import or_, text

logger = logging.getLogger(__name__)

REPROCESS_ALL = "platform_reprocess_all_documents"
PROCESSING = "processing"
NONE_TO_REPROCESS = "No documents found to reprocess"
NOT_STARTED = "The documents could not be reprocessed just now; nothing was started. Try again later."
RULE_UNREAD = "The documents could not be counted just now, so nobody was asked. Try again later."
STARTED = "Re-processing {count} documents in the background."
_LEFT_PROCESSING = ("(documents.status = 'processing' "
                    "AND CAST(documents.doc_metadata->>'processing_since' AS timestamptz) < :cutoff)")
_TEAM_RULE = "(documents.team_access = '{}' OR :team = ANY(documents.team_access))"


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _team(db: Any, params: Dict[str, Any]) -> Optional[str]:
    """The team the call reads as: a widget turn's team lock, else the calling agent's team; None for neither."""
    from modules.tools.discovery.handlers_documents import _resolve_agent_team

    return _resolve_agent_team(db, (params or {}).get("_agent_id"))


def documents_to_rebuild(db: Any, workspace_id: Any, params: Dict[str, Any]) -> List[int]:
    """The ids of the documents this call rebuilds (see the module), by id."""
    from core.models import Document
    from modules.rag.ingestion.document_status import STUCK_AFTER
    from services.document_key_access import reachable_by

    left_processing = text(_LEFT_PROCESSING).bindparams(cutoff=datetime.now(timezone.utc) - STUCK_AFTER)
    query = db.query(Document.id).filter(
        Document.workspace_id == workspace_id,
        or_(Document.status.is_(None), Document.status != PROCESSING, left_processing))
    query = reachable_by(query, None)
    team = _team(db, params)
    if team:
        query = query.filter(text(_TEAM_RULE).bindparams(team=team))
    return [row.id for row in query.order_by(Document.id).all()]


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's call is put to before anybody is asked: refused when it would rebuild no document the key
    reads. Fails closed."""
    from starlette.concurrency import run_in_threadpool

    try:
        ids = await run_in_threadpool(documents_to_rebuild, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; fails closed: nobody is asked about documents not counted
        logger.exception("[documents] a key's reprocess-all could not count the documents it reads")
        return _failed(RULE_UNREAD)
    return None if ids else _failed(NONE_TO_REPROCESS)


async def reprocess_all_documents(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Start rebuilding every document the caller reads (see the module)."""
    from core.security.surface import as_the_workspaces_own
    from services.document_reprocess_all import start_reprocessing

    ids = documents_to_rebuild(db, workspace_id, params or {})
    if not ids:
        return _failed(NONE_TO_REPROCESS)
    with as_the_workspaces_own():  # the rebuild is the workspace's own later work
        started = start_reprocessing(str(workspace_id), ids)
    if not started:
        return _failed(NOT_STARTED)
    logger.info("[documents] reprocessing %d documents of workspace %s", len(ids), workspace_id)
    return {"success": True, "status": "started", "documents": len(ids), "message": STARTED.format(count=len(ids))}


__all__ = ["NONE_TO_REPROCESS", "NOT_STARTED", "REPROCESS_ALL", "RULE_UNREAD", "STARTED", "documents_to_rebuild",
           "key_rule", "reprocess_all_documents"]
