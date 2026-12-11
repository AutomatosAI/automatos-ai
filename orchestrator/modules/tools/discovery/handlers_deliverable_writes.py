"""Handlers for a Deliverable's writes (PRD-299 wave 4): delete it, add it to the knowledge base, take it back out.

Each calls the function its REST route calls, scoped to the caller's workspace:

- ``delete_deliverable``: ``DeliverableService.soft_delete`` (``DELETE /api/deliverables/{id}``): it sets
  ``deleted_at`` on the Deliverable's own table (a blog post's, an agent report's, or the Deliverables').
- ``add_deliverable_to_knowledge``: ``services.owner_knowledge.add_deliverable`` (``POST .../knowledge``): its file is
  filed once as the owner's document; adding it again answers with the copy already filed. The document names its
  uploader as an upload by Auto or by a key does (``document_key_writes.uploader``), and the ingestion it starts is
  the workspace's own (``as_the_workspaces_own``).
- ``remove_deliverable_from_knowledge``: ``owner_knowledge.remove_deliverable`` (``DELETE .../knowledge``): its
  copies go, the Deliverable stays. On a turn that reads only what no team limits and no person keeps (a key's, a
  room's) a copy outside that answers the Deliverable as not found, and nothing is removed.

What a server key may name and reads back is ``deliverable_key_writes``'s (the wrappers in the handler table).
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.deliverable_key_writes import (
    DELIVERABLE_ID,
    NOT_FOUND,
    WRITE_FAILED,
    copies_out_of_reach,
    deliverable_uuid,
    id_refusal,
    knowledge_copies,
)

logger = logging.getLogger(__name__)


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


async def delete_deliverable(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Soft-delete one Deliverable of the workspace, as ``DELETE /api/deliverables/{id}`` does."""
    from services.deliverable_service import DeliverableService

    said = params.get(DELIVERABLE_ID)
    problem = id_refusal(said)
    if problem:
        return _failed(problem)
    return DeliverableService(db, workspace_id).soft_delete(deliverable_uuid(said))


async def add_deliverable_to_knowledge(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """File one Deliverable's document as the owner's document, once (``owner_knowledge.add_deliverable``)."""
    from core.security.surface import as_the_workspaces_own
    from modules.tools.discovery.document_key_writes import uploader
    from services.owner_knowledge import NotFound, Refused, add_deliverable

    said = params.get(DELIVERABLE_ID)
    problem = id_refusal(said)
    if problem:
        return _failed(problem)
    by = uploader()  # read on the caller's turn: the key (or Auto) the document names as its uploader
    try:
        with as_the_workspaces_own():  # the ingestion the upload starts is the workspace's own
            return await add_deliverable(db, workspace_id, deliverable_uuid(said), by=by)
    except (NotFound, Refused) as refused:
        return _failed(str(refused))
    except Exception:  # noqa: BLE001 — logged; the caller is told it was not added
        logger.exception("[deliverables] Deliverable %s could not be added to knowledge", said)
        return _failed(WRITE_FAILED)


async def remove_deliverable_from_knowledge(db: Session, workspace_id: UUID,
                                            params: Dict[str, Any]) -> Dict[str, Any]:
    """Remove the owner's copies of one Deliverable (``owner_knowledge.remove_deliverable``); see the module."""
    from services.owner_knowledge import NotFound, remove_deliverable

    said = params.get(DELIVERABLE_ID)
    problem = id_refusal(said)
    if problem:
        return _failed(problem)
    ident = deliverable_uuid(said)
    if copies_out_of_reach(db, workspace_id, knowledge_copies(db, workspace_id, ident)):
        return _failed(NOT_FOUND)
    try:
        return remove_deliverable(db, workspace_id, ident)
    except NotFound as missing:
        return _failed(str(missing))


__all__ = ["add_deliverable_to_knowledge", "delete_deliverable", "remove_deliverable_from_knowledge"]
