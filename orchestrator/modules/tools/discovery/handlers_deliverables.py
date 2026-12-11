"""Deliverable handlers for PlatformActionExecutor (PRD-164 S3).

Thin wrappers over the existing ``DeliverableService`` (v_workspace_outputs)
— list/get only; writes stay with the native services (PRD-133b).
"""

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.deliverable_counts import with_counts
from modules.tools.execution.shown_reads import deliverable_link, shown_chars, text_to_show

logger = logging.getLogger(__name__)

_MAX_LIST_LIMIT = 50
_DEFAULT_LIST_LIMIT = 20
# platform_list_deliverables' exclude_source_types: at most this many origins, each a plain name.
_MAX_EXCLUDED_ORIGINS = 10
EXCLUDED_ORIGINS_REFUSED = 'exclude_source_types must be a list of origins, such as ["social_post"]'


def excluded_origins(value: Any) -> Optional[str]:
    """The origins a call leaves out, as the service takes them (comma-separated); None for none.
    PRD-251C US-C105: Socials research leaves out ``social_post``, a post's own files."""
    if value in (None, "", []):
        return None
    origins = [value] if isinstance(value, str) else value
    if not isinstance(origins, (list, tuple)) or len(origins) > _MAX_EXCLUDED_ORIGINS:
        raise ValueError(EXCLUDED_ORIGINS_REFUSED)
    if not all(isinstance(origin, str) and origin.strip() and "," not in origin for origin in origins):
        raise ValueError(EXCLUDED_ORIGINS_REFUSED)
    return ",".join(origin.strip() for origin in origins)


def _without_links(row: Dict[str, Any]) -> Dict[str, Any]:
    """``row`` as a server key's turn reads it (PRD-299 US-103): its id, metadata and, asked for, its text, never
    a link to its file. A Deliverable's link is an app route behind a member's sign-in today; a key cannot open
    one, and whatever a later source stores as a link is never handed to a key. What made it is named by kind
    (``source_type``); the source's own id is another category's, so only a card's is given, to a key that also
    holds tasks:read."""
    from core.auth.scopes import TASKS_READ
    from core.security.surface import key_reads, server_key_turn
    from services.deliverable_tags import CARD_SOURCE_TYPE

    if not server_key_turn():
        return row
    a_card_it_reads = row.get("source_type") == CARD_SOURCE_TYPE and key_reads(TASKS_READ)
    left_out = ("preview_url",) if a_card_it_reads else ("preview_url", "source_id")
    return {key: value for key, value in row.items() if key not in left_out}


def _compact_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Trim a deliverable row to the fields an agent needs in-context."""
    return _without_links({
        "id": row.get("id"),
        "title": row.get("title"),
        "artifact_type": row.get("artifact_type"),
        "source_type": row.get("source_type"),
        "source_id": row.get("source_id"),
        "agent_id": row.get("agent_id"),
        "agent_name": row.get("agent_name"),
        "file_path": row.get("file_path"),
        "file_type": row.get("file_type"),
        "preview_url": row.get("preview_url"),
        "status": row.get("status"),
        "summary": row.get("summary"),
        "created_at": row.get("created_at"),
    })


async def list_deliverables(
    db: Session, workspace_id: UUID, params: Dict[str, Any]
) -> Dict[str, Any]:
    """List workspace deliverables. ``mine=true`` scopes to the calling agent
    (``_agent_id`` is injected by the execution context, same as reports)."""
    from services.deliverable_service import DeliverableService

    agent_id = params.get("agent_id")
    if params.get("mine"):
        caller_id = params.get("_agent_id")
        if not caller_id:
            return {
                "success": False,
                "error": "mine=true but the calling agent could not be determined",
            }
        agent_id = caller_id

    if agent_id is not None:
        try:
            agent_id = int(agent_id)
        except (TypeError, ValueError):
            return {"success": False, "error": "agent_id must be an integer"}

    try:
        limit = max(1, min(int(params.get("limit") or _DEFAULT_LIST_LIMIT), _MAX_LIST_LIMIT))
    except (TypeError, ValueError):
        limit = _DEFAULT_LIST_LIMIT
    try:
        excluded = excluded_origins(params.get("exclude_source_types"))
    except ValueError as exc:
        return {"success": False, "error": str(exc)}

    svc = DeliverableService(db, workspace_id)
    result = svc.list_deliverables(
        artifact_type=params.get("artifact_type"),
        source_type=params.get("source_type"),
        source_type_exclude=excluded,
        source_id=params.get("source_id"),
        agent_id=agent_id,
        search=params.get("search"),
        limit=limit,
    )
    if not result.get("success"):
        return {"success": False, "error": result.get("error", "list failed")}

    listed = {
        "success": True,
        "count": len(result.get("deliverables", [])),
        "total": result.get("total", 0),
        "deliverables": [_compact_row(r) for r in result.get("deliverables", [])],
    }
    return with_counts(svc, params, listed)  # PRD-299 W4: GET /api/deliverables/stats's counts, asked for


async def get_deliverable(
    db: Session, workspace_id: UUID, params: Dict[str, Any]
) -> Dict[str, Any]:
    """Fetch one deliverable; optionally include its text content, for the owner to see (F413)."""
    from services.deliverable_service import DeliverableService

    deliverable_id = params.get("deliverable_id")
    if not deliverable_id or not str(deliverable_id).strip():
        return {"success": False, "error": "Missing required parameter: deliverable_id"}

    include_content = bool(params.get("include_content", False))

    svc = DeliverableService(db, workspace_id)
    result = await svc.get_deliverable(
        str(deliverable_id), include_content=include_content
    )
    if not result.get("success"):
        return {"success": False, "error": result.get("error", "Deliverable not found")}

    data = result.get("deliverable") or {}
    payload = _compact_row(data)
    if include_content:
        payload.update(text_to_show(data, shown_chars(), deliverable_link))  # F413, F420: shown_reads
    return {"success": True, "deliverable": payload}
