"""A Mission's event history (moved out of api/missions.py, PRD-82B US-004).

``GET /api/missions/{mission_id}/events`` and ``platform_list_mission_events`` (PRD-299 wave 4) both call
``mission_events``: one Mission's events, newest first, one type or every type, a page at a time. The Mission
must be the workspace's. ``event_dict`` is an event as the Missions API serves it (the detail route's recent
events use it too).

``mission_events`` answers ``{"success": True, "events", "total", "limit", "offset"}`` or
``{"success": False, "error", "status"}``, where ``status`` is the HTTP status the route answers with.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from sqlalchemy import and_
from sqlalchemy.orm import Session

from core.models.orchestration import OrchestrationEvent, OrchestrationRun
from core.models.orchestration_enums import EventType

DEFAULT_LIMIT = 50
MAX_LIMIT = 200
MAX_OFFSET = 10_000
BAD_REQUEST, NOT_FOUND_STATUS = 400, 404
INVALID_TYPE = "Invalid event_type: '{event_type}'. Valid types: {valid}"
NOT_FOUND = "Mission not found"


def event_dict(event: OrchestrationEvent) -> Dict[str, Any]:
    """An event as ``EventResponse`` holds it, with the stop detail its payload carries."""
    return {
        "id": str(event.id),
        "event_type": event.event_type,
        "actor_type": event.actor_type,
        "actor_id": event.actor_id,
        "old_state": event.old_state,
        "new_state": event.new_state,
        "task_id": str(event.task_id) if event.task_id else None,
        "stop_detail": (event.payload or {}).get("stop_detail"),
        "created_at": event.created_at,
    }


def invalid_type(event_type: Optional[str]) -> Optional[str]:
    """The refusal of an ``event_type`` that is no Mission event type; None for one that is, or none."""
    if not event_type:
        return None
    valid = {member.value for member in EventType}
    return None if event_type in valid else INVALID_TYPE.format(event_type=event_type, valid=sorted(valid))


def mission_events(db: Session, workspace_id: Any, run_id: Any, event_type: Optional[str], limit: int,
                   offset: int) -> Dict[str, Any]:
    """The workspace's Mission ``run_id``'s events, newest first (see the module)."""
    run = (db.query(OrchestrationRun.id)
           .filter(and_(OrchestrationRun.id == run_id, OrchestrationRun.workspace_id == workspace_id)).first())
    if run is None:
        return {"success": False, "error": NOT_FOUND, "status": NOT_FOUND_STATUS}
    refused = invalid_type(event_type)
    if refused:
        return {"success": False, "error": refused, "status": BAD_REQUEST}
    query = db.query(OrchestrationEvent).filter(OrchestrationEvent.run_id == run_id)
    if event_type:
        query = query.filter(OrchestrationEvent.event_type == event_type)
    total = query.count()
    events = query.order_by(OrchestrationEvent.created_at.desc()).offset(offset).limit(limit).all()
    return {"success": True, "events": [event_dict(event) for event in events], "total": total, "limit": limit,
            "offset": offset}


__all__ = ["DEFAULT_LIMIT", "INVALID_TYPE", "MAX_LIMIT", "MAX_OFFSET", "NOT_FOUND", "event_dict", "invalid_type",
           "mission_events"]
