"""PRD-299 wave 4: Mission reads as actions, each calling what its REST route calls.

- ``platform_list_archived_missions``: ``GET /api/missions/archive`` (``services.mission_archive_reads``);
- ``platform_get_archived_mission``: ``GET /api/missions/archive/{archive_id}`` (the same);
- ``platform_get_mission_stats``: ``GET /api/missions/stats`` (``services.mission_stats``);
- ``platform_list_mission_events``: ``GET /api/missions/{mission_id}/events`` (``services.mission_events``).

Each reads one workspace and writes nothing. A public widget's turn reads none of them. A server key holding
missions:read reads them less what a person keeps (``mission_reads_key_view``). Off a key's turn an archived
Mission is its whole snapshot, as REST gives it, with each step's output and description cut to
``AGENT_TEXT_CHARS`` so a model's context is not flooded (the full text stays on REST).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.mission_reads_key_view import (
    archive_listed_seen, archived_seen, events_seen, stats_seen,
)
from modules.tools.discovery.mission_refs import READS, is_uuid, takes_card_numbers

NOT_FOR_A_VISITOR = "Missions are not read from the public widget: the workspace owner reads them in the dashboard."
SEARCH_TOO_LONG = "search is at most {chars} characters. Nothing was read."
ARCHIVE_STATES = ("completed", "failed", "cancelled")
MISSION_NOT_FOUND = "Mission {mission_id} not found"
MISSION_REQUIRED = "mission_id is required"
# REST names every event type in its refusal; that list is longer than a refusal a session reads
# (session_tools_rpc.LONGEST_REFUSAL_CHARS), so the action says it in one short sentence.
TYPE_NOT_KNOWN = ("Invalid event_type: '{event_type}' is not a Mission event type. Leave event_type out to read "
                  "every type: each event read names its own. Nothing was read.")
EVENT_TYPE_SHOWN = 64
AGENT_TEXT_CHARS = 2_000
CUT_STEP_FIELDS = ("output", "description")


def _a_visitors_turn() -> bool:
    from modules.tools.discovery.handlers_missions import _seen_as_a_visitor

    return _seen_as_a_visitor()


def _a_keys_read() -> bool:
    from modules.tools.discovery.handlers_missions import _a_keys_read as keys_read

    return keys_read()


def _refused() -> Dict[str, Any]:
    return {"success": False, "error": NOT_FOR_A_VISITOR}


def bounded(value: Any, default: int, low: int, high: int) -> int:
    """``value`` as a whole number from ``low`` to ``high``; ``default`` for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return default
    try:
        number = int(value)
    except ValueError:
        return default
    return number if low <= number <= high else default


def _no_success(found: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in found.items() if key != "success"}


async def list_archived_missions(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's archived Missions, newest first: a search over the goal and a final-state filter."""
    from services.mission_archive_reads import (
        DEFAULT_LIMIT, INVALID_STATE, MAX_LIMIT, MAX_OFFSET, MAX_SEARCH_CHARS, list_archived,
    )

    if _a_visitors_turn():
        return _refused()
    search, state = params.get("search"), params.get("state")
    if isinstance(search, str) and len(search) > MAX_SEARCH_CHARS:
        return {"success": False, "error": SEARCH_TOO_LONG.format(chars=MAX_SEARCH_CHARS)}
    if state and state not in ARCHIVE_STATES:
        return {"success": False, "error": INVALID_STATE.format(state=state)}
    found = list_archived(db, workspace_id, search if isinstance(search, str) else None, state or None,
                          bounded(params.get("limit"), DEFAULT_LIMIT, 1, MAX_LIMIT),
                          bounded(params.get("offset"), 0, 0, MAX_OFFSET))
    if not found["success"]:
        return {"success": False, "error": found["error"]}
    if _a_keys_read():
        found = {**found, "archives": [archive_listed_seen(row) for row in found["archives"]]}
    return found


def _cut_for_an_agent(found: Mapping[str, Any]) -> Dict[str, Any]:
    """The whole snapshot with each step's output and description cut to ``AGENT_TEXT_CHARS`` (a new dict)."""
    data = dict(found.get("archive_data") or {})

    def cut(step: Any) -> Any:
        if not isinstance(step, Mapping):
            return step
        return {**step, **{field: str(step[field])[:AGENT_TEXT_CHARS] for field in CUT_STEP_FIELDS
                           if step.get(field) is not None}}

    if isinstance(data.get("tasks"), list):
        data["tasks"] = [cut(step) for step in data["tasks"]]
    return {**_no_success(found), "archive_data": data}


async def get_archived_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One archived Mission by its ``archive_id``: its goal, final state, plan, steps, events and dates."""
    from services.mission_archive_reads import get_archived

    if _a_visitors_turn():
        return _refused()
    found = get_archived(db, workspace_id, params.get("archive_id"))
    if not found["success"]:
        return {"success": False, "error": found["error"]}
    return {"success": True, "archive": archived_seen(found) if _a_keys_read() else _cut_for_an_agent(found)}


async def get_mission_stats(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's Mission numbers for a period (7d, 30d, 90d or all; anything else reads as 30d)."""
    from services.mission_stats import mission_stats

    if _a_visitors_turn():
        return _refused()
    stats = mission_stats(db, workspace_id, params.get("period"))
    return {"success": True, **(stats_seen(stats) if _a_keys_read() else stats)}


def _when(value: Any) -> Optional[str]:
    return value.isoformat() if hasattr(value, "isoformat") else value


@takes_card_numbers(READS)  # F241: a mission's card number is its mission
async def list_mission_events(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One Mission's events, newest first, one type or every type, a page at a time."""
    from services.mission_events import DEFAULT_LIMIT, MAX_LIMIT, MAX_OFFSET, invalid_type, mission_events

    if _a_visitors_turn():
        return _refused()
    said = params.get("mission_id")
    if said in (None, ""):
        return {"success": False, "error": MISSION_REQUIRED}
    if not is_uuid(said):
        return {"success": False, "error": MISSION_NOT_FOUND.format(mission_id=said)}
    event_type = params.get("event_type") or None
    if invalid_type(event_type):
        return {"success": False, "error": TYPE_NOT_KNOWN.format(event_type=str(event_type)[:EVENT_TYPE_SHOWN])}
    found = mission_events(db, workspace_id, said if isinstance(said, UUID) else UUID(str(said)), event_type,
                           bounded(params.get("limit"), DEFAULT_LIMIT, 1, MAX_LIMIT),
                           bounded(params.get("offset"), 0, 0, MAX_OFFSET))
    if not found["success"]:
        return {"success": False, "error": MISSION_NOT_FOUND.format(mission_id=said)}
    events = [{**event, "created_at": _when(event.get("created_at"))} for event in found["events"]]
    return {**found, "events": events_seen(events) if _a_keys_read() else events}


__all__ = ["bounded", "get_archived_mission", "get_mission_stats", "list_archived_missions", "list_mission_events"]
