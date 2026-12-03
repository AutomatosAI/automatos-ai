"""PRD-289 §5.3, §5.11: a report-only Watch on a board ticket, set or cancelled from a room's live turn.

``platform_create_watch`` and ``platform_cancel_watch`` are allowed in a room's live turn and refused in its
later run (``room_reads.STARTED_FROM_A_LIVE_TURN``). In the live turn the server decides, from the room's mark and
never from a model parameter, what such a call may set:

* **Setting** (``watched_from_its_room`` on ``handlers_watches.create_watch``): its target a board ticket of this
  workspace (a Mission, a Playbook run or a scheduled Playbook is refused with a sentence); a policy that only
  reports (``services.rooms.watches.REPORT_ONLY``), stored with no allowed actions and no action budget; its
  agent the calling agent, an active member of the room able to answer; its origin this room (the server's
  ``_origin_chat_id``, which must name the mark's room); the person it is for the mark's asker, written by the
  server into ``created_by`` (``services.rooms.watches.recorded_person``), whatever the call carries; one live
  Watch per ticket, a ticket another chat watches refused without naming that Watch; at most
  ``config.ROOM_MAX_WATCHES`` live in the room, counted and added while the room's row is locked
  (``room_schedules.room_held``); one audit row (``room:watch_set``), never its title or criteria.
* **Cancelling** (``cancelled_from_its_room``): only a Watch set in this room. Any other id answers as one that
  does not exist, before any gate or card (``room_schedules.kept_to_this_rooms_work``). One audit row
  (``room:watch_cancelled``).

When an audit row cannot be written, the change is rolled back and the call says it was not saved. Outside a
room's live turn every call runs as before, except that a room's Watch is never shown or cancelled there
(PRD-289 §5.11: ``services.rooms.later_work``).
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from starlette.concurrency import run_in_threadpool

from core.security.room_turn import RoomTurn
from modules.tools.discovery.room_schedules import let_go, live_room, room_held

logger = logging.getLogger(__name__)

CANCEL_WATCH = "platform_cancel_watch"
WATCH_NOT_FOUND = "Watch {watch_id} not found"
NOT_IN_THE_WORKSPACE = "Watch {watch_id} not found in workspace {workspace_id}"  # WatchService.cancel_watch's
NO_ASKER_HERE = "No one in this room asked for that, so no Watch was set."
ONLY_A_TICKET = ("In a room a Watch follows a board ticket of this workspace. A Mission or a Playbook is not "
                 "watched from a room. Nothing was set.")
REPORTS_ONLY = ("In a room a Watch only reports: its policy is run_and_report, watch_change or persistent. "
                "Nothing was set.")
NOT_THIS_ROOM = "That Watch would not report in this room, so it was not set."
AGENT_NOT_HERE = ("A room's Watch is kept by an agent in the room that can answer here. I cannot. Nothing was "
                  "set.")
NO_TICKET = "No board_task '{target_id}' found in this workspace"
ALREADY_WATCHED = "That ticket is already watched, so a second Watch was not set. Nothing was set."
ROOM_FULL = "This room already has {cap} live Watches. Cancel one first. Nothing was set."
# Outside a room, a room's Watch already on the target is answered with this title and nothing of its row.
NEUTRAL_TITLE = "A Watch on this target"
# What a model may pass that the room sets for itself.
SET_BY_THE_ROOM = ("_created_by", "created_by", "allowed_actions", "action_budget")

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]


def watch_not_found(watch_id: Any) -> Dict[str, Any]:
    """A Watch that is not this room's, answered as one that does not exist."""
    return {"success": False, "error": WATCH_NOT_FOUND.format(watch_id=watch_id)}


def _the_policy(params: Dict[str, Any]) -> str:
    from core.models.watch_enums import WatchPolicy

    return params.get("policy") or WatchPolicy.RUN_AND_REPORT.value


def _why_not_its_shape(params: Dict[str, Any]) -> Optional[str]:
    """Why the Watch asked for is not one a room sets (its target, its policy); None when it is."""
    from services.rooms.watches import BOARD_TASK, REPORT_ONLY

    if params.get("target_type") != BOARD_TASK:
        return ONLY_A_TICKET
    if _the_policy(params) not in REPORT_ONLY:
        return REPORTS_ONLY
    return None


def _why_not_on_this_ticket(db: Any, workspace_id: Any, room: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why the ticket is not watched from this room (gone, watched already, the room full); None when it is."""
    from config import config
    from services.rooms.ids import task_number
    from services.rooms.watches import BOARD_TASK, room_is_watched_full, the_ticket
    from services.watch_service import WatchService

    number = task_number(params.get("target_id"))
    if number is None or the_ticket(db, workspace_id, number) is None:
        return NO_TICKET.format(target_id=str(params.get("target_id") or "").strip())
    if WatchService.find_live_watch(db, workspace_id=workspace_id, target_type=BOARD_TASK,
                                    target_id=str(number)) is not None:
        return ALREADY_WATCHED
    if room_is_watched_full(db, workspace_id, room.id):
        return ROOM_FULL.format(cap=config.ROOM_MAX_WATCHES)
    return None


def why_not_watched(db: Any, workspace_id: Any, turn: RoomTurn, params: Dict[str, Any]) -> Optional[str]:
    """Why a Watch asked for in room ``turn`` is not set, in words the agent can pass on; None when it is."""
    from services.rooms.later_runs import agent_answers_here, the_room

    if not turn.asker_id:
        return NO_ASKER_HERE
    shape = _why_not_its_shape(params)
    if shape is not None:
        return shape
    room = the_room(db, workspace_id, turn.room_id)
    if room is None or str(params.get("_origin_chat_id") or "") != str(room.id):
        return NOT_THIS_ROOM
    if not agent_answers_here(db, room, params.get("_agent_id")):
        return AGENT_NOT_HERE
    return _why_not_on_this_ticket(db, workspace_id, room, params)


def the_rooms_params(params: Dict[str, Any], person: str) -> Dict[str, Any]:
    """``params`` as the room sets them: the person from the mark, the policy, no action budget, and the ticket
    by its number as the room checked it (``ids.task_number``; ``why_not_watched`` refused any other)."""
    from services.rooms.ids import task_number
    from services.rooms.watches import NO_ACTION_BUDGET

    kept = {key: value for key, value in params.items() if key not in SET_BY_THE_ROOM}
    return {**kept, "_created_by": person, "policy": _the_policy(params), "action_budget": NO_ACTION_BUDGET,
            "target_id": str(task_number(params.get("target_id")))}


def _audited(db: Any, workspace_id: Any, turn: RoomTurn, action: str, details: Dict[str, Any]) -> bool:
    """The room's audit row, committed with the change; False (the change rolled back, logged) when it could not
    be written."""
    from services.rooms.audit import RoomNotSaved
    from services.rooms.schedules import audited

    try:
        audited(db, workspace_id, turn.room_id, turn.asker_id, action, details)
    except RoomNotSaved:
        db.rollback()
        logger.exception("[rooms] the audit row for %s in room %s could not be written", action, turn.room_id)
        return False
    return True


def _set_and_audited(db: Any, workspace_id: Any, turn: RoomTurn, result: Any) -> Any:
    """``result`` of a Watch set in the room: kept as the room's (no allowed actions, the room's mark) and
    audited; a ticket another chat watches is refused without naming that Watch."""
    from services.rooms.audit import NOT_SAVED, ROOM_WATCH_SET
    from services.rooms.watches import kept_as_the_rooms

    if not (isinstance(result, dict) and result.get("success")):
        return result
    if result.get("existing"):
        return {"success": False, "error": ALREADY_WATCHED}
    shown = result.get("watch") or {}
    kept_as_the_rooms(db, shown.get("id"))
    details = {"watchId": shown.get("id"), "targetType": shown.get("target_type"),
               "targetId": shown.get("target_id"), "policy": shown.get("policy")}
    if _audited(db, workspace_id, turn, ROOM_WATCH_SET, details):
        return result
    return {"success": False, "error": NOT_SAVED}


class _NoWatch:
    """A Watch with nothing in it: every field it is asked for is None (``neutral_watch``)."""

    def __getattr__(self, name: str) -> Any:
        return None


def neutral_watch(params: Dict[str, Any]) -> Dict[str, Any]:
    """The answer's Watch when a room's Watch is already on the target: the keys of a Watch's view, read from the
    view itself (``handlers_watches.watch_to_dict``) so the two cannot drift, every value None but a fixed
    neutral title and the target the caller named. Nothing of the room's row."""
    from modules.tools.discovery.handlers_watches import watch_to_dict

    keys = watch_to_dict(_NoWatch())
    return {**{key: None for key in keys}, "title": NEUTRAL_TITLE, "target_type": params.get("target_type"),
            "target_id": params.get("target_id")}


async def _set_elsewhere(create: Handler, db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Outside a room's live turn a Watch is set as before, except that a room's Watch already on the target is
    answered with the keys of a Watch and nothing of the room's row (PRD-289 §5.11: ``neutral_watch``)."""
    from services.rooms.later_work_changes import a_rooms_watch_id

    result = await create(db, workspace_id, params)
    shown = result.get("watch") if isinstance(result, dict) and result.get("existing") else None
    if isinstance(shown, dict) and await run_in_threadpool(a_rooms_watch_id, db, workspace_id, shown.get("id")):
        return {**result, "watch": neutral_watch(params)}
    return result


def watched_from_its_room(create: Handler) -> Handler:
    """Wrap ``handlers_watches.create_watch``: in a room's live turn the Watch is set only as the room allows
    (``why_not_watched``), for the mark's asker, and audited; elsewhere it runs as before."""
    @functools.wraps(create)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        turn = live_room()
        if turn is None:
            return await _set_elsewhere(create, db, workspace_id, params)
        from services.rooms.watches import recorded_person

        held = await run_in_threadpool(room_held, db, workspace_id, turn.room_id)
        try:
            refusal = await run_in_threadpool(why_not_watched, db, workspace_id, turn, params)
            person = None if refusal else await run_in_threadpool(recorded_person, db, turn.asker_id)
            if refusal or not person:
                return {"success": False, "error": refusal or NO_ASKER_HERE}
            result = await create(db, workspace_id, the_rooms_params(params, person))
            return await run_in_threadpool(_set_and_audited, db, workspace_id, turn, result)
        finally:
            await run_in_threadpool(let_go, held)
    return wrapped


def _cancel_audited(db: Any, workspace_id: Any, turn: RoomTurn, result: Any) -> Any:
    from services.rooms.audit import NOT_SAVED, ROOM_WATCH_CANCELLED

    if not (isinstance(result, dict) and result.get("success")):
        return result
    shown = result.get("watch") or {}
    if _audited(db, workspace_id, turn, ROOM_WATCH_CANCELLED, {"watchId": shown.get("id")}):
        return result
    return {"success": False, "error": NOT_SAVED}


def not_found_elsewhere(workspace_id: Any, watch_id: Any) -> Dict[str, Any]:
    """Outside a room's turn, a room's Watch answered as one that does not exist, in the service's own words."""
    return {"success": False, "error": NOT_IN_THE_WORKSPACE.format(watch_id=watch_id, workspace_id=workspace_id)}


async def _cancelled_elsewhere(cancel: Handler, db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Outside a room's live turn a Watch is cancelled as before, except that a room's is not found, and so is an
    id that names no Watch (``ids.watch_id``): the parsed id is the one checked and the one cancelled."""
    from services.rooms.ids import watch_id as parsed_watch_id
    from services.rooms.later_work_changes import a_rooms_watch_id

    raw = params.get("watch_id")
    watch_id = parsed_watch_id(raw)
    if not raw:
        return await cancel(db, workspace_id, params)
    if watch_id is None or await run_in_threadpool(a_rooms_watch_id, db, workspace_id, watch_id):
        return not_found_elsewhere(workspace_id, raw)
    return await cancel(db, workspace_id, {**params, "watch_id": watch_id})


def cancelled_from_its_room(cancel: Handler) -> Handler:
    """Wrap ``handlers_watches.cancel_watch``: in a room's live turn only a Watch set in this room is cancelled
    (any other is not found), and the cancel is audited; elsewhere it runs as before."""
    @functools.wraps(cancel)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        turn = live_room()
        if turn is None:
            return await _cancelled_elsewhere(cancel, db, workspace_id, params)
        from services.rooms.ids import watch_id as parsed_watch_id
        from services.rooms.watches import this_rooms_watch

        watch_id = parsed_watch_id(params.get("watch_id"))
        if watch_id is None or await run_in_threadpool(this_rooms_watch, db, workspace_id, turn.room_id,
                                                       watch_id) is None:
            return watch_not_found(params.get("watch_id"))
        result = await cancel(db, workspace_id, {**params, "watch_id": watch_id})
        return await run_in_threadpool(_cancel_audited, db, workspace_id, turn, result)
    return wrapped


__all__ = [
    "AGENT_NOT_HERE",
    "ALREADY_WATCHED",
    "CANCEL_WATCH",
    "NOT_IN_THE_WORKSPACE",
    "NEUTRAL_TITLE",
    "NOT_THIS_ROOM",
    "NO_ASKER_HERE",
    "NO_TICKET",
    "ONLY_A_TICKET",
    "REPORTS_ONLY",
    "ROOM_FULL",
    "WATCH_NOT_FOUND",
    "cancelled_from_its_room",
    "neutral_watch",
    "not_found_elsewhere",
    "the_rooms_params",
    "watch_not_found",
    "watched_from_its_room",
    "why_not_watched",
]
