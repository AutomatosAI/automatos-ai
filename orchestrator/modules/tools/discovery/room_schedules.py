"""PRD-289 §5.3, §5.11: a schedule set, or cancelled, from a room's live turn.

``platform_schedule_task`` and ``platform_cancel_scheduled_task`` are allowed in a room's live turn and refused in
its later run (``room_reads.STARTED_FROM_A_LIVE_TURN``). In the live turn the server decides, from the room's
mark and never from a model parameter, what such a call may set:

* **Setting** (``scheduled_in_its_room`` on ``handlers_scheduling.schedule_task``): chat delivery only (a ticket
  filed later would run outside the room's rule); its agent, the calling agent unless one is named, an active
  member of this room able to answer; its origin chat this room (the server's ``_origin_chat_id``, which must
  name the mark's room); the person it is for, the mark's asker, written by the server into its payload
  (``room_schedule_payload``, ``services.rooms.schedules.room_payload``); at most
  ``config.ROOM_MAX_SCHEDULED_TASKS`` in the room, active or paused, counted and added while the room's row is
  locked (``room_held``); a recurring one never twice within ``config.ROOM_SCHEDULE_MIN_INTERVAL_MINUTES``; one
  audit row (``room:schedule_set``), never its words.
* **Cancelling** (``cancelled_in_its_room``): only a task set in this room. Any other id answers as one that does
  not exist, and is answered so before any gate or card (``kept_to_this_rooms_work``, from
  ``room_reads.kept_to_the_room``, which keeps a Watch's cancel to the room's own the same way:
  ``room_watches``), so no card names another chat's task. One audit row (``room:schedule_cancelled``).

When an audit row cannot be written, the change is undone and the call says it was not saved. Outside a room's
live turn every call runs exactly as before, except that a cancel of a room's task or Watch answers as one
that does not exist (PRD-289 §5.11: ``services.rooms.later_work``).
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from core.security.room_turn import RoomTurn, current_room_turn

logger = logging.getLogger(__name__)

SCHEDULE = "platform_schedule_task"
CANCEL = "platform_cancel_scheduled_task"
CANCEL_WATCH = "platform_cancel_watch"
CHAT = "chat"
CANCELLED = "cancelled"
NOT_FOUND = "Task {task_id} not found"
NO_ASKER_HERE = "No one in this room asked for that, so no schedule was set."
ONLY_CHAT = ("In a room a schedule answers in the room, so it cannot file a ticket later. Nothing was scheduled. "
             "Ask me in your own chat for a ticket on a date.")
NOT_THIS_ROOM = "That schedule would not answer in this room, so it was not set. Nothing was scheduled."
AGENT_NOT_HERE = ("A room's schedule is run by an agent in the room that can answer here. That one cannot. Nothing "
                  "was scheduled.")
ROOM_FULL = ("This room already has {cap} schedules, active or paused. Cancel one first. Nothing was "
             "scheduled.")
TOO_OFTEN = ("In a room a schedule runs at most once every {minutes} minutes. Nothing was scheduled. Ask for a "
             "schedule that runs less often.")

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]


def live_room() -> Optional[RoomTurn]:
    """The room's mark when this is a room's live turn (or a card's resume); None in a later run or outside a
    room."""
    turn = current_room_turn()
    return turn if turn is not None and not turn.later else None


def room_schedule_payload() -> Optional[Dict[str, Any]]:
    """The payload of a chat-delivery schedule: in a room's live turn, the person it is for (the mark's asker);
    None anywhere else, as before."""
    turn = live_room()
    if turn is None or not turn.asker_id:
        return None
    from services.rooms.schedules import room_payload

    return room_payload(turn.asker_id)


def not_found(task_id: Any) -> Dict[str, Any]:
    """A task that is not this room's, answered as one that does not exist (the service's own words)."""
    return {"success": False, "error": NOT_FOUND.format(task_id=task_id)}


def _this_rooms(action_name: str) -> Optional[Tuple[Callable[..., Any], str, Callable[[Any], Dict[str, Any]]]]:
    """For a cancel of work set from a room: how this room's own is read, the id it names, the answer for any
    other; None for every other call."""
    if action_name == CANCEL:
        from services.rooms.schedules import this_rooms_task

        return this_rooms_task, "task_id", not_found
    if action_name == CANCEL_WATCH:
        from modules.tools.discovery.room_watches import watch_not_found
        from services.rooms.watches import this_rooms_watch

        return this_rooms_watch, "watch_id", watch_not_found
    return None


async def kept_to_this_rooms_work(executor: Any, action_name: str, params: Any) -> Optional[Dict[str, Any]]:
    """In a room's live turn, a cancel of a scheduled task or a Watch not set in this room is answered as not
    found, before any gate or card; None for every other call, and outside a room's live turn (where a room's
    task is no card's subject: ``subject_targets``)."""
    turn, reads = live_room(), _this_rooms(action_name)
    if reads is None or turn is None or not isinstance(params, dict):
        return None
    this_rooms, key, not_this_rooms = reads
    found = await run_in_threadpool(this_rooms, executor.db, executor.workspace_id, turn.room_id, params.get(key))
    return None if found is not None else not_this_rooms(params.get(key))


def why_not_here(db: Any, workspace_id: Any, turn: RoomTurn, params: Dict[str, Any]) -> Optional[str]:
    """Why a schedule asked for in room ``turn`` is not set, in words the agent can pass on; None when it is."""
    from config import config
    from modules.tools.discovery.handlers_scheduling import _target_agent
    from services.rooms.later_runs import agent_answers_here, the_room
    from services.rooms.schedules import fires_too_often, room_is_full

    if not turn.asker_id:
        return NO_ASKER_HERE
    if (params.get("deliver_as") or CHAT) != CHAT:
        return ONLY_CHAT
    if fires_too_often(params.get("task_type"), params.get("schedule")):
        return TOO_OFTEN.format(minutes=config.ROOM_SCHEDULE_MIN_INTERVAL_MINUTES)
    room = the_room(db, workspace_id, turn.room_id)
    if room is None or str(params.get("_origin_chat_id") or "") != str(room.id):
        return NOT_THIS_ROOM
    target, refused = _target_agent(db, workspace_id, params, params.get("_agent_id"))
    if refused:
        return str(refused)
    if not agent_answers_here(db, room, target):
        return AGENT_NOT_HERE
    if room_is_full(db, workspace_id, room.id):
        return ROOM_FULL.format(cap=config.ROOM_MAX_SCHEDULED_TASKS)
    return None


def _audit(db: Any, workspace_id: Any, turn: RoomTurn, action: str, details: Dict[str, Any]) -> bool:
    """The room's audit row, committed; False (logged) when it could not be written."""
    from services.rooms.audit import RoomNotSaved
    from services.rooms.schedules import audited

    try:
        audited(db, workspace_id, turn.room_id, turn.asker_id, action, details)
    except RoomNotSaved:
        logger.exception("[rooms] the audit row for %s in room %s could not be written", action, turn.room_id)
        return False
    return True


async def _set_and_audited(db: Any, workspace_id: Any, turn: RoomTurn, result: Any) -> Any:
    """``result`` of a schedule set in the room, once its audit row is written; when it cannot be, the task is
    cancelled again and the call says it was not saved."""
    from services.rooms.audit import NOT_SAVED, ROOM_SCHEDULE_SET
    from services.scheduled_task_service import ScheduledTaskService

    if not (isinstance(result, dict) and result.get("success")):
        return result
    details = {"taskId": result.get("task_id"), "taskType": result.get("task_type"),
               "schedule": result.get("schedule")}
    if await run_in_threadpool(_audit, db, workspace_id, turn, ROOM_SCHEDULE_SET, details):
        return result
    await ScheduledTaskService(db, workspace_id).update_task_status(result.get("task_id"), CANCELLED)
    return {"success": False, "error": NOT_SAVED}


def scheduled_in_its_room(schedule: Handler) -> Handler:
    """Wrap ``handlers_scheduling.schedule_task`` (inside ``takes_the_agent_id``): in a room's live turn the
    schedule is set only as the room allows (``why_not_here``) and is audited; elsewhere it runs as before."""
    @functools.wraps(schedule)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        turn = live_room()
        if turn is None:
            return await schedule(db, workspace_id, params)
        held = await run_in_threadpool(room_held, db, workspace_id, turn.room_id)
        try:
            refusal = await run_in_threadpool(why_not_here, db, workspace_id, turn, params)
            result = {"success": False, "error": refusal} if refusal else await schedule(db, workspace_id, params)
        finally:
            await run_in_threadpool(let_go, held)
        return result if refusal else await _set_and_audited(db, workspace_id, turn, result)
    return wrapped


def room_held(db: Any, workspace_id: Any, room_id: Any) -> Any:
    """A savepoint in which the room's row is locked (``schedules.lock_the_room``), so the count of its live
    work and the insert that adds to it are one step; the insert's commit ends it, ``let_go`` otherwise."""
    from services.rooms.schedules import lock_the_room

    held = db.begin_nested()
    lock_the_room(db, workspace_id, room_id)
    return held


def let_go(held: Any) -> None:
    """The room's lock let go when nothing committed it (a refusal, a failed insert): its savepoint rolled back,
    which releases the row lock taken in it."""
    if held.is_active:
        held.rollback()


async def _cancel_audited(db: Any, workspace_id: Any, turn: RoomTurn, task_id: Any, before: str,
                          result: Any) -> Any:
    """``result`` of a cancel in the room, once its audit row is written; when it cannot be, the task is given
    its status back (when it was live) and the call says it was not saved."""
    from services.rooms.audit import NOT_SAVED, ROOM_SCHEDULE_CANCELLED
    from services.rooms.schedules import LIVE
    from services.scheduled_task_service import ScheduledTaskService

    if not (isinstance(result, dict) and result.get("success")):
        return result
    if await run_in_threadpool(_audit, db, workspace_id, turn, ROOM_SCHEDULE_CANCELLED, {"taskId": result.get("task_id")}):
        return result
    if before in LIVE:
        await ScheduledTaskService(db, workspace_id).update_task_status(task_id, before)
    return {"success": False, "error": NOT_SAVED}


async def _cancelled_elsewhere(cancel: Handler, db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Outside a room's live turn a cancel runs as before, except that a room's task is not found, and so is an id
    that names no task (``ids.task_number``): the parsed id is the one checked and the one cancelled."""
    from services.rooms.ids import task_number
    from services.rooms.later_work_changes import a_rooms_task

    raw = params.get("task_id")
    task_id = task_number(raw)
    if not raw:
        return await cancel(db, workspace_id, params)
    if task_id is None or await run_in_threadpool(a_rooms_task, db, workspace_id, task_id):
        return not_found(raw)
    return await cancel(db, workspace_id, {**params, "task_id": task_id})


def cancelled_in_its_room(cancel: Handler) -> Handler:
    """Wrap ``handlers_scheduling.cancel_scheduled_task``: in a room's live turn only a task set in this room is
    cancelled (any other is not found), and the cancel is audited; elsewhere it runs as before."""
    @functools.wraps(cancel)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        turn = live_room()
        if turn is None:
            return await _cancelled_elsewhere(cancel, db, workspace_id, params)
        from services.rooms.ids import task_number
        from services.rooms.schedules import this_rooms_task

        task_id = task_number(params.get("task_id"))
        before = await run_in_threadpool(this_rooms_task, db, workspace_id, turn.room_id, task_id)
        if task_id is None or before is None:
            return not_found(params.get("task_id"))
        result = await cancel(db, workspace_id, {**params, "task_id": task_id})
        return await _cancel_audited(db, workspace_id, turn, task_id, before, result)
    return wrapped


__all__ = [
    "AGENT_NOT_HERE",
    "CANCEL",
    "NOT_FOUND",
    "NOT_THIS_ROOM",
    "NO_ASKER_HERE",
    "ONLY_CHAT",
    "ROOM_FULL",
    "SCHEDULE",
    "TOO_OFTEN",
    "cancelled_in_its_room",
    "kept_to_this_rooms_work",
    "let_go",
    "live_room",
    "not_found",
    "room_held",
    "room_schedule_payload",
    "scheduled_in_its_room",
    "why_not_here",
]
