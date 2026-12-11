"""PRD-289 §5.3: the board tickets an agent files and changes in a room's turn.

In a room's turn an agent acts for the person whose message started it, in front of everyone in the room.
``platform_create_task`` and ``platform_update_task`` run there (``room_reads.ALLOWED_IN_A_ROOM``, judged on the
asker's workspace permissions) under these rules, each read from the turn's mark and the ticket's row, never
from a parameter the model can write:

* **A room files a plain ticket.** It is filed unassigned (``agent_id`` and ``assigned_agent_name`` are
  refused), in the Inbox (a ``status`` other than ``inbox`` is refused), with no approval to run and no
  planning data (``approval_action`` and ``planning_data`` are refused), and under no ticket but one this
  room filed (``parent_task_id``).
* **Nothing is assigned or moved.** An edit never gives a ticket to an agent or moves it (``agent_id``,
  ``agent_name``, ``status`` and ``send_back`` are refused).
* **A room changes the content of its own tickets, while they wait.** ``title``, ``description``, ``note``,
  ``review_mode`` and ``tags`` change only on a ticket of this workspace that this room filed, and that is in
  the Inbox with no agent assigned. Any other ticket is refused, and so is a ticket that is not found and one
  whose lookup fails (logged). The ticket is read again, and locked, before anything of the edit is written
  (``read_again_as_a_room_writes``). ``priority`` changes on any ticket.
* **A room's tags are plain words.** A tag that holds a colon, and a tag the platform gives its own meaning
  (an escalation's, the harness's, a module host's), are refused on a new ticket and on an edit.
* **A parameter is given** when its key is present and its value is not None: an empty text, spaces,
  ``False`` and ``0`` are given.
* **A ticket filed in a room says so:** its source is the room (``source_type`` 'room', ``source_id`` the
  room's id, from the mark).
* **A turn files a bounded number of tickets:** at most ``config.ROOM_TICKETS_PER_TURN``, counted the way the
  record tools count their writes (``module_record_turns.TurnWrites``): by the chat turn's id (``_turn_id``,
  which the executor sets, never the model), or, for a call that carries none, by the room and its asker over
  ``module_record_turns.RUN_WINDOW_SECONDS``. Past it the filing is refused, never queued.

``room_reads.room_task_work_refusal`` answers the room's refusal for a call ``ticket_call_refused`` refuses;
``handlers_board_tasks.create_board_task`` carries ``room_source`` and ``filed_within_the_turns_limit``, and
``update_board_task`` carries ``read_again_as_a_room_writes``, outside every wrapper of its that writes.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Iterable, Optional

from config import config
from core.security.room_turn import RoomTurn, current_room_turn
from modules.tools.discovery.module_record_turns import CountKey, TurnWrites

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Check = Callable[[Any, Any, Any, str], bool]

CREATE = "platform_create_task"
UPDATE = "platform_update_task"
# board_tasks.source_type of a ticket filed in a room (at most 30 characters); source_id is the room's id.
ROOM_TICKET_SOURCE = "room"
# The one state in which a room changes its ticket's content: in the Inbox, with no agent assigned.
OPEN_STATUS = "inbox"
TURN_PARAM = "_turn_id"
TASK_PARAM = "task_id"
STATUS_PARAM = "status"
PARENT_PARAM = "parent_task_id"
TAGS_PARAM = "tags"
CREATE_FORBIDDEN_PARAMS = ("approval_action", "planning_data")
CREATE_ASSIGN_PARAMS = ("agent_id", "assigned_agent_name")
CREATE_WORK_PARAMS = (*CREATE_ASSIGN_PARAMS, *CREATE_FORBIDDEN_PARAMS)
UPDATE_WORK_PARAMS = ("agent_id", "agent_name", "status", "send_back")
CONTENT_PARAMS = ("title", "description", "note", "review_mode", TAGS_PARAM)
# The tag of an escalation's card (services/escalation_service.py), which the platform reads as its own mark.
# The harness's is harness_metrics.HARNESS_TAG, and a module host's are module_keys.is_host_tag.
ESCALATION_TAG = "escalation"
TAG_MARK = ":"
ROOM_TICKET_LIMIT = ("A turn in a room files at most {limit} tickets, and this turn has filed them. Nothing was "
                     "filed. Ask again in the room for the rest.")
ROOM_TICKET_LIMIT_REASON = "one turn in a room files at most {limit} tickets, so nothing was filed"

_FILED = TurnWrites()


def is_given(params: Dict[str, Any], key: str) -> bool:
    """Whether the call gives ``key``: present, with a value that is not None."""
    return params.get(key) is not None


def any_given(params: Dict[str, Any], keys: Iterable[str]) -> bool:
    """Whether the call gives any of ``keys`` (``is_given``)."""
    return any(is_given(params, key) for key in keys)


def plain_tags(tags: Any) -> bool:
    """Whether a call's ``tags`` are all plain words: none holds a colon, and none is a mark the platform or a
    module host gives. No tags, and tags that are not a list (the handler says so itself), are plain."""
    if not isinstance(tags, list):
        return True
    from services.harness_metrics import HARNESS_TAG
    from services.module_host.module_keys import is_host_tag

    marks = (ESCALATION_TAG, HARNESS_TAG)
    words = [str(tag).strip().lower() for tag in tags]
    return not any(TAG_MARK in word or word in marks or is_host_tag(word) for word in words)


def _ticket_row(db: Any, workspace_id: Any, task_ref: Any) -> Any:
    """The state and source of the ticket ``task_ref`` names in ``workspace_id``, read as the ticket tools read
    it (``ticket_id_named``), or None when it names none there."""
    from core.models.core import BoardTask
    from services.ticket_refs import ticket_id_named

    task_id, _ = ticket_id_named(db, workspace_id, task_ref)
    if task_id is None:
        return None
    return (db.query(BoardTask.status, BoardTask.assigned_agent_id, BoardTask.source_type, BoardTask.source_id)
            .filter(BoardTask.id == int(task_id), BoardTask.workspace_id == workspace_id)
            .first())


def _read(db: Any, workspace_id: Any, task_ref: Any) -> Any:
    """``_ticket_row``, or None when nothing names a ticket and when the lookup fails (logged)."""
    if db is None or workspace_id is None or task_ref is None:
        return None
    try:
        with db.begin_nested():
            return _ticket_row(db, workspace_id, task_ref)
    except Exception:  # noqa: BLE001 -- fails closed: the room's call is refused
        logger.exception("[rooms] could not read ticket %r in %s; a room's call on it is refused",
                         task_ref, workspace_id)
        return None


def _filed_here(row: Any, room_id: str) -> bool:
    """Whether a ticket's row says it was filed in the room ``room_id``."""
    return row is not None and row.source_type == ROOM_TICKET_SOURCE and str(row.source_id) == room_id


def _is_open(row: Any, room_id: str) -> bool:
    """Whether a row is a ticket this room filed that waits in the Inbox with no agent assigned."""
    return _filed_here(row, room_id) and row.status == OPEN_STATUS and row.assigned_agent_id is None


def filed_in_the_room(db: Any, workspace_id: Any, task_ref: Any, room_id: str) -> bool:
    """Whether ``task_ref`` names a ticket of ``workspace_id`` that the room ``room_id`` filed."""
    return _filed_here(_read(db, workspace_id, task_ref), room_id)


def open_to_the_room(db: Any, workspace_id: Any, task_ref: Any, room_id: str) -> bool:
    """Whether ``task_ref`` names a ticket of ``workspace_id`` that the room ``room_id`` filed and that waits
    in the Inbox with no agent assigned. False when it names none there, and when the lookup fails."""
    return _is_open(_read(db, workspace_id, task_ref), room_id)


async def _asked(check: Check, executor: Any, task_ref: Any, turn: RoomTurn) -> bool:
    """``check`` on the executor's session, off the event loop."""
    from starlette.concurrency import run_in_threadpool

    return await run_in_threadpool(check, getattr(executor, "db", None), getattr(executor, "workspace_id", None),
                                   task_ref, str(turn.room_id))


async def _filing_refused(executor: Any, params: Dict[str, Any], turn: RoomTurn) -> bool:
    from services.rooms.ticket_handoff import has_assignee_param, valid_assignee_shape

    if any_given(params, CREATE_FORBIDDEN_PARAMS) or not plain_tags(params.get(TAGS_PARAM)):
        return True
    if has_assignee_param(params):
        if turn.later or not valid_assignee_shape(params):
            return True
        if is_given(params, STATUS_PARAM) and params[STATUS_PARAM] not in (OPEN_STATUS, "assigned"):
            return True
    elif is_given(params, STATUS_PARAM) and params[STATUS_PARAM] != OPEN_STATUS:
        return True
    if not is_given(params, PARENT_PARAM):
        return False
    return not await _asked(filed_in_the_room, executor, params[PARENT_PARAM], turn)


async def _edit_refused(executor: Any, params: Dict[str, Any], turn: RoomTurn) -> bool:
    if any_given(params, UPDATE_WORK_PARAMS) or not plain_tags(params.get(TAGS_PARAM)):
        return True
    if not any_given(params, CONTENT_PARAMS):
        return False
    return not await _asked(open_to_the_room, executor, params.get(TASK_PARAM), turn)


async def ticket_call_refused(executor: Any, action_name: str, params: Dict[str, Any]) -> bool:
    """Whether a task call in a room's turn is refused by the rules above. Outside a room's turn, never."""
    turn = current_room_turn()
    if turn is None:
        return False
    if action_name == CREATE:
        return await _filing_refused(executor, params, turn)
    if action_name == UPDATE:
        return await _edit_refused(executor, params, turn)
    return False


def _as_an_id(task_id: Any) -> Optional[int]:
    """``task_id`` as a ticket's platform id, read as the ticket tools read it (``ticket_numbers.card_id``:
    a whole number or the digits 0-9 as text), or None when it is not one ("+12", 12.0, True)."""
    from services.ticket_numbers import card_id

    return card_id(task_id)


def _open_and_locked(db: Any, workspace_id: Any, task_id: Any, room_id: str) -> bool:
    """Whether the ticket with the platform id ``task_id`` is, now, one this room filed that waits in the Inbox
    with no agent assigned. Its row stays locked until the caller's transaction ends. False when ``task_id`` is
    no id, when ``workspace_id`` holds no such ticket, and when the read fails (logged)."""
    from core.models.core import BoardTask

    ticket_id = _as_an_id(task_id)
    if ticket_id is None:
        return False
    try:
        with db.begin_nested():
            row = (db.query(BoardTask.status, BoardTask.assigned_agent_id, BoardTask.source_type,
                            BoardTask.source_id)
                   .filter(BoardTask.id == ticket_id, BoardTask.workspace_id == workspace_id)
                   .with_for_update()
                   .first())
    except Exception:  # noqa: BLE001 -- fails closed: the room's edit is refused
        logger.exception("[rooms] could not read ticket %r in %s again; a room's edit of it is refused",
                         task_id, workspace_id)
        return False
    return _is_open(row, room_id)


def read_again_as_a_room_writes(handler: Handler) -> Handler:
    """Wrap ``update_board_task`` inside ``by_ticket_number`` (so the ticket is named by its platform id) and
    outside every wrapper of its that writes: in a room's turn, an edit that changes content reads the ticket
    again, locked, before anything is written. A ticket that is no longer one this room filed, in the Inbox,
    with no agent assigned gets the room's refusal, and so does an edit that names no ticket. An edit with no
    content and an edit outside a room run as they are."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        turn = current_room_turn()
        given = params or {}
        if turn is None or not any_given(given, CONTENT_PARAMS):
            return await handler(db, workspace_id, params)
        if not _open_and_locked(db, workspace_id, given.get(TASK_PARAM), str(turn.room_id)):
            return the_rooms_refusal()
        return await handler(db, workspace_id, params)
    return wrapped


def the_rooms_refusal() -> Dict[str, Any]:
    """The answer a room gives for a ticket call it does not make (``room_reads.NOT_STARTED_HERE``)."""
    from modules.tools.discovery.room_reads import NOT_IN_A_ROOM_REASON, NOT_STARTED_HERE
    from modules.tools.execution.owner_reasons import refused

    return refused(NOT_STARTED_HERE, NOT_IN_A_ROOM_REASON)


def room_source() -> Dict[str, str]:
    """The source columns of a ticket filed now: in a room's turn, the room the mark names; else none (the
    columns' defaults stand)."""
    turn = current_room_turn()
    if turn is None:
        return {}
    return {"source_type": ROOM_TICKET_SOURCE, "source_id": str(turn.room_id)}


def _count_key(params: Any, turn: RoomTurn) -> CountKey:
    """What a filing is counted under: the chat turn's id, or, with none, the room and its asker (windowed)."""
    said: Optional[Any] = params.get(TURN_PARAM) if isinstance(params, dict) else None
    if said:
        return CountKey(name=f"turn:{said}", windowed=False)
    return CountKey(name=f"room:{turn.room_id}:asker:{turn.asker_id}", windowed=True)


def filed_within_the_turns_limit(handler: Handler) -> Handler:
    """Wrap ``create_board_task``: in a room's turn, a filing past ``config.ROOM_TICKETS_PER_TURN`` is refused
    and nothing is filed; on any other turn the handler runs as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        turn = current_room_turn()
        if turn is None:
            return await handler(db, workspace_id, params)
        limit = config.ROOM_TICKETS_PER_TURN
        if not _FILED.take_a_write(_count_key(params, turn), limit):
            from modules.tools.execution.owner_reasons import refused

            return refused(ROOM_TICKET_LIMIT.format(limit=limit), ROOM_TICKET_LIMIT_REASON.format(limit=limit))
        return await handler(db, workspace_id, params)
    return wrapped


__all__ = ["CONTENT_PARAMS", "CREATE_WORK_PARAMS", "ESCALATION_TAG", "OPEN_STATUS", "ROOM_TICKET_LIMIT",
           "ROOM_TICKET_LIMIT_REASON", "ROOM_TICKET_SOURCE", "UPDATE_WORK_PARAMS", "any_given",
           "filed_in_the_room", "filed_within_the_turns_limit", "is_given", "open_to_the_room", "plain_tags",
           "read_again_as_a_room_writes", "room_source", "the_rooms_refusal", "ticket_call_refused"]
