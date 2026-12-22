"""PRD-312 US-312-02: the handler of ``platform_create_room``.

The room is made as ``POST /api/rooms`` makes one, by the same service, for the person the call is made for:
``_driving_user_id``, which the executor sets from the server's context and never from anything the model wrote. A
call made for nobody is refused, and so is a person whose workspace role lacks ``rooms:create``. With
``link_task_id`` the ticket is read in the call's workspace alone and the room is opened from it
(``ticket_rooms.open_room_from_ticket``): a ticket that has a room already is never linked to another.

A refusal carries the model's text and the owner's reason (``owner_reasons.refused``), never an exception. The answer
says ``linked_task`` only when the room has a ticket, and ``already_there`` when the ticket had the room before the
call: a reply's "I linked it" is backed by the first without the second (``call_effects``). The database work runs in one synchronous function off the event loop.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from config import config
from modules.tools.execution.owner_reasons import SENT_WRONG, refused

logger = logging.getLogger(__name__)

CREATE_ROOMS = "rooms:create"
ROOM_URL = "/rooms?room={room_id}"

ROOMS_OFF = "Rooms are not switched on for this install, so no room was made."
NO_ASKER = "A room is made for the person who asked, and no person asked for this call, so no room was made."
MAY_NOT = "The person who asked may not make rooms in this workspace (it needs rooms:create), so no room was made."
NEEDS_TITLE = "title is required: the room's name, text of 1 to {limit} characters. No room was made."
BAD_KIND = "room_kind must be the kind's name, as text. No room was made."
KINDS_HERE = "{why} No room was made. The kinds this workspace can make: {kinds}."
NO_SUCH_TICKET = "There is no ticket {ref} in this workspace, so no room was made."
TICKET_HAS_A_ROOM = ("That ticket already has a room, and the person who asked is not in it, so no room was made. "
                     "Someone in that room can add them.")
NOT_SAVED = "The room could not be saved just now, so none was made. Try again in a moment."

MADE = "The room is made. Give the person its url as a link."
ALREADY = ("That ticket already had this room and the person is in it, so no new room was made. Give them its url as "
           "a link.")

# Why no room was made, as the person reads it on the receipt.
OFF_REASON = "rooms are not switched on here, so no room was made"
NO_ASKER_REASON = "no person asked for it, so no room was made"
MAY_NOT_REASON = "your role here can't make rooms, so no room was made"
KIND_REASON = "that kind of room can't be made in this workspace now, so no room was made"
TICKET_REASON = "that ticket isn't on this workspace's board, so no room was made"
TAKEN_REASON = "that ticket already has a room you're not in, so no room was made"
MEMBERS_REASON = "someone who would be in it can't join, so no room was made"
SAVE_REASON = "the room could not be saved, so none was made"


@dataclass(frozen=True)
class _Asked:
    """What a call asks for, checked: its title ("" when left out), its kind and the ticket it names, if any."""

    title: str
    room_kind: str
    ticket: Any


class _Refused(Exception):
    """A call that makes no room: its answer."""

    def __init__(self, said: str, reason: str) -> None:
        super().__init__(said)
        self.answer = refused(said, reason)


def _asked(params: Mapping[str, Any]) -> _Asked:
    from api.rooms_models import TITLE_MAX
    from core.models.rooms import ROOM_KIND_CHANNEL

    raw, ticket = params.get("title"), params.get("link_task_id")
    title = " ".join(raw.split()) if isinstance(raw, str) else ""
    unnamed = not title and ticket in (None, "")
    if unnamed or len(title) > TITLE_MAX or (raw is not None and not isinstance(raw, str)):
        raise _Refused(NEEDS_TITLE.format(limit=TITLE_MAX), SENT_WRONG)
    kind = params.get("room_kind") or ROOM_KIND_CHANNEL
    if not isinstance(kind, str):
        raise _Refused(BAD_KIND, SENT_WRONG)
    return _Asked(title=title, room_kind=kind.strip(), ticket=None if ticket == "" else ticket)


def _maker(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> int:
    """The person the room is made for, once they may make one."""
    from modules.policy.roles import workspace_has_permission
    from modules.tools.discovery.asker_role import asker_role

    if not config.ROOMS_ENABLED:
        raise _Refused(ROOMS_OFF, OFF_REASON)
    user_id = params.get("_driving_user_id")
    if user_id is None:
        raise _Refused(NO_ASKER, NO_ASKER_REASON)
    role = asker_role(db, workspace_id, int(user_id), params.get("_driving_super_admin") is True)
    if not workspace_has_permission(role, CREATE_ROOMS):
        raise _Refused(MAY_NOT, MAY_NOT_REASON)
    return int(user_id)


def _ticket_id(db: Any, workspace_id: Any, ref: Any) -> int:
    """The id of the ticket ``ref`` names, read as every ticket tool reads one."""
    from modules.tools.discovery.ask_ticket_numbers import ticket_asked_about

    found, problem = ticket_asked_about(db, workspace_id, ref)
    if problem:
        raise _Refused(NO_SUCH_TICKET.format(ref=str(ref)[:20]), TICKET_REASON)
    return int(found)


def _opened(db: Any, workspace_id: Any, user_id: int, asked: _Asked) -> Tuple[Any, List[Dict[str, str]], bool]:
    """``(room, who was left out, whether the ticket already had it)``."""
    from services.rooms.kind_rooms import make_room
    from services.rooms.ticket_rooms import open_room_from_ticket

    if asked.ticket is None:
        made = make_room(db, workspace_id=workspace_id, creator_id=user_id, title=asked.title,
                         room_kind=asked.room_kind, members=())
        return made.room, [item.view() for item in made.left_out], False
    task_id = _ticket_id(db, workspace_id, asked.ticket)
    opened = open_room_from_ticket(db, workspace_id=workspace_id, creator_id=user_id, task_id=task_id,
                                   room_kind=asked.room_kind, title=asked.title or None)
    return opened.room, [item.view() for item in opened.left_out], opened.already_linked


def _kinds_here(db: Any, workspace_id: Any) -> str:
    from core.models.rooms import CORE_ROOM_KINDS
    from services.rooms.kinds import kinds_on

    return ", ".join((*CORE_ROOM_KINDS, *(kind.kind for kind in kinds_on(db, workspace_id))))


def _answer(db: Any, room: Any, left_out: List[Dict[str, str]], already: bool) -> Dict[str, Any]:
    from core.models.rooms import MEMBER_ROLE_OWNER
    from services.rooms.reads import room_detail

    detail = room_detail(db, room, MEMBER_ROLE_OWNER)
    linked = detail.get("linked_task")
    return {
        "success": True, "message": ALREADY if already else MADE, "room_id": detail["id"], "title": detail["title"],
        "room_kind": detail["roomKind"], "url": ROOM_URL.format(room_id=detail["id"]),
        "members": [{"type": member["type"], "name": member["name"]} for member in detail["members"]],
        "left_out": left_out, **({"linked_task": linked} if linked else {}),
        **({"already_there": True} if already else {}),
    }


def _refusal_of(db: Any, workspace_id: Any, problem: Exception, ticket: Any) -> Dict[str, Any]:
    """A room service's refusal, as the call answers it."""
    from services.rooms.audit import RoomNotSaved
    from services.rooms.kinds import KindRefused
    from services.rooms.ticket_rooms import TicketAlreadyHasRoom, TicketNotFound

    if isinstance(problem, KindRefused):
        return refused(KINDS_HERE.format(why=problem, kinds=_kinds_here(db, workspace_id)), KIND_REASON)
    if isinstance(problem, TicketNotFound):
        return refused(NO_SUCH_TICKET.format(ref=str(ticket)[:20]), TICKET_REASON)
    if isinstance(problem, TicketAlreadyHasRoom):
        return refused(TICKET_HAS_A_ROOM, TAKEN_REASON)
    if isinstance(problem, RoomNotSaved):
        logger.error("[rooms] a room asked for in chat could not be saved in %s", workspace_id, exc_info=problem)
        return refused(NOT_SAVED, SAVE_REASON)
    return refused(str(problem), MEMBERS_REASON)


def _create(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Dict[str, Any]:
    from services.rooms.audit import RoomNotSaved
    from services.rooms.eligibility import JoinRefused
    from services.rooms.kinds import KindRefused
    from services.rooms.members import MemberRefused
    from services.rooms.ticket_rooms import TicketAlreadyHasRoom, TicketNotFound

    asked: Optional[_Asked] = None
    try:
        asked = _asked(params)
        user_id = _maker(db, workspace_id, params)
        room, left_out, already = _opened(db, workspace_id, user_id, asked)
    except _Refused as said:
        return said.answer
    except (JoinRefused, KindRefused, MemberRefused, RoomNotSaved, TicketAlreadyHasRoom, TicketNotFound) as problem:
        db.rollback()  # a ticket read for its room is held by a row lock until the transaction ends
        return _refusal_of(db, workspace_id, problem, asked.ticket if asked else None)
    answer = _answer(db, room, left_out, already)
    db.commit()  # nothing is left to write: this ends the row lock on a ticket that already had its room
    return answer


async def create_room(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Make a room for the person the call is made for (see the module docstring)."""
    return await run_in_threadpool(_create, db, workspace_id, params or {})


__all__ = ["CREATE_ROOMS", "create_room"]
