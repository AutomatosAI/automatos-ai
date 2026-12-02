"""A card raised by a mention is its asker's to answer (PRD-289 Wave 1, §5.6, US-106).

A tool call an agent makes in a room's turn may raise a card (an approval or a question,
``approval_grants``) before it runs. The card's call keeps the context it was made in
(``details.caller_context``: the chat it was made in, ``conversation_id``, and the person it was made
for, ``driving_user_id``, the asker). When that chat is a room, the card is the asker's alone:

* **Answering it** (grant, deny, answer: ``api/approval_grants.py``) is refused (403,
  ``answered_by_its_asker``) to everyone but the asker, while they are still an active member of the room:
  never another member, the room's creator, or a workspace admin who is not the asker. A room card that
  names no asker is answered by no one.
* **Listing it** (``GET /api/v1/approval-grants``) shows it in full to its asker alone; anyone else reads only
  that it exists (``as_the_caller_sees_them``). Revoking it (``/revoke``) is its asker's, as answering it is.
* **Telegram** cannot say which person replies, so a room's question is never answered there
  (``open_outside_rooms``, read by ``api/webhooks.py``).
* **Its resume** runs as the turn it was raised in did (``runs_in_its_room``): under the room's mark, for
  the asker, so its reads follow the room and it writes no memory.
"""
from __future__ import annotations

import functools
import uuid
from typing import Any, Awaitable, Callable, Iterable, List, Optional

from fastapi import Depends, HTTPException, status

from core.auth.workspace_admin import require_workspace_answerer
from core.database.database import get_db
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM
from core.security.room_turn import RoomTurn, room_turn
from services.rooms.access import caller_person_id
from services.rooms.members import person_membership

ONLY_THE_ASKER = "Only the person whose mention raised this card can answer it."


def _context(grant: Any) -> dict:
    details = grant.details if isinstance(getattr(grant, "details", None), dict) else {}
    context = details.get("caller_context")
    return context if isinstance(context, dict) else {}


def room_of(db: Any, grant: Any) -> Optional[Any]:
    """The room the card was raised in, or None when it was raised anywhere else."""
    raw = _context(grant).get("conversation_id")
    try:
        chat_id = uuid.UUID(str(raw)) if raw else None
    except ValueError:
        return None
    chat = db.get(Chat, chat_id) if chat_id is not None else None
    if chat is None or chat.kind != CHAT_KIND_ROOM or str(chat.workspace_id) != str(grant.workspace_id):
        return None
    return chat


def asker_of(grant: Any) -> Optional[int]:
    """The person the card's call was made for (the asker), or None."""
    value = str(_context(grant).get("driving_user_id") or "").strip()
    return int(value) if value.isdigit() else None


def may_answer(db: Any, grant: Any, person_id: Optional[int]) -> bool:
    """Whether ``person_id`` may answer ``grant``: anyone the route lets, for a card raised outside a room;
    for a room's card, its asker alone, while still an active member of the room."""
    room = room_of(db, grant)
    if room is None:
        return True
    asker = asker_of(grant)
    return asker is not None and person_id == asker and person_membership(db, room.id, asker) is not None


def answered_by_its_asker(grant_id: int, ctx: Any = Depends(require_workspace_answerer),
                          db: Any = Depends(get_db)) -> None:
    """A dependency for the routes that answer a card: 403 for anyone but a room card's asker. A card not
    found is the route's own 404."""
    from core.models.approval_grants import ApprovalGrant

    grant = db.query(ApprovalGrant).filter(ApprovalGrant.id == grant_id,
                                           ApprovalGrant.workspace_id == ctx.workspace_id).first()
    if grant is None or room_of(db, grant) is None:
        return
    if not may_answer(db, grant, caller_person_id(db, ctx)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ONLY_THE_ASKER)


# What the card list shows a room's card to anyone but its asker: that a card exists, and no more.
SHOWN_TO_OTHERS = ("id", "tool_name", "status", "agent_id", "requested_at", "expires_at", "granted_at", "revoked_at",
                   "answered_at")


def as_the_caller_sees_them(db: Any, ctx: Any, grants: List[Any], payloads: List[dict]) -> List[dict]:
    """The card list's ``payloads`` (one per grant of ``grants``) as the caller may read them: a card raised
    outside a room, or a room's card its own asker reads, in full; another room's card only its id, tool, status,
    agent and timestamps (``SHOWN_TO_OTHERS``): its call, question and words stay the asker's."""
    person = None
    shown = []
    for grant, payload in zip(grants, payloads):
        if room_of(db, grant) is None:
            shown.append(payload)
            continue
        person = caller_person_id(db, ctx) if person is None else person
        asker = asker_of(grant)
        full = asker is not None and asker == person
        shown.append(payload if full else {key: payload.get(key) for key in SHOWN_TO_OTHERS})
    return shown


def open_outside_rooms(db: Any, grants: Iterable[Any]) -> List[Any]:
    """``grants`` less those raised in a room (answered by their asker, in the app, only)."""
    return [grant for grant in grants if room_of(db, grant) is None]


def runs_in_its_room(resume: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    """Wrap ``api.approval_grants._resume_tool_call``: a room card's call resumes under the room's mark,
    for its asker, answered by the agent that raised it."""
    @functools.wraps(resume)
    async def wrapped(db: Any, grant: Any) -> None:
        room = room_of(db, grant)
        if room is None:
            return await resume(db, grant)
        agent_id = int(grant.agent_id) if getattr(grant, "agent_id", None) else None
        mark = RoomTurn(room_id=str(room.id), workspace_id=str(room.workspace_id), asker_id=asker_of(grant) or 0,
                        agent_id=agent_id)
        with room_turn(mark):
            return await resume(db, grant)
    return wrapped


__all__ = ["ONLY_THE_ASKER", "SHOWN_TO_OTHERS", "answered_by_its_asker", "as_the_caller_sees_them", "asker_of",
           "may_answer", "open_outside_rooms", "room_of", "runs_in_its_room"]
