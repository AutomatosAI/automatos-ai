"""A card raised by a mention is its asker's to answer (PRD-289 Wave 1, §5.6, US-106).

A tool call an agent makes in a room's turn may raise a card (an approval or a question,
``approval_grants``) before it runs. The card's call keeps the context it was made in
(``details.caller_context``: the chat it was made in, ``conversation_id``, and the person it was made
for, ``driving_user_id``, the asker). When that chat is a room, the card is the asker's alone:

* **Answering it** (grant, deny, answer: ``api/approval_grants.py``) is refused (403,
  ``answered_by_its_asker``) to everyone but the asker, while they may still post in the room (a member with a
  room role that may post, active in the workspace; a viewer may not): never another member, the room's creator, or a workspace admin who is not the asker. A room card that
  names no asker is answered by no one.
* **Reading it** is its asker's alone, wherever it is read (``seen_in_full``, the one rule every reader
  follows): the card list (``GET /api/v1/approval-grants``) shows anyone else only that it exists
  (``as_the_caller_sees_them``, ``SHOWN_TO_OTHERS``); its view (``GET .../{id}/view``) is a 404 for anyone
  else (``kept_from_the_caller``); a Needs-you row shows anyone else a fixed title (``ROOM_CARD_TITLE``)
  and nothing it would open (``services.needs_you``). Revoking it (``/revoke``) is its asker's, as
  answering it is.
* **Telegram** cannot say which person replies, so a room's question is never answered there
  (``open_outside_rooms``, read by ``api/webhooks.py``).
* **Its resume** runs as the turn it was raised in did (``runs_in_its_room``): under the room's mark, for
  the asker, so its reads follow the room and it writes no memory. The line that says what the asker's
  click ran is posted under the same mark (``in_its_room``), so the room's door takes it, as the agent's.
* **What it was raised for** (``request_behind_the_click``): the card keeps the id of the message its turn answered
  (``ROOM_MESSAGE_KEY``), so the turn that follows the click can ask other agents as part of that same request
  (``services.rooms.ask_store.chain_from``).
"""
from __future__ import annotations

import functools
import uuid
from contextlib import contextmanager
from typing import Any, Awaitable, Callable, Dict, Iterable, Iterator, List, Optional

from fastapi import Depends, HTTPException, status

from core.auth.workspace_admin import require_grant_answerer, require_workspace_admin
from core.database.database import get_db
from core.models.core import Chat, Message
from core.models.rooms import CHAT_KIND_ROOM
from core.security.room_turn import RoomTurn, room_turn
from services.click_results import ORIGIN
from services.rooms.access import caller_person_id
from services.rooms.roster import asker_may_post, room_roster

ONLY_THE_ASKER = "Only the person whose mention raised this card can answer it."
# What a Needs-you row of a room's card says to anyone but its asker: that one waits, and none of its words.
ROOM_CARD_TITLE = "An approval is waiting in a room"
# In a card's ``details``: the message the room turn that raised it answered.
ROOM_MESSAGE_KEY = "room_message_id"


def _context(grant: Any) -> dict:
    details = grant.details if isinstance(getattr(grant, "details", None), dict) else {}
    context = details.get("caller_context")
    return context if isinstance(context, dict) else {}


def _chat_id_of(grant: Any) -> Optional[uuid.UUID]:
    """The chat the card's call was made in, as its id, or None."""
    raw = _context(grant).get("conversation_id")
    try:
        return uuid.UUID(str(raw)) if raw else None
    except ValueError:
        return None


def _is_its_room(chat: Any, grant: Any) -> bool:
    return chat is not None and chat.kind == CHAT_KIND_ROOM and str(chat.workspace_id) == str(grant.workspace_id)


def room_of(db: Any, grant: Any) -> Optional[Any]:
    """The room the card was raised in, or None when it was raised anywhere else."""
    chat_id = _chat_id_of(grant)
    chat = db.get(Chat, chat_id) if chat_id is not None else None
    return chat if _is_its_room(chat, grant) else None


def rooms_of(db: Any, grants: Iterable[Any]) -> Dict[Any, Any]:
    """The room each of ``grants`` was raised in, by grant id, read in one query; a card raised anywhere
    else is left out (``room_of``'s rule for many cards at once)."""
    asked_in = {grant.id: (grant, chat_id) for grant in grants if (chat_id := _chat_id_of(grant)) is not None}
    if not asked_in:
        return {}
    chat_ids = {chat_id for _grant, chat_id in asked_in.values()}
    rooms = {chat.id: chat for chat in db.query(Chat).filter(Chat.id.in_(chat_ids), Chat.kind == CHAT_KIND_ROOM)}
    return {grant_id: rooms[chat_id] for grant_id, (grant, chat_id) in asked_in.items()
            if _is_its_room(rooms.get(chat_id), grant)}


def seen_in_full(grant: Any, room: Optional[Any], person_id: Optional[int]) -> bool:
    """Whether ``person_id`` may read ``grant``'s words (its call, question, reason, result), ``room`` being the
    room it was raised in (``room_of``, ``rooms_of``) or None: a card raised outside a room, yes; a room's card,
    its asker alone. Every reader of a card asks this."""
    if room is None:
        return True
    asker = asker_of(grant)
    return asker is not None and person_id == asker


def asker_of(grant: Any) -> Optional[int]:
    """The person the card's call was made for (the asker), or None."""
    value = str(_context(grant).get("driving_user_id") or "").strip()
    return int(value) if value.isdigit() else None


def _uuid(value: Any) -> Optional[uuid.UUID]:
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None


def request_behind_the_click(db: Any, room_id: Any, message_id: Any, asker_id: int) -> Optional[uuid.UUID]:
    """The message ``asker_id``'s card was raised for, ``message_id`` being the room's line that says what the card's
    click ran. None for any other message, another person's or another room's card, and a card that names none."""
    from core.models.approval_grants import ApprovalGrant

    said = db.query(Message.source, Chat.workspace_id).join(Chat, Chat.id == Message.chat_id).filter(
        Message.id == _uuid(message_id), Message.chat_id == _uuid(room_id)).first()
    source = said.source if said is not None and isinstance(said.source, dict) else {}
    if source.get("origin") != ORIGIN or not isinstance(source.get("grant_id"), int):
        return None
    grant = db.query(ApprovalGrant).filter(ApprovalGrant.id == source["grant_id"],
                                           ApprovalGrant.workspace_id == said.workspace_id).first()
    if grant is None or asker_of(grant) != int(asker_id) or _chat_id_of(grant) != _uuid(room_id):
        return None
    return _uuid(grant.details.get(ROOM_MESSAGE_KEY))


def may_answer(db: Any, grant: Any, person_id: Optional[int]) -> bool:
    """Whether ``person_id`` may answer ``grant``: anyone the route lets, for a card raised outside a room;
    for a room's card, its asker alone, while they may still post in the room (``roster.asker_may_post``: a shown
    member, active in the workspace, with a room role that may post), read at answer time."""
    room = room_of(db, grant)
    if room is None:
        return True
    asker = asker_of(grant)
    return asker is not None and person_id == asker and asker_may_post(room_roster(db, room), asker)


def _refused_to_all_but_its_asker(db: Any, ctx: Any, grant_id: int) -> None:
    """403 for anyone but a room card's asker (``may_answer``); a card raised elsewhere, or not found (the
    route's own 404), passes."""
    from core.models.approval_grants import ApprovalGrant

    grant = db.query(ApprovalGrant).filter(ApprovalGrant.id == grant_id,
                                           ApprovalGrant.workspace_id == ctx.workspace_id).first()
    if grant is None or room_of(db, grant) is None:
        return
    if not may_answer(db, grant, caller_person_id(db, ctx)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ONLY_THE_ASKER)


def answered_by_its_asker(grant_id: int, ctx: Any = Depends(require_grant_answerer),
                          db: Any = Depends(get_db)) -> None:
    """A dependency for the routes that answer a card (grant, deny, answer), built on the gate those routes
    carry (``require_grant_answerer``: the card itself picks who may answer it): 403 for anyone but a room
    card's asker."""
    _refused_to_all_but_its_asker(db, ctx, grant_id)


def revoked_by_its_asker(grant_id: int, ctx: Any = Depends(require_workspace_admin),
                         db: Any = Depends(get_db)) -> None:
    """The same rule for ``/revoke``, built on the admin gate that route carries, so it stays gated by
    ``require_workspace_admin`` alone: 403 for anyone but a room card's asker."""
    _refused_to_all_but_its_asker(db, ctx, grant_id)


# What the card list shows a room's card to anyone but its asker: that a card exists, and no more.
SHOWN_TO_OTHERS = ("id", "tool_name", "status", "agent_id", "requested_at", "expires_at", "granted_at", "revoked_at",
                   "answered_at")


def as_the_caller_sees_them(db: Any, ctx: Any, grants: List[Any], payloads: List[dict]) -> List[dict]:
    """The card list's ``payloads`` (one per grant of ``grants``) as the caller may read them (``seen_in_full``):
    a card raised outside a room, or a room's card its own asker reads, in full; another room's card only its id,
    tool, status, agent and timestamps (``SHOWN_TO_OTHERS``): its call, question and words stay the asker's. The
    cards' rooms are read in one query (``rooms_of``)."""
    rooms = rooms_of(db, grants)
    person = caller_person_id(db, ctx) if rooms else None
    return [payload if seen_in_full(grant, rooms.get(grant.id), person)
            else {key: payload.get(key) for key in SHOWN_TO_OTHERS}
            for grant, payload in zip(grants, payloads)]


def kept_from_the_caller(db: Any, ctx: Any, view_id: str) -> bool:
    """Whether the card a view's id names (``services.approval_views.grant_number``) is a room's whose words the
    caller may not read (``seen_in_full``): its view is then answered as a card that does not exist. False for
    an id that names no card in the caller's workspace (the view's own answer stands)."""
    from core.models.approval_grants import ApprovalGrant
    from services.approval_views import grant_number

    number = grant_number(view_id)
    grant = None if number is None else db.query(ApprovalGrant).filter(
        ApprovalGrant.id == number, ApprovalGrant.workspace_id == ctx.workspace_id).first()
    room = room_of(db, grant) if grant is not None else None
    return room is not None and not seen_in_full(grant, room, caller_person_id(db, ctx))


def open_outside_rooms(db: Any, grants: Iterable[Any]) -> List[Any]:
    """``grants`` less those raised in a room (answered by their asker, in the app, only)."""
    return [grant for grant in grants if room_of(db, grant) is None]


def _mark(room: Any, grant: Any) -> RoomTurn:
    """The room's mark a card's own work runs under: the room, for its asker, as the agent that raised it."""
    agent_id = int(grant.agent_id) if getattr(grant, "agent_id", None) else None
    return RoomTurn(room_id=str(room.id), workspace_id=str(room.workspace_id), asker_id=asker_of(grant) or 0,
                    agent_id=agent_id)


@contextmanager
def in_its_room(db: Any, grant: Any) -> Iterator[None]:
    """Run the block under the mark of the room ``grant`` was raised in (``_mark``, as its resume runs); a card
    raised anywhere else runs the block as it is."""
    room = room_of(db, grant)
    if room is None:
        yield
        return
    with room_turn(_mark(room, grant)):
        yield


def runs_in_its_room(resume: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    """Wrap ``api.approval_grants._resume_tool_call``: a room card's call resumes under the room's mark,
    for its asker, answered by the agent that raised it."""
    @functools.wraps(resume)
    async def wrapped(db: Any, grant: Any) -> None:
        room = room_of(db, grant)
        if room is None:
            return await resume(db, grant)
        with room_turn(_mark(room, grant)):
            return await resume(db, grant)
    return wrapped


__all__ = ["ONLY_THE_ASKER", "ROOM_CARD_TITLE", "ROOM_MESSAGE_KEY", "SHOWN_TO_OTHERS", "answered_by_its_asker",
           "as_the_caller_sees_them", "asker_of", "in_its_room", "kept_from_the_caller", "may_answer",
           "open_outside_rooms", "request_behind_the_click", "revoked_by_its_asker", "room_of", "rooms_of",
           "runs_in_its_room", "seen_in_full"]
