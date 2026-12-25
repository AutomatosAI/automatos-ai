"""Telling the people a room is gone for (PRD-289 Wave 1, §5.7, US-107).

A room's event reaches its members only, read when it arrives (``services.rooms.delivery``). The event of a deleted
room, or of a member's removal, arrives after the membership ended, so on that rule alone the people it matters to
most never hear of it: their tab keeps showing the room. ``tell_who_lost_the_room`` sends the room's own event with
the ids of the people whose membership the change ended (``LOST_BY``), written by the server in the transaction that
ended it; ``lost_by`` reads them back for delivery. The ids stay on the server: a stream's frame carries the fields of
``services.board_events.ROOM_FRAME_FIELDS`` and no other.
"""
from __future__ import annotations

import json
import logging
from typing import Any, FrozenSet, Iterable, List

from sqlalchemy import text

from core.models.rooms import ChatMember
from services.board_events import NOTIFY_CHANNEL, ROOM_CHANGED

logger = logging.getLogger(__name__)

LOST_BY = "lost_by"
PEOPLE_PER_EVENT = 400  # a NOTIFY's payload holds at most 8000 bytes
_NOTIFY = text("SELECT pg_notify(:chan, :payload)")


def people_in(db: Any, room_id: Any) -> List[int]:
    """The ``users.id`` of every person who is an active member of the room now."""
    rows = db.query(ChatMember.user_id).filter(ChatMember.chat_id == room_id, ChatMember.left_at.is_(None),
                                               ChatMember.user_id.isnot(None)).order_by(ChatMember.user_id).all()
    return [int(user_id) for (user_id,) in rows]


def _payload(room: Any, people: List[int]) -> str:
    return json.dumps({"workspace_id": str(room.workspace_id), "chat_id": str(room.id), "message_id": None,
                       "event": ROOM_CHANGED, LOST_BY: people})


def tell_who_lost_the_room(db: Any, room: Any, user_ids: Iterable[int]) -> None:
    """The room's event for its members and for ``user_ids``, whose membership this transaction ends; sent when the
    caller commits. As ``notify_room_event``: in a savepoint, and a failure is logged and never raised."""
    people = [int(user_id) for user_id in user_ids]
    try:
        with db.begin_nested():
            for start in range(0, max(len(people), 1), PEOPLE_PER_EVENT):
                db.execute(_NOTIFY, {"chan": NOTIFY_CHANNEL,
                                     "payload": _payload(room, people[start:start + PEOPLE_PER_EVENT])})
    except Exception:  # noqa: BLE001 — the event is a refresh, not a guarantee: logged, and the change goes on
        logger.exception("[rooms] the event for those who lost room %s could not be sent", room.id)


def lost_by(payload: str) -> FrozenSet[int]:
    """The people a room event's ``payload`` says it ended the membership of; none for any other payload."""
    try:
        data = json.loads(payload)
    except (TypeError, ValueError):
        return frozenset()
    named = data.get(LOST_BY) if isinstance(data, dict) else None
    return frozenset(one for one in named if isinstance(one, int)) if isinstance(named, list) else frozenset()


__all__ = ["LOST_BY", "lost_by", "people_in", "tell_who_lost_the_room"]
