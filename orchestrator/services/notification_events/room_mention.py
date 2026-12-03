"""PRD-289 Wave 4 (US-402, D12): a person mentioned in a room is told on their phone.

``POST /api/rooms/{room_id}/messages`` (``api/rooms.py``) calls :func:`announce` after it committed the
message, with plain values: the workspace, the room, the message's id, its author and its
server-checked mentions. For each person mentioned other than the author (each once, however often
they are named), :func:`announce` hands one ``room_mention`` push event to the push fan-out's own
threads (``services.push.fanout.deliver_later``), so the request never waits on the database reads or
on Expo. Who is pushed, and what it says, is decided there at send time (``services.push.room_rules``):
an active member of the room who has not muted it, still active in the workspace, with a phone whose
app registered the ``room_mention`` category, sent once per message, never the message's text.

Only that route's messages carry a person's mention. An agent's reply is saved with no mentions
(``services.rooms.messages``), and its text is never read for names, so no agent reply raises this.

A mention raises a push and nothing else: no bell row, email, Telegram, Slack or webhook line. It does
not go through ``core.services.notification_dispatcher``, whose routes and preference rows could send
a workspace-wide channel a line about a room.

Nothing is handed over while rooms are off. A push is a courtesy, never part of the post: nothing here
raises, and a failure is logged with ids only.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

from core.models.rooms import MENTION_USER
from services.push.fanout import PushEvent, deliver_later
from services.push.payload import ROOM_MENTION
from services.push.room_rules import ROOM_LINK_TYPE, rooms_on

logger = logging.getLogger(__name__)

ANNOUNCE_FAILED = "Room mention push: not handed over (room %s, message %s)"


def mentioned_people(mentions: Any, author_user_id: Optional[int]) -> Tuple[int, ...]:
    """The people ``mentions`` name, each once, less the author, in id order."""
    if not isinstance(mentions, list):
        return ()
    named = (mention.get("id") for mention in mentions
             if isinstance(mention, dict) and mention.get("type") == MENTION_USER)
    return tuple(sorted({person for person in named if type(person) is int and person != author_user_id}))


def _events(workspace_id: Any, room_id: Any, message_id: Any, people: Tuple[int, ...]) -> Tuple[PushEvent, ...]:
    return tuple(
        PushEvent(workspace_id=str(workspace_id), event_type=ROOM_MENTION, link_type=ROOM_LINK_TYPE,
                  link_id=str(room_id), message_id=str(message_id), user_id=person)
        for person in people
    )


def announce(*, workspace_id: Any, room_id: Any, message_id: Any, author_user_id: Optional[int],
             mentions: Any) -> int:
    """Hand one ``room_mention`` push per person mentioned (not the author) to the push threads; how many
    were handed over. 0 while rooms are off. Never raises."""
    try:
        if not rooms_on():
            return 0
        events = _events(workspace_id, room_id, message_id, mentioned_people(mentions, author_user_id))
        for event in events:
            deliver_later(event)
    except Exception:
        logger.exception(ANNOUNCE_FAILED, room_id, message_id)
        return 0
    return len(events)


__all__ = ["announce", "mentioned_people"]
