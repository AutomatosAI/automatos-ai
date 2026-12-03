"""A background post into a room (PRD-289 Wave 1, §5.3 "the background", §5.11).

A scheduled task, a Watch or a Mission posts into a chat through ``services.chat_messenger``. When the
chat it posts back to is a room, the post goes through here instead of the personal path:

* **only a run that carries THIS room's mark posts into it** (``core.security.room_turn``): work run
  outside a room turn read under the ordinary rules, so what it made never reaches a room, whatever chat id it was given;
* any post made under a room's later mark (a scheduled task's, a Watch's) is re-checked again here, just before
  it is saved (``later_runs.refused_before_its_post``): when the room's rule no longer lets the run go on, nothing
  is posted. Only the fixed note an agent posts when work does not run passes without it, by name;
* it is saved through ``services.rooms.messages.save_room_message`` with the producing agent as its
  author (``author_agent_id``, role ``assistant``) and the same ``source`` provenance a chat post carries;
* the agent must be an ACTIVE member of the room when it posts; a post with no agent, or by an agent
  removed since, is refused: nothing is saved and the refusal is logged. A room never gets an anonymous
  assistant message;
* when the producer acts for a person (a Watch's or a Mission's creator), that person must be an active
  member too: someone who left a room no longer posts into it through their Watch;
* the room's event is ``notify_room_event`` (ids only, for its members), never ``notify_chat_event`` to
  the creator alone, and no ``auto_message`` notice is sent: push for rooms is mentions only (Wave 4).
  The save commits the message before the event is queued, so the event is committed here: a NOTIFY is
  sent only on commit, and a producer may never commit again.

Membership is read here and nowhere else for this path; the messenger has already checked the room is
in the post's workspace.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional

from core.security.room_turn import current_room_turn
from services.rooms.later_runs import refused_before_its_post
from services.rooms.members import is_active_agent, is_active_person
from services.rooms.messages import save_room_message

logger = logging.getLogger(__name__)

NOT_THIS_ROOMS_RUN = "the run that made it carries no mark of this room"
NO_AGENT = "no agent is named as its author"
AGENT_NOT_A_MEMBER = "its agent is not an active member of the room"
PERSON_NOT_A_MEMBER = "the person it acts for is not an active member of the room"


def refusal(db: Any, room: Any, author_agent_id: Optional[int], person_id: Optional[int]) -> Optional[str]:
    """Why a background post into ``room`` is refused, or None when it may be saved. First, the run that
    made it must carry ``room``'s mark (``current_room_turn``): no mark, or another room's, is refused."""
    turn = current_room_turn()
    if turn is None or str(turn.room_id) != str(room.id):
        return NOT_THIS_ROOMS_RUN
    rechecked = refused_before_its_post(db, room.id)
    if rechecked is not None:
        return rechecked
    if author_agent_id is None:
        return NO_AGENT
    if not is_active_agent(db, room.id, int(author_agent_id)):
        return AGENT_NOT_A_MEMBER
    if person_id is not None and not is_active_person(db, room.id, int(person_id)):
        return PERSON_NOT_A_MEMBER
    return None


def _notify(db: Any, room: Any, message: Any) -> None:
    """The room's event for the saved message (best-effort, as every board event is)."""
    from services.board_events import notify_room_event

    notify_room_event(db, workspace_id=room.workspace_id, chat_id=room.id, message_id=message.id)


def post_into_room(db: Any, room: Any, *, parts: List[Mapping[str, Any]], source: Dict[str, Any],
                   author_agent_id: Optional[int], person_id: Optional[int]) -> Optional[Any]:
    """Save one background message in ``room`` as ``author_agent_id`` and send the room's event (both
    committed); the saved row, or None when the post is refused (logged, nothing written)."""
    why = refusal(db, room, author_agent_id, person_id)
    if why is not None:
        logger.warning("[rooms] background post into room %s refused: %s (origin=%s, agent=%s)",
                       room.id, why, source.get("origin"), author_agent_id)
        return None
    message = save_room_message(db, room, parts, author_agent_id=int(author_agent_id), source=source)
    _notify(db, room, message)
    db.commit()  # the NOTIFY is sent on commit; the save already committed the message
    return message


def is_room_post(message: Any) -> bool:
    """Whether a saved background message is a room's: only a room message carries an agent author
    (every personal-chat row keeps ``author_agent_id`` NULL, ``core.models.rooms``)."""
    return isinstance(getattr(message, "author_agent_id", None), int)


__all__ = [
    "AGENT_NOT_A_MEMBER",
    "NOT_THIS_ROOMS_RUN",
    "NO_AGENT",
    "PERSON_NOT_A_MEMBER",
    "is_room_post",
    "post_into_room",
    "refusal",
]
