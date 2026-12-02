"""PRD-289 Wave 1 (§5.6, D6, US-106): the mark of a turn an agent runs in a room.

An agent answers a mention in a room in front of everyone in it. So while the turn runs, it is marked
"this turn runs in room R, for the person who asked, A" (``room_turn``), and every rule that decides
what the turn may read or write reads the mark, never a parameter the model can write:

* **Reads follow the room.** There is no viewer: no person's private memory and no person's standing
  rules (``StreamingChatService._bind_turn_person``); no other conversation of the workspace and no
  daily log (``core.security.end_user_turn.reads_no_other_conversation``); no document a team limits or a
  person keeps (``modules.rag.retrieval_filters``, ``services.document_key_access``); the person-keyed
  reads of the platform tools run as no one (``modules.tools.discovery.room_reads``); the chat history
  tool reads this room and nothing else (``modules.tools.discovery.chat_history_read``).
* **What is said in the room stays in the room.** The turn writes no durable memory
  (``core.security.end_user_turn.stores_no_memory``).
* **Actions follow the asker.** The turn is run for the asker (``user_id``), so the tool calls carry them
  as the driving person, with their super-admin flag: the admin gates judge the asker, never the room's
  creator (``chats.user_id``) or another member.

The mark is a context variable, as ``core.security.surface`` is: concurrent turns never see each other's,
and the tasks a turn starts inherit it. It is set by the room's turn producer (``services.rooms.turns``)
for one agent's turn at a time, and by the resume of an approval raised in a room
(``services.rooms.approvals``).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass(frozen=True)
class RoomTurn:
    """A turn in room ``room_id`` of ``workspace_id``, asked for by the person ``asker_id``, answered by
    ``agent_id``."""

    room_id: str
    workspace_id: str
    asker_id: int
    agent_id: Optional[int] = None


_room_turn: ContextVar[Optional[RoomTurn]] = ContextVar("room_turn", default=None)


def current_room_turn() -> Optional[RoomTurn]:
    """The room turn running now; None on any other turn."""
    return _room_turn.get()


def in_a_room_turn() -> bool:
    """Whether the current turn runs in a room."""
    return _room_turn.get() is not None


@contextmanager
def room_turn(turn: Optional[RoomTurn]) -> Iterator[None]:
    """Run the block as ``turn`` (None: as no room's)."""
    token = _room_turn.set(turn)
    try:
        yield
    finally:
        try:
            _room_turn.reset(token)
        except ValueError:  # closed from another context: left as it is (core.security.surface)
            pass


__all__ = ["RoomTurn", "current_room_turn", "in_a_room_turn", "room_turn"]
