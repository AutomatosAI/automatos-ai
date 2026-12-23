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

**A later run** (``later``): work set from a room's live turn that runs afterwards under the room's rule, a
scheduled task's run (``services.rooms.schedules``), carries the mark with ``later`` set. Every rule above reads
it the same way; what differs is that a later run reads and reports, and does nothing else: it may read what
the room may read and post its one reply into the room; it runs only the actions its registry marks a read and no
app action (``modules.tools.discovery.room_reads``, ``core.composio.room_files``), sets no schedule and cancels
none, escalates nothing (``services.rooms.watch_runs``), has nobody's admin, owner or super-admin authority
(``room_reads.asker_is_an_admin``, ``modules.policy.gate``), and never waits for a person: nobody is there to
answer a card (``modules.tools.execution.tool_grants``, ``modules.policy.gate``).

**A turn a product's end user asked for** (``end_user_record_id``, PRD-303): in a product's room the asker may be
an end user, never a person of the workspace. The mark then names them by their consent record and names no person
(``asker_id`` None): never both. An end user has no authority in the workspace (``nobodys_authority``): no admin,
owner or super-admin gate passes, nothing waits for a person's yes, and the turn runs as no one
(``turn_person``), so no reader falls back to the workspace's default user. Its agent is lean: it runs only the
actions it was granted. A reader that needs a person and finds none refuses.

**The message answered** (``message_id``, PRD-289 Wave 2): the message this turn answers: the person's message for a
mention, the ask's message for a turn another agent's ask started, the reply's message for a turn a late reply
started (``services.rooms.turns``). The ask tools read it, never a parameter, to find the chain the turn belongs
to (``services.rooms.ask_store``); a mark that names none (a card's resume, a later run) asks no agent.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass(frozen=True)
class RoomTurn:
    """A turn in room ``room_id`` of ``workspace_id``, asked for by the person ``asker_id`` (or, in a product's
    room, by the end user ``end_user_record_id``, never both), answered by ``agent_id``; ``later`` when it is
    work set from a live turn that runs afterwards, not the live turn; ``message_id`` the message the turn
    answers, when it answers one; ``followup_depth`` counts post-approval automatic follow-up turns so they
    stay strictly bounded."""

    room_id: str
    workspace_id: str
    asker_id: Optional[int]
    agent_id: Optional[int] = None
    later: bool = False
    message_id: Optional[str] = None
    followup_depth: int = 0
    end_user_record_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.end_user_record_id is not None and self.asker_id:
            raise ValueError("a room turn's asker is a person or an end user, never both")


# What a later run answers where a call would wait for a person's yes: nobody is there to give it.
NO_ONE_TO_ASK = "That needs a yes from a person. Ask me in the room."
NO_ONE_TO_ASK_REASON = "it needs a person's yes, and nobody is there to give it in work that runs later"

_room_turn: ContextVar[Optional[RoomTurn]] = ContextVar("room_turn", default=None)


def current_room_turn() -> Optional[RoomTurn]:
    """The room turn running now; None on any other turn."""
    return _room_turn.get()


def in_a_room_turn() -> bool:
    """Whether the current turn runs in a room."""
    return _room_turn.get() is not None


def in_a_later_room_run() -> bool:
    """Whether the current run is a room's later run (set from a live turn, run afterwards)."""
    turn = _room_turn.get()
    return turn is not None and turn.later


def asked_by_an_end_user() -> bool:
    """Whether the current room turn was asked for by a product's end user (PRD-303)."""
    turn = _room_turn.get()
    return turn is not None and turn.end_user_record_id is not None


def nobodys_authority() -> bool:
    """Whether the current room turn runs with no person's authority: a later run, or a turn an end user asked
    for (PRD-303 D4). No admin, owner or super-admin gate passes, and nothing waits for a person's yes."""
    turn = _room_turn.get()
    return turn is not None and (turn.later or turn.end_user_record_id is not None)


def turn_person(user_id: Optional[int]) -> Optional[int]:
    """The person a turn run for ``user_id`` acts for: nobody in a room turn an end user asked for (the turn's
    ``user_id`` then only owns the room's chat row), ``user_id`` otherwise."""
    return None if asked_by_an_end_user() else user_id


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


__all__ = ["NO_ONE_TO_ASK", "NO_ONE_TO_ASK_REASON", "RoomTurn", "asked_by_an_end_user", "current_room_turn",
           "in_a_later_room_run", "in_a_room_turn", "nobodys_authority", "room_turn", "turn_person"]
