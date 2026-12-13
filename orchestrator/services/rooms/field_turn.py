"""What one agent's turn in a room may write into the room's field (PRD-289 Wave 3, US-301).

The room comes from the mark (``core.security.room_turn``), never from here. This adds what the mark does not
carry: the message the turn answers (each entry names the message it came from), how many entries the
turn has written, against ``config.ROOM_FIELD_WRITES_PER_TURN``, and the turn's block mark
(``services.rooms.turn_input``), so entries read back from the field come inside the same marked block as the
room's conversation. The room's turn producer opens it for one
agent's turn (``services.rooms.turns._answer``), beside the mark; the turn's tool calls, and the tasks they
start, see the same one.

A turn that carries a product's app context (PRD-303 §5.5) keeps nothing in the field (``closed``): the app context
is never saved, and an entry the agent wrote from it would save it.

A call that runs under a room's mark with no turn opened here (the resume of a card answered later, which runs
one call alone: ``services.rooms.approvals``) writes at most one entry, from no known message.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

from config import config
from services.rooms.turn_input import new_mark


class FieldTurn:
    """One turn's writes: the message it answers, a count the turn's calls share (under a lock: the turn's tool
    calls may run at once), and the turn's block mark (a fresh one when none is given)."""

    def __init__(self, message_id: Optional[str], allowed: int, mark: Optional[str] = None,
                 closed: bool = False) -> None:
        self.message_id = message_id
        self.mark = mark or new_mark()
        self.closed = bool(closed)  # PRD-303: the turn carries app context, so it keeps nothing
        self._allowed = 0 if self.closed else max(int(allowed), 0)
        self._written = 0
        self._lock = threading.Lock()

    def take_a_write(self) -> bool:
        """Whether one more entry may be written in this turn (and, if so, counted)."""
        with self._lock:
            if self._written >= self._allowed:
                return False
            self._written += 1
            return True


_field_turn: ContextVar[Optional[FieldTurn]] = ContextVar("room_field_turn", default=None)


def current_field_turn() -> FieldTurn:
    """The turn running now; for a call with none opened (a card's resume), a turn of one write from no known
    message."""
    turn = _field_turn.get()
    return turn if turn is not None else FieldTurn(None, 1)


@contextmanager
def field_turn(message_id: Optional[str], mark: Optional[str] = None, *,
               closed: bool = False) -> Iterator[FieldTurn]:
    """Open one agent's turn in a room, answering ``message_id``, with ``config.ROOM_FIELD_WRITES_PER_TURN``
    writes; ``mark``: the block mark its input was built with; ``closed``: none at all (PRD-303: the turn carries
    a product's app context)."""
    turn = FieldTurn(message_id, config.ROOM_FIELD_WRITES_PER_TURN, mark, closed=closed)
    token = _field_turn.set(turn)
    try:
        yield turn
    finally:
        try:
            _field_turn.reset(token)
        except ValueError:  # closed from another context: left as it is (as core.security.room_turn)
            pass


__all__ = ["FieldTurn", "current_field_turn", "field_turn"]
