"""PRD-290 §5.3 (US-104): the record writes one turn makes through an agent's record tools.

A turn makes at most ``config.MODULE_RECORD_TOOL_WRITES_PER_TURN`` writes (a create, a change or an action) through
``platform_create_module_record`` and ``platform_change_module_record``; past it a write is refused, never queued.

The count follows the room field's (``services.rooms.field_turn.FieldTurn``): a count under a lock, taken before
each write, since a turn's tool calls may run at once. A record tool runs in any turn, not only a room's, so the
count is kept by the turn's id, which the executor sets on every call from the server's context (``_turn_id``),
never from anything the model wrote. A call with no turn id (one call run alone, such as the resume of a card) is
a turn of its own and, as the field's, writes at most one record.

The counts live in this process, at most ``TURNS_KEPT`` turns at once, the oldest dropped first: a turn's calls run
in the process that runs the turn, and a turn is over long before that many others start.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Optional

from config import config

TURN_PARAM = "_turn_id"
TURNS_KEPT = 4096
ALONE_ALLOWED = 1


class TurnWrites:
    """The writes each turn has taken, by its id, under one lock."""

    def __init__(self, kept: int = TURNS_KEPT) -> None:
        self._kept = kept
        self._taken: "OrderedDict[str, int]" = OrderedDict()
        self._lock = threading.Lock()

    def take_a_write(self, turn_id: Optional[str], allowed: int) -> bool:
        """Whether the turn ``turn_id`` may make one more write (and, if so, it is counted). A call with no turn
        id is a turn of its own, of at most ``ALONE_ALLOWED`` writes."""
        limit = max(int(allowed), 0)
        if not turn_id:
            return limit >= ALONE_ALLOWED
        with self._lock:
            taken = self._taken.pop(turn_id, 0)
            may = taken < limit
            self._taken[turn_id] = taken + 1 if may else taken
            while len(self._taken) > self._kept:
                self._taken.popitem(last=False)
            return may


_TURNS = TurnWrites()


def turn_of(params: Any) -> Optional[str]:
    """The id of the turn the call runs in, as the executor set it, or None."""
    value = params.get(TURN_PARAM) if isinstance(params, dict) else None
    return str(value) if value else None


def take_a_record_write(params: Any) -> bool:
    """Whether the call's turn may make one more record write through the tools (and, if so, it is counted)."""
    return _TURNS.take_a_write(turn_of(params), config.MODULE_RECORD_TOOL_WRITES_PER_TURN)


__all__ = ["TURNS_KEPT", "TurnWrites", "take_a_record_write", "turn_of"]
