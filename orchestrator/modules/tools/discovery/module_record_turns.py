"""PRD-290 §5.3 (US-104): the record writes one turn makes through an agent's record tools.

A turn makes at most ``config.MODULE_RECORD_TOOL_WRITES_PER_TURN`` writes (a create, a change or an action) through
``platform_create_module_record`` and ``platform_change_module_record``; past it a write is refused, never queued.

The count follows the room field's (``services.rooms.field_turn.FieldTurn``): a count under a lock, taken before
each write, since a turn's tool calls may run at once. It is kept under a key the server sets, never one the model
wrote: the executor strips each of these names from a call and puts its own value back (``SERVER_PARAMS``).

* **A chat turn** is counted by its id (``_turn_id``), for as long as the turn runs.
* **A run with no turn id** (a Playbook step, a scheduled task, a card's resume: only the chat sets a turn id) is
  counted by the person it runs for (``_driving_user_id``), over a window of ``RUN_WINDOW_SECONDS`` that starts at
  its first write. Every such call for that person in the window shares one count, so a run of many calls is
  bounded as a turn is. The agent's id is not part of the key: some paths hand the executor the model's
  parameters with no strip of ``_agent_id``, and a key the model could change would start a fresh count.
* **A call with neither** has no key, and is refused: nothing could bound it.

The counts live in this process, at most ``TURNS_KEPT`` keys at once, the oldest dropped first: a turn's calls run
in the process that runs the turn, and a turn is over long before that many others start.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional

from config import config

TURN_PARAM = "_turn_id"
ASKER_PARAM = "_driving_user_id"
TURNS_KEPT = 4096
RUN_WINDOW_SECONDS = 600.0


@dataclass(frozen=True)
class CountKey:
    """What a write is counted under: a turn's id, or (windowed) the person a run with no turn runs for."""

    name: str
    windowed: bool


@dataclass(frozen=True)
class _Count:
    started: float
    taken: int


class TurnWrites:
    """The writes each key has taken, under one lock."""

    def __init__(self, kept: int = TURNS_KEPT, window: float = RUN_WINDOW_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._kept = kept
        self._window = window
        self._clock = clock
        self._taken: "OrderedDict[str, _Count]" = OrderedDict()
        self._lock = threading.Lock()

    def _current(self, key: CountKey, now: float) -> _Count:
        count = self._taken.pop(key.name, None)
        if count is None or (key.windowed and now - count.started >= self._window):
            return _Count(started=now, taken=0)
        return count

    def take_a_write(self, key: Optional[CountKey], allowed: int) -> bool:
        """Whether one more write may be made under ``key`` (and, if so, it is counted). No key: refused."""
        if key is None:
            return False
        limit = max(int(allowed), 0)
        with self._lock:
            count = self._current(key, self._clock())
            may = count.taken < limit
            self._taken[key.name] = _Count(started=count.started, taken=count.taken + (1 if may else 0))
            while len(self._taken) > self._kept:
                self._taken.popitem(last=False)
            return may


_TURNS = TurnWrites()


def key_of(params: Any) -> Optional[CountKey]:
    """The key the call's writes are counted under, from the parameters the executor set, or None."""
    if not isinstance(params, dict):
        return None
    turn = params.get(TURN_PARAM)
    if turn:
        return CountKey(name=f"turn:{turn}", windowed=False)
    asker = params.get(ASKER_PARAM)
    if asker is not None and str(asker):
        return CountKey(name=f"asker:{asker}", windowed=True)
    return None


def take_a_record_write(params: Any) -> bool:
    """Whether the call may make one more record write through the tools (and, if so, it is counted)."""
    return _TURNS.take_a_write(key_of(params), config.MODULE_RECORD_TOOL_WRITES_PER_TURN)


__all__ = ["RUN_WINDOW_SECONDS", "TURNS_KEPT", "CountKey", "TurnWrites", "key_of", "take_a_record_write"]
