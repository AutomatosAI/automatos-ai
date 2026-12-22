"""Which workspaces have a spending limit, as this process last read it (PRD-307 §10.3, item 5).

An answer is fresh for ``FRESH_SECONDS``: a workspace with no limit costs no query in that time. A save forgets the
workspace here at once; another process sees the change when its own answer is no longer fresh. A stale answer is
kept: when the limit cannot be read, it says whether there was one and what to do then (``last``).
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Tuple

FRESH_SECONDS = 30
MAX_WORKSPACES = 10_000


@dataclass(frozen=True)
class Known:
    """What was read: whether there is a limit, whether it stops work, and whether a failed read does."""

    limited: bool
    stops: bool = False
    fail_closed: bool = False


NO_LIMIT = Known(limited=False)

_lock = threading.Lock()
_answers: "OrderedDict[str, Tuple[Known, float]]" = OrderedDict()
_saves = 0  # an answer read before a save is never kept after it


def _clock() -> float:
    return time.monotonic()


def fresh(workspace_id: Any) -> Optional[Known]:
    """The answer, while it is fresh; None when it must be read."""
    with _lock:
        held = _answers.get(str(workspace_id))
    return held[0] if held is not None and _clock() < held[1] else None


def last(workspace_id: Any) -> Optional[Known]:
    """The last answer, fresh or not; None when this process never read one."""
    with _lock:
        held = _answers.get(str(workspace_id))
    return held[0] if held is not None else None


def reading() -> int:
    """Taken before a read and given to ``keep`` with what it found."""
    with _lock:
        return _saves


def keep(workspace_id: Any, known: Known, began: int) -> None:
    """Keep what a read found, unless a limit was saved since the read began."""
    with _lock:
        if began != _saves:
            return
        _answers[str(workspace_id)] = (known, _clock() + FRESH_SECONDS)
        _answers.move_to_end(str(workspace_id))
        while len(_answers) > MAX_WORKSPACES:
            _answers.popitem(last=False)


def forget(workspace_id: Any) -> None:
    """A limit was saved or removed: the next call reads it."""
    global _saves
    with _lock:
        _saves += 1
        _answers.pop(str(workspace_id), None)


def forget_all() -> None:
    """Start again, as a new process does (tests)."""
    global _saves
    with _lock:
        _saves += 1
        _answers.clear()
