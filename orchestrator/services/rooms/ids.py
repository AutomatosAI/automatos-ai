"""The ids a room's later work is named by, read one strict way (PRD-289 §5.11).

A room decides whether a scheduled task, a Watch or a board ticket is its own from the id a call or a route
names. The id it checks must be the id the change then acts on: an id read one way by the room's check and
another by the database (``"+12"``, ``" 12 "``, ``12.0``, ``True``) would let a call name a room's row while the
check reads none. So each id is parsed once, here, and the parsed value is what the check reads and the change
receives. Anything else names nothing ("not found").

* ``task_number``: a scheduled task's id or a board ticket's number. An ``int`` that is not a ``bool``, or a
  string of ASCII digits (after ``strip()``) whose ``int()`` succeeds; and within the column's range (``INT4_MAX``),
  so a very large number is "not found", never a database error.
* ``watch_id``: a Watch's id. A ``uuid.UUID``, or a string (after ``strip()``) in the canonical 8-4-4-4-12 hex
  form; returned in its canonical lower-case text.
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Optional

INT4_MAX = 2_147_483_647  # agent_scheduled_tasks.id and board_tasks.id are INTEGER
_DIGITS = re.compile(r"[0-9]+")
_CANONICAL_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def _number_of(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if not isinstance(value, str) or not _DIGITS.fullmatch(value.strip()):
        return None
    try:
        return int(value.strip())
    except ValueError:  # more digits than Python reads as an int
        return None


def task_number(value: Any) -> Optional[int]:
    """``value`` as a task id or a ticket number, or None when it names none (see the module's docstring)."""
    number = _number_of(value)
    return number if number is not None and 0 < number <= INT4_MAX else None


def watch_id(value: Any) -> Optional[str]:
    """``value`` as a Watch's id in its canonical text, or None when it names none."""
    if isinstance(value, uuid.UUID):
        return str(value)
    if not isinstance(value, str) or not _CANONICAL_UUID.fullmatch(value.strip()):
        return None
    return str(uuid.UUID(value.strip()))


__all__ = ["INT4_MAX", "task_number", "watch_id"]
