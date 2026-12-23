"""PRD-300 §5.9 (since 23 Dec 2026): the record of who wrote the lessons a run was given.

A run of an agent's ticket, Mission step or Playbook step is given lessons: the notes other cards were sent back or
approved with (``services.ticket_redo``). When the prompt is built, the writers of exactly the notes it folds in are
written on the server-managed state of the work it runs for, under ``LESSON_WRITERS``:

* a ticket's claim (the board's dispatcher, a Claude Code session's host) and a ticket Auto starts: its
  ``planning_data``, replaced on each claim;
* a Playbook's step: its run's ``execution_metadata``, added to for each step;
* a Mission's step: its run's ``config``, added to for each step.

``dashboard_run_asker`` reads the record: each writer must be an owner or admin, or a key that saves, and work that
relies on someone's standing with no record (a run from before this, or a prompt that wrote none) waits for a person.

A writer is a person's ``users.id``, a key's ``sdk:<key id>``, or ``UNKNOWN_PERSON`` (``key_work_marks.actors_name``).
No request sets the record: every path that turns a caller's input into one of those fields drops the key
(``without_the_record``), and the board's PATCH keeps the server's.

Nothing here touches the database.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Iterable, Mapping, Optional

LESSON_WRITERS = "lesson_writers"
MOST_WRITERS = 200  # past it, the record names an unknown person too: the run is no manager's to ask for
UNKNOWN_WRITER = "?"  # the same as ``key_work_marks.UNKNOWN_PERSON``


def recorded_writers(state: Any) -> Optional[FrozenSet[str]]:
    """The writers recorded on ``state`` (a ticket's planning data, a run's metadata or config); None with no record."""
    listed = state.get(LESSON_WRITERS) if isinstance(state, Mapping) else None
    return frozenset(str(name) for name in listed) if isinstance(listed, list) else None


def with_writers(state: Any, writers: Iterable[str], *, added: bool = False) -> dict:
    """``state`` with ``writers`` as its record (a new dict); with ``added``, beside the writers already recorded."""
    base = dict(state) if isinstance(state, Mapping) else {}
    before = (recorded_writers(base) or frozenset()) if added else frozenset()
    named = sorted({*before, *(str(name) for name in writers)})
    if len(named) > MOST_WRITERS:
        named = sorted({*named[:MOST_WRITERS], UNKNOWN_WRITER})
    return {**base, LESSON_WRITERS: named}


def without_the_record(state: Any) -> Any:
    """``state`` as a caller sent it, less the record only the server writes (anything else, as it is)."""
    if not isinstance(state, Mapping) or LESSON_WRITERS not in state:
        return state
    return {key: value for key, value in state.items() if key != LESSON_WRITERS}


__all__ = ["LESSON_WRITERS", "UNKNOWN_WRITER", "recorded_writers", "with_writers", "without_the_record"]
