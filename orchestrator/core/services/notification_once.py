"""PRD-315 3.4: one thing that happened, one notice in each place.

A heartbeat's tick files a report and says it finished, and a Playbook's run says it finished and files a
report: two events, each with its own preferences, for one thing that happened. Both went to the bell, so
the owner read the same news twice.

Holding one of the two events back (``notification_dispatcher.holding``) would silence a channel a person
chose for that event only. Inside ``one_notice_each`` both are still sent, each to its own destinations, and
a destination the first one reached is skipped by the second: the bell, a channel or a webhook hears it once,
and none of them is left out.

A ContextVar scopes the block to the running task. The dispatches are awaited in the block's own task, never
in one it starts: what a child task marks stays in the child.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Iterator, Mapping, Optional

BELL = "in_app"
CHANNEL = "channel"

# A place a notice lands: the destination, and the person (a bell row) or the connection (a named channel).
Target = tuple[str, Optional[str]]

# None outside a block: a notice raised on its own is never skipped.
_TOLD: ContextVar[Optional[frozenset[Target]]] = ContextVar("notification_told", default=None)


def target_of(pref: Mapping[str, Any], destination: Optional[str], user_id: Optional[int]) -> Target:
    """Where this preference row delivers. ``user_id`` is the notice's person, for a row that names none."""
    if destination == BELL:
        person = pref.get("user_id", user_id)
        return BELL, None if person is None else str(person)
    if destination == CHANNEL:
        return CHANNEL, str(pref.get("channel_connection_id"))
    return destination or "", None


@contextmanager
def one_notice_each(told: frozenset[Target] = frozenset()) -> Iterator[None]:
    """Inside the block, a destination takes one notice; the later ones skip it. ``told`` names the
    destinations a notice sent before the block already reached (``told_so_far`` of that one's block)."""
    token = _TOLD.set((_TOLD.get() or frozenset()) | told)
    try:
        yield
    finally:
        _TOLD.reset(token)


def already_told(target: Target) -> bool:
    """True inside a block, once a notice reached ``target``."""
    return target in (_TOLD.get() or frozenset())


def mark_told(target: Target) -> None:
    """A notice reached ``target``. Nothing to remember outside a block."""
    told = _TOLD.get()
    if told is not None:
        _TOLD.set(told | {target})


def told_so_far() -> frozenset[Target]:
    """What the block's notices have reached; read it before the block ends."""
    return _TOLD.get() or frozenset()


def bell_row_lost() -> None:
    """The transaction that held the bell's row was rolled back: the bell has said nothing, so the next notice may.
    What went to a channel or a webhook was sent, and stays told."""
    told = _TOLD.get()
    if told is not None:
        _TOLD.set(frozenset(target for target in told if target[0] != BELL))


async def report_then_notify(report: Awaitable[Any], notify: Callable[[], Awaitable[Any]], *,
                             silent: bool = False) -> None:
    """File a finished tick's report, then say the tick finished (``silent``: say nothing), as one notice.

    The report goes first, so the notice that stays in the bell is the one that opens the report.
    """
    with one_notice_each():
        await report
        if not silent:
            await notify()


__all__ = ["Target", "already_told", "bell_row_lost", "mark_told", "one_notice_each", "report_then_notify", "target_of",
           "told_so_far"]
