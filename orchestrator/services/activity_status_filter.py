"""The run feed narrowed to one status (``GET /api/activity/feed?status=``), read in each query (PRD-315 3.1).

The feed used to read the newest rows of each kind and drop those of another status afterwards, so a failure older
than the newest page of its kind was never listed, while the Errors card counted it. Each kind now asks the database
for the wanted status, and says here which of its own statuses the feed shows under which name.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

from core.models.core import RecipeExecution

RUNNING, PENDING, COMPLETED, FAILED = "running", "pending", "completed", "failed"
FAILED_ONLY = frozenset({FAILED})

# The words a person filters by, and the feed's own statuses under each. A feed status is also taken as it is.
_ASKED: Mapping[str, FrozenSet[str]] = {
    "working": frozenset({RUNNING, PENDING}),
    "done": frozenset({COMPLETED}),
    "attention": FAILED_ONLY,
    "upcoming": frozenset({"scheduled", "paused"}),
}

# The tickets the feed lists, by the status each shows as. One in Inbox or Assigned is queued: nobody has touched it.
TICKET_STATUS: Mapping[str, str] = {
    "in_progress": RUNNING, "review": PENDING, "done": COMPLETED, "blocked": FAILED, "failed": FAILED,
}

Wanted = Optional[FrozenSet[str]]


def wanted_statuses(status: Optional[str]) -> Wanted:
    """The feed statuses ``status`` asks for; None for every one."""
    return _ASKED.get(status, frozenset({status})) if status else None


def takes(wanted: Wanted, status: str) -> bool:
    """Whether an item shown as ``status`` is asked for."""
    return wanted is None or status in wanted


def routine_params(wanted: Wanted) -> Dict[str, bool]:
    """The routines query's ``:succeeded`` and ``:not_succeeded``: a run that did not succeed shows as failed."""
    return {"succeeded": takes(wanted, COMPLETED), "not_succeeded": takes(wanted, FAILED)}


def run_filter(wanted: Wanted) -> Tuple[Any, ...]:
    """The Playbook runs asked for; a run shows its own status."""
    return () if wanted is None else (RecipeExecution.status.in_(sorted(wanted)),)


def ticket_statuses(wanted: Wanted) -> Tuple[str, ...]:
    """The board statuses of the tickets asked for."""
    return tuple(status for status, shown in TICKET_STATUS.items() if takes(wanted, shown))


__all__ = ["COMPLETED", "FAILED", "FAILED_ONLY", "TICKET_STATUS", "Wanted", "routine_params", "run_filter", "takes",
           "ticket_statuses", "wanted_statuses"]
