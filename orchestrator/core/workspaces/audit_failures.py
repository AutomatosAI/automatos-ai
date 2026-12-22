"""PRD-313 US-101: audit rows that could not be written are counted, and the count is recorded.

A row written after the fact (``AuditService.log``) must not stop what already happened. Its failure
is logged, counted here, and written to the workspace's own log as one ``audit:write_failed`` row with
the next row that succeeds. The gap then shows in the log itself, for every worker, and Governance
counts it. What a worker holds when it stops is lost from the count, but not from the server log. A row
of no workspace (a receipt for one that was erased) has no log to show a gap in: the server log alone says so.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

WRITE_FAILED = "audit:write_failed"
# Workspaces a worker remembers failures for. A broken caller must not fill the memory.
MAX_WORKSPACES = 1000
MAX_ACTIONS = 20
ACTION_LENGTH = 100  # audit_logs.action

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Failures:
    """How many rows of one workspace were lost since the last one written, and which actions."""

    count: int
    first_at: datetime
    last_at: datetime
    actions: Tuple[str, ...]

    def details(self) -> dict:
        """The ``audit:write_failed`` row's details."""
        return {"rows_lost": self.count, "first_at": self.first_at.isoformat(),
                "last_at": self.last_at.isoformat(), "actions": list(self.actions)}


_lock = threading.Lock()
_pending: Dict[Optional[str], Failures] = {}


def _merged(old: Optional[Failures], new: Failures) -> Failures:
    if old is None:
        return new
    actions = tuple(sorted({*old.actions, *new.actions}))[:MAX_ACTIONS]
    return Failures(old.count + new.count, min(old.first_at, new.first_at), max(old.last_at, new.last_at), actions)


def restore(workspace_id: Optional[str], failures: Failures) -> None:
    """Hold ``failures`` for the workspace, on top of any it already has."""
    with _lock:
        if workspace_id in _pending or len(_pending) < MAX_WORKSPACES:
            _pending[workspace_id] = _merged(_pending.get(workspace_id), failures)
            return
    logger.error("[audit] %d lost rows are not counted: failures are already held for %d workspaces",
                 failures.count, MAX_WORKSPACES)


def note(workspace_id: Optional[str], action: str) -> None:
    """Count one row of ``workspace_id`` that could not be written."""
    now = datetime.now(timezone.utc)
    restore(workspace_id, Failures(1, now, now, (action[:ACTION_LENGTH],)))


def take(workspace_id: Optional[str]) -> Optional[Failures]:
    """The workspace's failures, no longer held here; None when it has none."""
    with _lock:
        return _pending.pop(workspace_id, None)


def held(workspace_id: Optional[str]) -> int:
    """How many lost rows of the workspace this worker has not recorded yet."""
    with _lock:
        failures = _pending.get(workspace_id)
    return failures.count if failures else 0


__all__ = ["Failures", "MAX_WORKSPACES", "WRITE_FAILED", "held", "note", "restore", "take"]
