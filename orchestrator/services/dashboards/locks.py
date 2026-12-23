"""PRD-300 §5.7, §5.9: the per-workspace locks that keep a count and the write after it in step.

A limit read as a count and then written past is open to two requests at once: each counts before the other's row is
committed. So the code that counts first takes a transaction lock (``pg_advisory_xact_lock``) on the workspace, in
its own namespace, and the lock ends with the transaction that writes the row. A second request waits for it, then
counts the first one's row.

* ``TRIALS_LOCK_NAMESPACE``: the hourly limit of trial runs (``trial.admit_trial``).
* ``TOOL_FEEDS_LOCK_NAMESPACE``: the limit of tool feeds across a workspace's shown dashboards
  (``checks.check_tool_feed_limit``).
* ``OPENED_LOCK_NAMESPACE``: a person's "opened" row of a dashboard, at most one a day (``opened.note_opened``).
  That one is only tried (``try_hold``): a read never waits for it, and a read that does not get it writes no row,
  since the read holding it writes that person's row.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

TRIALS_LOCK_NAMESPACE = 0x64627472
TOOL_FEEDS_LOCK_NAMESPACE = 0x64627466
OPENED_LOCK_NAMESPACE = 0x64626f70

_WORKSPACE_LOCK = text("SELECT pg_advisory_xact_lock(:namespace, hashtext(:workspace_id))")
_TRY_LOCK = text("SELECT pg_try_advisory_xact_lock(:namespace, hashtext(:key))")


def hold_workspace(db: Session, namespace: int, workspace_id: Any) -> None:
    """Wait for, then hold until this transaction ends, the lock of ``namespace`` on ``workspace_id``."""
    db.execute(_WORKSPACE_LOCK, {"namespace": namespace, "workspace_id": str(workspace_id)})


def try_hold(db: Session, namespace: int, key: str) -> bool:
    """Hold, until this transaction ends, the lock of ``namespace`` on ``key`` if no other transaction holds it;
    never wait. True when it is held."""
    return bool(db.execute(_TRY_LOCK, {"namespace": namespace, "key": key}).scalar())


__all__ = ["OPENED_LOCK_NAMESPACE", "TOOL_FEEDS_LOCK_NAMESPACE", "TRIALS_LOCK_NAMESPACE", "hold_workspace", "try_hold"]
