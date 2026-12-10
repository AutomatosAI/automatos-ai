"""PRD-300 §5.7, §5.9: the per-workspace locks that keep a count and the write after it in step.

A limit read as a count and then written past is open to two requests at once: each counts before the other's row is
committed. So the code that counts first takes a transaction lock (``pg_advisory_xact_lock``) on the workspace, in
its own namespace, and the lock ends with the transaction that writes the row. A second request waits for it, then
counts the first one's row.

* ``TRIALS_LOCK_NAMESPACE``: the hourly limit of trial runs (``trial.admit_trial``).
* ``TOOL_FEEDS_LOCK_NAMESPACE``: the limit of tool feeds across a workspace's shown dashboards
  (``checks.check_tool_feed_limit``).
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

TRIALS_LOCK_NAMESPACE = 0x64627472
TOOL_FEEDS_LOCK_NAMESPACE = 0x64627466

_WORKSPACE_LOCK = text("SELECT pg_advisory_xact_lock(:namespace, hashtext(:workspace_id))")


def hold_workspace(db: Session, namespace: int, workspace_id: Any) -> None:
    """Wait for, then hold until this transaction ends, the lock of ``namespace`` on ``workspace_id``."""
    db.execute(_WORKSPACE_LOCK, {"namespace": namespace, "workspace_id": str(workspace_id)})


__all__ = ["TOOL_FEEDS_LOCK_NAMESPACE", "TRIALS_LOCK_NAMESPACE", "hold_workspace"]
