"""PRD-313 §4.5: the two jobs that may change ``audit_logs``, and how each one says so.

A row is written once. Only an erasure (GDPR) may empty a part of one or delete a workspace's, and only
retention may delete one that is past its time. Each says which it is for its own transaction.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import text
from sqlalchemy.orm import Session

ERASURE, RETENTION = "erasure", "retention"
SETTING = "automatos.audit_maintenance"
_SAY = text("SELECT set_config(:setting, :purpose, true)")


@contextmanager
def maintenance(db: Session, purpose: str) -> Iterator[None]:
    """Everything ``db`` does inside is ``purpose``. It ends with the block, and with the transaction."""
    if purpose not in (ERASURE, RETENTION):
        raise ValueError(f"audit_logs may be changed for {ERASURE} or {RETENTION}, not for {purpose!r}")
    db.execute(_SAY, {"setting": SETTING, "purpose": purpose})
    yield
    db.execute(_SAY, {"setting": SETTING, "purpose": ""})  # after an error the rollback does this


__all__ = ["ERASURE", "RETENTION", "SETTING", "maintenance"]
