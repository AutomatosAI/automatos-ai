"""PRD-313 §4.5: the jobs that may change ``audit_logs``, and how each one says so.

A row is written once. Only an erasure (GDPR) may empty a part of one or delete a workspace's, and only
retention may delete one that is past its time. Sealing gives a row from before signing its digests, once. Each
says which it is for its own transaction.
"""
from __future__ import annotations

from contextlib import contextmanager, suppress
from typing import Iterator

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

ERASURE, RETENTION, SEALING = "erasure", "retention", "sealing"
SETTING = "automatos.audit_maintenance"
_SAY = text("SELECT set_config(:setting, :purpose, true)")


@contextmanager
def maintenance(db: Session, purpose: str) -> Iterator[None]:
    """Everything ``db`` does inside is ``purpose``. It ends with the block, even one that fails, and with the
    transaction: the next one on a pooled connection has no purpose."""
    if purpose not in (ERASURE, RETENTION, SEALING):
        raise ValueError(f"audit_logs may be changed for {ERASURE}, {RETENTION} or {SEALING}, not for {purpose!r}")
    before = db.execute(text("SELECT current_setting(:setting, true)"), {"setting": SETTING}).scalar() or ""
    db.execute(_SAY, {"setting": SETTING, "purpose": purpose})
    try:
        yield
    except BaseException:
        with suppress(SQLAlchemyError):  # a transaction that has failed takes no statement, and its end does this
            db.execute(_SAY, {"setting": SETTING, "purpose": before})
        raise
    db.execute(_SAY, {"setting": SETTING, "purpose": before})


__all__ = ["ERASURE", "RETENTION", "SEALING", "SETTING", "maintenance"]
