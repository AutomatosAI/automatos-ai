"""PRD-288 §11.3 — the one clock every record time is taken from.

A record's ``created_at`` and ``updated_at``, ``workspace_modules.records_exported_at`` and the cut-offs of
``keep_days`` and ``remove_after_days`` all come from ``now()``, Python's clock in UTC, and never from the
database's ``now()``, which stands still for a whole transaction: so a record changed after an export has a later
``updated_at`` than the export's stamp, and rows made in one transaction keep their order. The columns keep their
server defaults; the store always sets the values itself.
"""
from __future__ import annotations

from datetime import datetime, timezone


def now() -> datetime:
    """The moment, in UTC, from Python's clock."""
    return datetime.now(timezone.utc)


__all__ = ["now"]
