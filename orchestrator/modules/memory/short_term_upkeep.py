"""Upkeep of the short-term memory rows (``memory_short_term``): what a recall marks, and the hourly decay.

Each is one statement over the rows it concerns, in the caller's session: no row's text is read, and the
database does the sums, so the cost does not grow with what the rows hold.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Sequence

from sqlalchemy import DateTime, Float, cast, extract, func, literal
from sqlalchemy.orm import Session

from modules.memory.models import MemoryShortTerm

SECONDS_PER_HOUR = 3600.0
# A recall keeps a row alive longer, up to this many of them.
MOST_RECALLS_COUNTED = 10
# exp() of anything lower is too small for a double, which Postgres refuses.
LOWEST_EXPONENT = -700.0


def mark_recalled(db: Session, workspace_id: Any, row_ids: Sequence[str], now: datetime) -> None:
    """Count one more recall on each of these rows of the workspace."""
    db.query(MemoryShortTerm).filter(
        MemoryShortTerm.workspace_id == workspace_id, MemoryShortTerm.id.in_(list(row_ids)),
    ).update({
        MemoryShortTerm.access_count: func.coalesce(MemoryShortTerm.access_count, 0) + 1,
        MemoryShortTerm.last_accessed_at: now,
    }, synchronize_session=False)


def _retention(rate: float, now: datetime) -> Any:
    """What is left of a row at ``now`` (Ebbinghaus):
    ``exp(-rate * hours) * (1 + 0.5 * importance + 0.1 * min(recalls, 10))``."""
    age = extract("epoch", literal(now, DateTime(timezone=True)) - MemoryShortTerm.created_at)
    hours = func.greatest(cast(age, Float) / SECONDS_PER_HOUR, 0.0, type_=Float)
    recalls = func.least(func.coalesce(MemoryShortTerm.access_count, 0), MOST_RECALLS_COUNTED, type_=Float)
    weight = 1.0 + 0.5 * func.coalesce(MemoryShortTerm.importance, 0.0, type_=Float) + 0.1 * recalls
    return func.exp(func.greatest(-rate * hours, LOWEST_EXPONENT, type_=Float), type_=Float) * weight


def decay(db: Session, workspace_id: Any, *, rate: float, archive_threshold: float,
          now: datetime) -> Dict[str, int]:
    """Score every live row of the workspace, and archive (never delete) those below the threshold.

    Returns ``{"decayed": rows scored, "archived": rows archived}``."""
    live = db.query(MemoryShortTerm).filter(
        MemoryShortTerm.workspace_id == workspace_id,
        MemoryShortTerm.archived_at.is_(None),
        MemoryShortTerm.created_at.is_not(None),
    )
    decayed = live.update({MemoryShortTerm.decay_score: _retention(rate, now)}, synchronize_session=False)
    archived = live.filter(MemoryShortTerm.decay_score < archive_threshold).update(
        {MemoryShortTerm.archived_at: now}, synchronize_session=False)
    return {"decayed": decayed, "archived": archived}
