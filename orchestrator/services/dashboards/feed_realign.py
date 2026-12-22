"""PRD-300: the timers bring a dashboard's feed rows back in line with its shown version, in the order a save locks.

A claim (``feed_claims.claim_due``, ``telemetry.ticker.claim_due_telemetry``) finds rows whose feed is gone from
the shown version or whose definition changed. It commits its claim first, so it holds no feed row, and then each
such dashboard is realigned here in a transaction of its own, taking its locks in the one order every writer of a
dashboard's rows uses:

1. the dashboard's row (a save, a refresh and an approval take it first; the timers do not need it);
2. the dashboard's live ``page_documents`` rows (``store.locked_live_rows``);
3. its ``dashboard_feed_values`` rows, ordered by ``feed_key`` (``feed_rows.rows_of(..., for_update=True)``);
   across dashboards, by ``(dashboard_id, feed_key)``.

The shown version is read again under the page lock, so a save that committed meanwhile is the one followed. A
timer that held feed rows while it waited for the others of the same dashboard could wait on a save that held
those and waited on the timer's; locking in this order, nobody waits on a lock while holding a later one.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Iterable, Tuple

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from services.dashboards.access import dashboard_key
from services.dashboards.feed_rows import follow_shown
from services.dashboards.shown import checked_only, feeds_by_key
from services.page_documents import store

logger = logging.getLogger(__name__)

DashboardRef = Tuple[Any, Any]  # (workspace_id, dashboard_id)


def realign(db: Session, workspace_id: Any, dashboard_id: Any, now: datetime) -> None:
    """Lock the dashboard's live page rows, then its feed rows, and bring the feed rows in line with the shown
    version read under that lock (``feed_rows.follow_shown``; a stored feed that no longer passes its check keeps
    its row); commit."""
    shown = store.locked_live_rows(db, dashboard_key(workspace_id, dashboard_id)).shown
    feeds = feeds_by_key(shown.document if shown is not None else None)
    refused = [key for key, feed in feeds.items() if isinstance(feed, str)]
    follow_shown(db, workspace_id, dashboard_id, checked_only(feeds), now, keep=refused)
    db.commit()


def realign_all(db: Session, dashboards: Iterable[DashboardRef], now: datetime) -> Tuple[DashboardRef, ...]:
    """``realign`` each dashboard, one transaction each, in ``dashboard_id`` order. One that fails is logged and
    rolled back and the others go on; answers the ones that failed (their rows are looked at again at the next
    claim that finds them)."""
    failed = []
    for workspace_id, dashboard_id in sorted(set(dashboards), key=lambda ref: str(ref[1])):
        try:
            realign(db, workspace_id, dashboard_id, now)
        except SQLAlchemyError:
            logger.exception("[dashboards] could not bring the feed rows of dashboard %s in line", dashboard_id)
            db.rollback()
            failed.append((workspace_id, dashboard_id))
    return tuple(failed)


__all__ = ["DashboardRef", "realign", "realign_all"]
