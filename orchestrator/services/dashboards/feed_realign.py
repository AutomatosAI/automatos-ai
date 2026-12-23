"""PRD-300: the timers bring a dashboard's feed rows back in line with its shown version, in the order a save locks.

A claim (``feed_claims.claim_due``, ``telemetry.ticker.claim_due_telemetry``) finds rows whose feed is gone from
the shown version or whose definition changed. It commits its claim first, so it holds no feed row, and then each
such dashboard is realigned here in a transaction of its own, taking its locks in the one order every writer of a
dashboard's rows uses:

1. the dashboard's row, ``FOR NO KEY UPDATE`` (``access.dashboard_row``, as ``access.dashboard_to_change`` takes
   it for a save, a restore, an approval, a refresh and a delete);
2. the dashboard's ``page_documents`` rows (``store.locked_live_rows``; a delete locks every version);
3. its ``dashboard_feed_values`` rows, ordered by ``feed_key`` (``feed_rows.rows_of(..., for_update=True)``);
   across dashboards, by ``(dashboard_id, feed_key)`` (``feed_rows.locked_rows``).

A writer may leave a step out (a refresh takes no page row, a pause and a purge take only feed rows), never take
them in another order. The realignment waits on the dashboard's row first, in the queue every save of it joins, so
it reads the page rows only once a save in hand has committed: the shown version it then reads is the one that
save left. (Reading the page rows while a save held them would, once the save committed, find the old shown row
replaced and miss the new one, which the statement's snapshot does not hold, and so delete every feed row the save
had just made.) A dashboard gone meanwhile is left alone: its rows went with it. Locking in this order, nobody
waits on a lock while holding a later one.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Iterable, Tuple

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from services.dashboards.access import dashboard_key, dashboard_row
from services.dashboards.feed_rows import follow_shown
from services.dashboards.shown import checked_only, feeds_by_key
from services.page_documents import store

logger = logging.getLogger(__name__)

DashboardRef = Tuple[Any, Any]  # (workspace_id, dashboard_id)


def realign(db: Session, workspace_id: Any, dashboard_id: Any, now: datetime) -> None:
    """Lock the dashboard's row, then its live page rows, then its feed rows, and bring the feed rows in line with
    the shown version read under those locks (``feed_rows.follow_shown``; a stored feed that no longer passes its
    check keeps its row); commit. A dashboard that is gone is left alone."""
    if dashboard_row(db, workspace_id, dashboard_id, locked=True) is None:
        db.commit()
        return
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
