"""PRD-300 §5.7 (US-111): the rows of ``dashboard_feed_values`` follow a dashboard's SHOWN version.

One row for each TOOL feed of the shown version, and nothing else. ``follow_shown`` brings a dashboard's rows in
line with a version's feeds, in the caller's transaction:

* a tool feed with no row gets one: status ``pending``, no data, due at once;
* a tool feed whose ``digest`` differs from its row's (its definition changed) is reset: ``pending``, no data, no
  error, never fetched, failures 0, due at once, so a tile never shows the old definition's figure;
* a row whose feed is gone (or is no longer a tool feed) is deleted.

It is called wherever a version becomes shown (``versions.store_version`` when the save does not wait, and
``versions._approve``), and by the timer for a row whose digest no longer matches. A version that waits never
has rows, so its feeds never run. A deleted dashboard's rows go with it (``records.delete_dashboard``, and the
foreign key's ON DELETE CASCADE). Nothing here commits.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.models.dashboards import DashboardFeedValue
from services.dashboards.feeds.definition import KIND_DATASOURCE, KIND_TOOL, Feed

STATUS_PENDING = "pending"
SCHEDULED_KINDS = (KIND_TOOL, KIND_DATASOURCE)


def utc_now() -> datetime:
    """The time now, in UTC."""
    return datetime.now(timezone.utc)


def tool_feeds_of(feeds: Sequence[Feed]) -> Dict[str, Feed]:
    """The tool feeds among ``feeds``, by key."""
    return {feed.key: feed for feed in feeds if feed.kind == KIND_TOOL}


def scheduled_feeds_of(feeds: Sequence[Feed]) -> Dict[str, Feed]:
    """The scheduled (tool and datasource) feeds among ``feeds``, by key."""
    return {feed.key: feed for feed in feeds if feed.kind in SCHEDULED_KINDS}


def rows_of(db: Session, workspace_id: Any, dashboard_id: Any) -> Dict[str, DashboardFeedValue]:
    """The dashboard's feed rows in its workspace, by feed key."""
    rows = (db.query(DashboardFeedValue)
            .filter(DashboardFeedValue.workspace_id == workspace_id,
                    DashboardFeedValue.dashboard_id == dashboard_id)
            .all())
    return {row.feed_key: row for row in rows}


def reset(row: DashboardFeedValue, digest: str, now: datetime, *, feed_kind: Optional[str] = None) -> None:
    """Start the row again for a changed definition: pending, no data, due at once (the row is the caller's)."""
    row.definition_digest = digest
    if feed_kind is not None:
        row.feed_kind = feed_kind
    row.status = STATUS_PENDING
    row.data = None
    row.error = None
    row.fetched_at = None
    row.duration_ms = None
    row.tried_at = None
    row.failures = 0
    row.next_run_at = now


def new_row(workspace_id: Any, dashboard_id: Any, feed: Feed, now: datetime) -> DashboardFeedValue:
    """A new row for a scheduled (tool or datasource) feed: pending, no data, due at once."""
    return DashboardFeedValue(dashboard_id=dashboard_id, feed_key=feed.key, workspace_id=workspace_id,
                              feed_kind=feed.kind, has_alert_rule=False,
                              definition_digest=feed.digest, status=STATUS_PENDING, data=None, error=None,
                              fetched_at=None, duration_ms=None, tried_at=None, failures=0,
                              next_run_at=now)


def follow_shown(db: Session, workspace_id: Any, dashboard_id: Any, feeds: Sequence[Feed],
                 now: Optional[datetime] = None, keep: Iterable[str] = ()) -> Tuple[str, ...]:
    """Bring the dashboard's rows in line with the shown version's ``feeds`` (module docstring). The rows of
    ``keep`` stay as they are (the timer's feeds whose stored definition no longer passes its check). Answers the
    keys whose rows were made or reset, so they run at the next tick."""
    moment = now or utc_now()
    wanted = scheduled_feeds_of(feeds)
    kept = frozenset(keep)
    rows = rows_of(db, workspace_id, dashboard_id)
    for key, row in rows.items():
        if key not in wanted and key not in kept:
            db.delete(row)
    started = []
    for key, feed in wanted.items():
        row = rows.get(key)
        if row is None:
            db.add(new_row(workspace_id, dashboard_id, feed, moment))
            started.append(key)
        elif row.definition_digest != feed.digest or row.feed_kind != feed.kind:
            reset(row, feed.digest, moment, feed_kind=feed.kind)
            started.append(key)
    db.flush()
    return tuple(started)


__all__ = [
    "SCHEDULED_KINDS", "STATUS_PENDING", "follow_shown", "new_row", "reset",
    "rows_of", "scheduled_feeds_of", "tool_feeds_of", "utc_now",
]
