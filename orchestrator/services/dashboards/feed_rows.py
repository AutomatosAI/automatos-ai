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

Locks. Every writer of a dashboard takes its locks in one order (``feed_realign`` says why): the dashboard's row
(``access.dashboard_row``: a save, a restore, an approval, a refresh, a delete and the timers' realignment), then
its ``page_documents`` rows, then its feed rows ordered by ``feed_key`` (``rows_of(..., for_update=True)``), and
the feed rows of several dashboards in one query ordered by ``(dashboard_id, feed_key)`` (``locked_rows``: a pause,
a datasource's purge). A writer may leave a step out, never take one after a later one. A claim locks feed rows
only with ``SKIP LOCKED``, so it waits on nobody, and a settle locks one feed row. The order of feed rows is
Postgres's own, never one sorted in Python, whose order of text may differ from the database's.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from sqlalchemy import tuple_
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


def rows_of(
    db: Session, workspace_id: Any, dashboard_id: Any, *, for_update: bool = False
) -> Dict[str, DashboardFeedValue]:
    """The dashboard's feed rows in its workspace, by feed key."""
    query = (
        db.query(DashboardFeedValue)
        .filter(
            DashboardFeedValue.workspace_id == workspace_id,
            DashboardFeedValue.dashboard_id == dashboard_id,
        )
        .order_by(DashboardFeedValue.feed_key)
    )
    if for_update:
        query = query.with_for_update()
    return {row.feed_key: row for row in query.all()}


def reset(
    row: DashboardFeedValue,
    digest: str,
    now: datetime,
    *,
    feed_kind: Optional[str] = None,
    has_alert_rule: Optional[bool] = None,
) -> None:
    """Start the row again for a changed definition: pending, no data, due at once (the row is the caller's)."""
    row.definition_digest = digest
    if feed_kind is not None:
        row.feed_kind = feed_kind
    if has_alert_rule is not None:
        row.has_alert_rule = has_alert_rule
    row.status = STATUS_PENDING
    row.data = None
    row.error = None
    row.fetched_at = None
    row.duration_ms = None
    row.tried_at = None
    row.failures = 0
    row.next_run_at = now
    row.alert_status = None
    row.alert_pending_since = None
    row.alert_active_fired_at = None
    row.alert_cooldown_until = None
    row.alert_clean_ticks = 0
    row.alert_active_task_id = None
    row.alert_active_room_id = None


def new_row(workspace_id: Any, dashboard_id: Any, feed: Feed, now: datetime) -> DashboardFeedValue:
    """A new row for a scheduled (tool or datasource) feed: pending, no data, due at once."""
    return DashboardFeedValue(dashboard_id=dashboard_id, feed_key=feed.key, workspace_id=workspace_id,
                              feed_kind=feed.kind, has_alert_rule=bool(feed.alert),
                              definition_digest=feed.digest, status=STATUS_PENDING, data=None, error=None,
                              fetched_at=None, duration_ms=None, tried_at=None, failures=0,
                              next_run_at=now)


def _sync_feed_row(
    db: Session,
    workspace_id: Any,
    dashboard_id: Any,
    feed: Feed,
    row: Optional[DashboardFeedValue],
    moment: datetime,
) -> bool:
    """Create, reset, or update alert metadata for one feed row; True when the row should run next tick."""
    from services.dashboards.telemetry.threshold_alerts import resolve_firing_alert_row

    if row is None:
        db.add(new_row(workspace_id, dashboard_id, feed, moment))
        return True
    if row.definition_digest != feed.digest or row.feed_kind != feed.kind:
        resolve_firing_alert_row(db, row, moment, reason="Feed definition or alert rule updated.")
        reset(row, feed.digest, moment, feed_kind=feed.kind, has_alert_rule=bool(feed.alert))
        return True
    if bool(row.has_alert_rule) != bool(feed.alert):
        if not feed.alert:
            resolve_firing_alert_row(db, row, moment, reason="Alert rule removed from feed.")
        row.has_alert_rule = bool(feed.alert)
    return False


def locked_rows(db: Session, workspace_id: Any,
                pairs: Iterable[Tuple[Any, str]]) -> Dict[Tuple[str, str], DashboardFeedValue]:
    """The workspace's feed rows of ``pairs`` (``(dashboard_id, feed_key)``), locked in one query in
    ``(dashboard_id, feed_key)`` order (module docstring), by ``(dashboard id as text, feed_key)``."""
    wanted = {(str(dashboard_id), str(key)) for dashboard_id, key in pairs}
    if not wanted:
        return {}
    rows = (db.query(DashboardFeedValue)
            .filter(DashboardFeedValue.workspace_id == workspace_id,
                    tuple_(DashboardFeedValue.dashboard_id, DashboardFeedValue.feed_key).in_(
                        [(uuid.UUID(dashboard_id), key) for dashboard_id, key in wanted]))
            .order_by(DashboardFeedValue.dashboard_id, DashboardFeedValue.feed_key)
            .with_for_update()
            .all())
    return {(str(row.dashboard_id), row.feed_key): row for row in rows}


def follow_shown(db: Session, workspace_id: Any, dashboard_id: Any, feeds: Sequence[Feed],
                 now: Optional[datetime] = None, keep: Iterable[str] = ()) -> Tuple[str, ...]:
    """Bring the dashboard's rows in line with the shown version's ``feeds`` (module docstring). The rows of
    ``keep`` stay as they are (the timer's feeds whose stored definition no longer passes its check). Answers the
    keys whose rows were made or reset, so they run at the next tick."""
    from services.dashboards.telemetry.threshold_alerts import resolve_firing_alert_row

    moment = now or utc_now()
    wanted = scheduled_feeds_of(feeds)
    kept = frozenset(keep)
    rows = rows_of(db, workspace_id, dashboard_id, for_update=True)
    for key, row in rows.items():
        if key not in wanted and key not in kept:
            resolve_firing_alert_row(db, row, moment, reason="Feed removed from dashboard.")
            db.delete(row)
    started = [
        key for key, feed in wanted.items()
        if _sync_feed_row(db, workspace_id, dashboard_id, feed, rows.get(key), moment)
    ]
    db.flush()
    return tuple(started)


__all__ = [
    "SCHEDULED_KINDS", "STATUS_PENDING", "follow_shown", "locked_rows", "new_row", "reset",
    "rows_of", "scheduled_feeds_of", "tool_feeds_of", "utc_now",
]
