"""PRD-308 §5.3 (D3): dedicated single-owner fast telemetry ticker (5s tick).

Claims ONLY ``dashboard_feed_values`` rows where:
* ``feed_kind == 'datasource'`` (disjoint from ``DashboardFeedsScheduler``'s ``'tool'`` rows),
* ``next_run_at <= now``, AND
* ``has_alert_rule = True`` OR ``dashboard_id IN active_viewer_dashboard_ids`` (viewer-gated so
  idle dashboards with no alert rules trigger 0 upstream TSDB/log queries).

Each claimed feed executes once via ``run_datasource_feed``, settles into ``dashboard_feed_values``,
builds an A2UI 1.0 ``updateDataModel`` message for ``/feeds``, and broadcasts it to
``DashboardStreamHub`` for 1-to-N tab fan-out.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from uuid import UUID

from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

from config import config
from core.models.dashboards import DashboardFeedValue
from core.models.workspaces import Workspace
from services.a2ui_pages.catalogue import FEEDS_ROOT
from services.a2ui_pages.document import dashboard_surface_id, data_model_update
from services.dashboards.feed_claims import Claimed, by_workspace, settle
from services.dashboards.feed_rows import follow_shown, utc_now
from services.dashboards.feed_run import DbWork, FeedOutcome
from services.dashboards.feed_states import datasource_sources, tool_state
from services.dashboards.feeds.definition import EVERY_DEFAULT_SECONDS, KIND_DATASOURCE, Feed
from services.dashboards.shown import checked_only, feeds_by_key, shown_documents
from services.dashboards.telemetry.runner import run_datasource_feed
from services.dashboards.telemetry.stream_hub import DashboardStreamHub, get_dashboard_stream_hub

logger = logging.getLogger(__name__)

TELEMETRY_FEEDS_PER_TICK = 25
TELEMETRY_FEEDS_PER_WORKSPACE_PER_TICK = 10
FEEDS_PATH = "/" + FEEDS_ROOT


def _due_telemetry_rows(
    db: Session,
    now: datetime,
    active_dashboards: Set[UUID],
    limit: int,
) -> List[DashboardFeedValue]:
    """Claimable due datasource rows: viewer-active or carrying an alert rule, SKIP LOCKED."""
    oldest_first = (
        DashboardFeedValue.next_run_at,
        DashboardFeedValue.dashboard_id,
        DashboardFeedValue.feed_key,
    )
    visibility_gate = (
        or_(DashboardFeedValue.has_alert_rule.is_(True), DashboardFeedValue.dashboard_id.in_(active_dashboards))
        if active_dashboards
        else DashboardFeedValue.has_alert_rule.is_(True)
    )
    due = (
        DashboardFeedValue.feed_kind == KIND_DATASOURCE,
        DashboardFeedValue.next_run_at.isnot(None),
        DashboardFeedValue.next_run_at <= now,
        visibility_gate,
    )
    ranked = (
        db.query(
            DashboardFeedValue.dashboard_id,
            DashboardFeedValue.feed_key,
            func.row_number()
            .over(partition_by=DashboardFeedValue.workspace_id, order_by=oldest_first)
            .label("place"),
        )
        .join(Workspace, Workspace.id == DashboardFeedValue.workspace_id)
        .filter(*due, Workspace.paused_at.is_(None), Workspace.deleted_at.is_(None))
        .subquery()
    )
    return (
        db.query(DashboardFeedValue)
        .join(
            ranked,
            and_(
                DashboardFeedValue.dashboard_id == ranked.c.dashboard_id,
                DashboardFeedValue.feed_key == ranked.c.feed_key,
            ),
        )
        .filter(*due, ranked.c.place <= TELEMETRY_FEEDS_PER_WORKSPACE_PER_TICK)
        .order_by(*oldest_first)
        .limit(limit)
        .with_for_update(skip_locked=True, of=DashboardFeedValue)
        .all()
    )


def claim_due_telemetry(
    db: Session,
    now: datetime,
    active_dashboards: Iterable[UUID],
    limit: int = TELEMETRY_FEEDS_PER_TICK,
) -> Tuple[Claimed, ...]:
    """Claim due datasource feeds for viewer-active or alerting dashboards, and commit."""
    active_set = set(active_dashboards)
    rows = _due_telemetry_rows(db, now, active_set, limit)
    if not rows:
        return ()
    documents = shown_documents(db, {row.dashboard_id for row in rows})
    shown_feeds = {key: feeds_by_key(doc) for key, doc in documents.items()}
    claimed: List[Claimed] = []
    out_of_line: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    for row in rows:
        feeds = shown_feeds.get((row.workspace_id, str(row.dashboard_id)), {})
        feed = feeds.get(row.feed_key)
        if isinstance(feed, str):
            row.next_run_at = now + timedelta(seconds=EVERY_DEFAULT_SECONDS)
            continue
        if feed is None or feed.kind != KIND_DATASOURCE or feed.digest != row.definition_digest:
            out_of_line[(row.workspace_id, row.dashboard_id)] = feeds
            continue
        row.next_run_at = now + timedelta(seconds=int(feed.every))
        claimed.append(Claimed(dashboard_id=row.dashboard_id, workspace_id=row.workspace_id, feed=feed))
    db.flush()
    for (workspace_id, dashboard_id), feeds in out_of_line.items():
        refused = [k for k, f in feeds.items() if isinstance(f, str)]
        follow_shown(db, workspace_id, dashboard_id, checked_only(feeds), now, keep=refused)
    db.commit()
    return by_workspace(claimed)


def _build_feed_updates(
    db: Session, workspace_id: Any, dashboard_id: Any, feeds: Sequence[Feed], now: datetime
) -> List[Dict[str, Any]]:
    """Build per-feed A2UI 1.0 ``updateDataModel`` patches at ``/feeds/<key>`` (never clobbers sibling feeds)."""
    rows_q = (
        db.query(DashboardFeedValue)
        .filter(
            DashboardFeedValue.workspace_id == workspace_id,
            DashboardFeedValue.dashboard_id == dashboard_id,
            DashboardFeedValue.feed_kind == KIND_DATASOURCE,
        )
        .all()
    )
    by_key = {r.feed_key: r for r in rows_q}
    sources = datasource_sources(db, workspace_id, feeds)
    surface_id = dashboard_surface_id(dashboard_id)
    messages: List[Dict[str, Any]] = []
    for feed in feeds:
        if feed.kind == KIND_DATASOURCE and feed.key in sources:
            state = tool_state(by_key.get(feed.key), feed, sources[feed.key], now)
            messages.append(data_model_update(surface_id, f"{FEEDS_PATH}/{feed.key}", state))
    return messages


def _default_db_work(work: Callable[..., Any], *args: Any) -> Any:
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return work(db, *args)
    finally:
        db.close()


async def _own_session_work(work: Callable[..., Any], *args: Any) -> Any:
    return await asyncio.to_thread(_default_db_work, work, *args)


async def run_telemetry_tick(
    *,
    db_work: Optional[DbWork] = None,
    hub: Optional[DashboardStreamHub] = None,
    now: Optional[datetime] = None,
    active_dashboards: Optional[Iterable[UUID]] = None,
    runner: Callable[..., Any] = run_datasource_feed,
) -> int:
    """Run one fast telemetry tick: claim due feeds, query once, settle, and broadcast SSE frames."""
    if not (config.DASHBOARDS_ENABLED and config.DASHBOARD_TELEMETRY_ENABLED):
        return 0
    work = db_work or _own_session_work
    stream_hub = hub or get_dashboard_stream_hub()
    moment = now or utc_now()
    active = set(active_dashboards) if active_dashboards is not None else stream_hub.active_viewer_dashboard_ids()
    claimed = await work(claim_due_telemetry, moment, active)
    if not claimed:
        return 0
    touched_by_dash: Dict[Tuple[Any, Any], List[Feed]] = {}
    for item in claimed:
        outcome: FeedOutcome = await runner(item.feed, item.workspace_id, db_work=work, now=moment)
        await work(settle, item, outcome, moment)
        touched_by_dash.setdefault((item.workspace_id, item.dashboard_id), []).append(item.feed)
    for (ws_id, dash_id), feeds in touched_by_dash.items():
        update_msgs = await work(_build_feed_updates, ws_id, dash_id, feeds, moment)
        for update_msg in update_msgs:
            await stream_hub.publish(ws_id, dash_id, update_msg)
    return len(claimed)


class DashboardTelemetryScheduler:
    """Async background loop driving ``run_telemetry_tick`` every ``DASHBOARD_TELEMETRY_TICK_SECONDS``."""

    def __init__(self) -> None:
        self._stop_event: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task[None]] = None

    def start(self) -> None:
        if not (config.DASHBOARDS_ENABLED and config.DASHBOARD_TELEMETRY_ENABLED):
            return
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="dashboard-telemetry-ticker")
        logger.info(
            "DashboardTelemetryScheduler started (tick=%ss)",
            config.DASHBOARD_TELEMETRY_TICK_SECONDS,
        )

    async def _loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await run_telemetry_tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — never kill the ticker loop on transient error
                logger.exception("DashboardTelemetryScheduler tick failed")
            interval = max(1, int(config.DASHBOARD_TELEMETRY_TICK_SECONDS))
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.wait({self._task}, timeout=3.0)
        self._task = None
        await get_dashboard_stream_hub().shutdown_all()


_SCHEDULER: Optional[DashboardTelemetryScheduler] = None


def get_dashboard_telemetry_scheduler() -> DashboardTelemetryScheduler:
    global _SCHEDULER
    if _SCHEDULER is None:
        _SCHEDULER = DashboardTelemetryScheduler()
    return _SCHEDULER


__all__ = [
    "TELEMETRY_FEEDS_PER_TICK", "TELEMETRY_FEEDS_PER_WORKSPACE_PER_TICK",
    "DashboardTelemetryScheduler", "claim_due_telemetry",
    "get_dashboard_telemetry_scheduler", "run_telemetry_tick",
]
