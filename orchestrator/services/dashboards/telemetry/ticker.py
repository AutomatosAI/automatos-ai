"""PRD-308 §5.3 (D3): dedicated single-owner fast telemetry ticker (5s tick).

Claims ONLY ``dashboard_feed_values`` rows where:
* ``feed_kind == 'datasource'`` (disjoint from ``DashboardFeedsScheduler``'s ``'tool'`` rows),
* ``next_run_at <= now``, AND
* ``has_alert_rule = True`` OR ``dashboard_id IN active_viewer_dashboard_ids`` (viewer-gated so
  idle dashboards with no alert rules trigger 0 upstream TSDB/log queries).

Each claimed feed's ``next_run_at`` moves on at the claim by its interval, or by the longest a tick's runs can take
when that is longer (``telemetry_lease_seconds``), so no tick claims it again while it runs; a good run is then due
its interval after the claim, and a failed run backs off from there
(``feed_claims.schedule_after``: twice as long each time, at most ``BACKOFF_MAX_FACTOR`` intervals, never sooner than
a 429's ``Retry-After``), and is never stopped. A feed an alert rule watches waits at most a few of its intervals and
five minutes (``feed_claims.longest_wait_seconds``), so its rule is evaluated again soon after its source answers.
A row out of line with the shown version is not run: its dashboard is brought in line after the claim commits
(``feed_realign.realign_all``, in the lock order a save uses). Each claimed feed executes with
bounded concurrency and error isolation, snapshots the datasource
revision before outbound HTTP so deleted/disabled/modified datasources never have stale outcomes
written back, gives each run ``config.DASHBOARD_LIVE_FEED_DEADLINE_SECONDS`` (past it the run has failed with
``LIVE_TIMED_OUT``, so one slow Prometheus or Loki never stalls the other tiles and alerts), settles into
``dashboard_feed_values`` (an outcome the database refuses is stored as ``failed``
instead, through ``feed_scheduler.settle_failed``, and its tile is told), and broadcasts per-feed A2UI 1.0
``updateDataModel`` patches to ``DashboardStreamHub`` for 1-to-N tab fan-out, each feed's as soon as it settles.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from uuid import UUID

from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

from config import config
from core.models.dashboards import DashboardFeedValue, TelemetryDatasource
from core.models.workspaces import Workspace
from services.a2ui_pages.catalogue import FEEDS_ROOT
from services.a2ui_pages.document import dashboard_surface_id, data_model_update
from services.dashboards.feed_claims import (
    FEED_DEADLINE_MARGIN_SECONDS, Claimed, by_workspace, schedule_after, slots_at_most, store_outcome,
)
from services.dashboards.feed_realign import DashboardRef, realign_all
from services.dashboards.feed_rows import utc_now
from services.dashboards.feed_run import DbWork, FeedOutcome, took_since
from services.dashboards.feed_scheduler import settle_failed
from services.dashboards.feed_states import datasource_sources, tool_state
from services.dashboards.feeds.definition import EVERY_DEFAULT_SECONDS, KIND_DATASOURCE, Feed
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.shown import feeds_by_key, shown_documents
from services.dashboards.telemetry.runner import run_datasource_feed
from services.dashboards.telemetry.stream_snapshot import install_stream_drain
from services.dashboards.telemetry.stream_hub import (
    DashboardStreamHub, get_dashboard_stream_hub, live_push_refused, live_push_refused_sentence,
)

logger = logging.getLogger(__name__)

TELEMETRY_FEEDS_PER_TICK = 25
TELEMETRY_FEEDS_PER_WORKSPACE_PER_TICK = 10
TELEMETRY_MAX_CONCURRENCY = 8
FEEDS_PATH = "/" + FEEDS_ROOT
LIVE_TIMED_OUT = ("The datasource took longer than {seconds} seconds to answer, so this run was stopped. The feed "
                  "tries again shortly.")
RUN_RAISED = "Telemetry feed execution failed."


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


def telemetry_lease_seconds(every: int) -> int:
    """How long a telemetry claim holds its row: its interval, or the longest a tick's runs can take when that is
    longer (``feed_claims.slots_at_most`` of ``TELEMETRY_FEEDS_PER_TICK`` runs, ``TELEMETRY_MAX_CONCURRENCY`` at
    once, each holding its place for ``config.DASHBOARD_LIVE_FEED_DEADLINE_SECONDS`` and a margin for storing and
    pushing its outcome), and a margin for the reads before them: 85 s at the defaults. So a slow source is never
    claimed again, by this worker's next tick or another's, while its run is still going, and a failed run's
    backoff is set by the run, never overtaken by a second claim. A good run then sets the claim's time plus the
    interval, as before."""
    slot = float(config.DASHBOARD_LIVE_FEED_DEADLINE_SECONDS) + FEED_DEADLINE_MARGIN_SECONDS
    tick = slots_at_most(TELEMETRY_FEEDS_PER_TICK, TELEMETRY_MAX_CONCURRENCY) * slot + FEED_DEADLINE_MARGIN_SECONDS
    return max(int(every), math.ceil(tick))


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
    out_of_line: Set[DashboardRef] = set()
    for row in rows:
        feeds = shown_feeds.get((row.workspace_id, str(row.dashboard_id)), {})
        feed = feeds.get(row.feed_key)
        if isinstance(feed, str):
            row.next_run_at = now + timedelta(seconds=EVERY_DEFAULT_SECONDS)
            continue
        if feed is None or feed.kind != KIND_DATASOURCE or feed.digest != row.definition_digest:
            out_of_line.add((row.workspace_id, row.dashboard_id))
            continue
        lease_until = now + timedelta(seconds=telemetry_lease_seconds(int(feed.every)))
        row.next_run_at = lease_until
        claimed.append(Claimed(dashboard_id=row.dashboard_id, workspace_id=row.workspace_id, feed=feed,
                               claimed_at=now, lease_until=lease_until))
    db.commit()  # the claim holds no row while a dashboard is realigned (feed_realign: one lock order)
    realign_all(db, out_of_line, now)
    return by_workspace(claimed)


def _datasource_revision(db: Session, workspace_id: Any, connection_id: str) -> Optional[Tuple[bool, Any]]:
    """Snapshot a datasource's enabled flag and ``updated_at`` so stale in-flight ticks cannot overwrite purges."""
    try:
        conn_uuid = UUID(str(connection_id))
    except (TypeError, ValueError):
        return None
    row = (
        db.query(TelemetryDatasource.is_enabled, TelemetryDatasource.updated_at)
        .filter(TelemetryDatasource.id == conn_uuid, TelemetryDatasource.workspace_id == workspace_id)
        .first()
    )
    if row is None:
        return None
    return (bool(row[0]), row[1])


def _settle_if_current(
    db: Session,
    item: Claimed,
    outcome: FeedOutcome,
    now: datetime,
    expected_rev: Optional[Tuple[bool, Any]],
) -> Tuple[bool, Optional[Any]]:
    """Atomically verify datasource revision + feed digest, settle outcome, and evaluate threshold in one txn."""
    from services.dashboards.telemetry.threshold_alerts import evaluate_threshold_tick

    row = (
        db.query(DashboardFeedValue)
        .filter(
            DashboardFeedValue.workspace_id == item.workspace_id,
            DashboardFeedValue.dashboard_id == item.dashboard_id,
            DashboardFeedValue.feed_key == item.feed.key,
        )
        .with_for_update()
        .first()
    )
    if row is None or row.definition_digest != item.feed.digest or row.feed_kind != KIND_DATASOURCE:
        db.commit()
        return False, None

    conn_id = item.feed.source.get("connection_id") if isinstance(item.feed.source, dict) else None
    if expected_rev is not None and conn_id:
        current_rev = _datasource_revision(db, item.workspace_id, str(conn_id))
        if current_rev is None or not current_rev[0] or current_rev != expected_rev:
            db.rollback()
            return False, None

    previous_good_at = row.fetched_at  # read before the run is stored: a breach after a gap is pending afresh
    store_outcome(row, outcome, now)
    schedule_after(row, item, outcome, now)  # a failed run backs off; a datasource feed is never stopped

    transition = None
    if item.feed.alert and row.has_alert_rule:
        transition = evaluate_threshold_tick(db, row=row, feed=item.feed, outcome=outcome, now=now,
                                             previous_good_at=previous_good_at)
    db.commit()
    return True, transition


def _current_settler(expected_rev: Optional[Tuple[bool, Any]]) -> Callable[..., Any]:
    """``_settle_if_current`` for ``feed_scheduler.settle_failed``: the same revision guard, the four arguments a
    timer's ``settle`` takes."""
    def settle(db: Session, item: Claimed, outcome: FeedOutcome, now: datetime) -> Tuple[bool, Optional[Any]]:
        return _settle_if_current(db, item, outcome, now, expected_rev)
    return settle


def build_feed_updates(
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
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def _own_session_work(work: Callable[..., Any], *args: Any) -> Any:
    return await asyncio.to_thread(_default_db_work, work, *args)


async def _dispatch_transition_safe(
    work: DbWork,
    item: Claimed,
    transition: Any,
    notifier: Optional[Callable[..., Any]] = None,
) -> None:
    """Run ``on_fire`` / recovery handoff for a threshold transition without failing the tick.

    Phase 1 runs sync DB work (task/room creation, recovery notice, recipient resolution) via ``work``.
    Phase 2 awaits async notification delivery directly on the running event loop (never ``asyncio.run``).
    """
    from core.models.dashboards import Dashboard
    from services.dashboards.telemetry.alert_handoff import (
        deliver_alert_notifications_own_session,
        execute_alert_transition_db,
    )

    def _run_db_handoff(db: Session):
        dash = db.get(Dashboard, item.dashboard_id)
        fv = (
            db.query(DashboardFeedValue)
            .filter(
                DashboardFeedValue.workspace_id == item.workspace_id,
                DashboardFeedValue.dashboard_id == item.dashboard_id,
                DashboardFeedValue.feed_key == item.feed.key,
            )
            .first()
        )
        if dash is None or fv is None:
            return None
        _res, spec = execute_alert_transition_db(db, transition=transition, dashboard=dash, feed_row=fv)
        db.commit()
        return spec

    try:
        spec = await work(_run_db_handoff)
        if spec is not None:
            deliver = notifier or deliver_alert_notifications_own_session
            await deliver(spec)
    except Exception:  # noqa: BLE001 — handoff error never breaks live telemetry ticks
        logger.exception("Telemetry alert handoff failed for feed %s", item.feed.key)


async def _run_within_deadline(item: Claimed, work: DbWork, moment: datetime,
                               runner: Callable[..., Any]) -> FeedOutcome:
    """Run one live feed within ``config.DASHBOARD_LIVE_FEED_DEADLINE_SECONDS``: past it, or when the runner raises,
    the run has failed with a plain sentence (and counts toward the feed's backoff), and the tick goes on."""
    seconds = float(config.DASHBOARD_LIVE_FEED_DEADLINE_SECONDS)
    started = time.monotonic()
    try:
        return await asyncio.wait_for(runner(item.feed, item.workspace_id, db_work=work, now=moment), timeout=seconds)
    except asyncio.TimeoutError:
        logger.warning("Telemetry feed %s took over %ss and was stopped", item.feed.key, seconds)
        return FeedOutcome(STATUS_FAILED, None, LIVE_TIMED_OUT.format(seconds=f"{seconds:g}"), took_since(started))
    except Exception:  # noqa: BLE001 — one broken datasource never aborts other workspaces
        logger.exception("Telemetry feed execution failed for feed %s", item.feed.key)
        return FeedOutcome(STATUS_FAILED, None, RUN_RAISED, took_since(started))


async def _execute_one_claimed(
    item: Claimed,
    work: DbWork,
    moment: datetime,
    runner: Callable[..., Any],
    sem: asyncio.Semaphore,
    notifier: Optional[Callable[..., Any]] = None,
) -> Optional[Claimed]:
    """Run and settle one claimed telemetry feed with full error isolation and revision guard."""
    async with sem:
        conn_id = item.feed.source.get("connection_id") if isinstance(item.feed.source, dict) else None
        expected_rev: Optional[Tuple[bool, Any]] = None
        if conn_id:
            try:
                expected_rev = await work(_datasource_revision, item.workspace_id, str(conn_id))
            except Exception:  # noqa: BLE001
                logger.exception("Telemetry revision check failed for feed %s", item.feed.key)
                return None
        outcome = await _run_within_deadline(item, work, moment, runner)
        try:
            settled, transition = await work(_settle_if_current, item, outcome, moment, expected_rev)
        except Exception:  # noqa: BLE001
            logger.exception("Telemetry feed settle failed for feed %s", item.feed.key)
            await settle_failed(item, outcome, moment, work, _current_settler(expected_rev))
            return item
        if settled and transition is not None:
            await _dispatch_transition_safe(work, item, transition, notifier=notifier)
        return item if settled else None


async def _broadcast_dashboard_updates(
    ws_id: Any,
    dash_id: Any,
    feeds: Sequence[Feed],
    work: DbWork,
    stream_hub: DashboardStreamHub,
    moment: datetime,
) -> None:
    try:
        update_msgs = await work(build_feed_updates, ws_id, dash_id, feeds, moment)
        for update_msg in update_msgs:
            await stream_hub.publish(ws_id, dash_id, update_msg)
    except Exception:  # noqa: BLE001 — one broadcast error never blocks sibling dashboards
        logger.exception("Telemetry SSE broadcast failed for dashboard %s", dash_id)


async def _run_and_push(
    item: Claimed,
    work: DbWork,
    moment: datetime,
    runner: Callable[..., Any],
    sem: asyncio.Semaphore,
    stream_hub: DashboardStreamHub,
    notifier: Optional[Callable[..., Any]],
) -> None:
    """Run and settle one feed, then push its state to the dashboard's viewers at once, so a slow feed never holds
    back the frames of the feeds that settled before it."""
    settled = await _execute_one_claimed(item, work, moment, runner, sem, notifier=notifier)
    if settled is not None:
        await _broadcast_dashboard_updates(settled.workspace_id, settled.dashboard_id, [settled.feed], work,
                                           stream_hub, moment)


async def run_telemetry_tick(
    *,
    db_work: Optional[DbWork] = None,
    hub: Optional[DashboardStreamHub] = None,
    now: Optional[datetime] = None,
    active_dashboards: Optional[Iterable[UUID]] = None,
    runner: Callable[..., Any] = run_datasource_feed,
    notifier: Optional[Callable[..., Any]] = None,
) -> int:
    """Run one fast telemetry tick: claim due feeds, query concurrently, settle, and broadcast SSE frames."""
    if not (config.DASHBOARDS_ENABLED and config.DASHBOARD_TELEMETRY_ENABLED):
        return 0
    work = db_work or _own_session_work
    stream_hub = hub or get_dashboard_stream_hub()
    moment = now or utc_now()
    active = (
        set(active_dashboards)
        if active_dashboards is not None
        else await stream_hub.active_viewer_dashboard_ids_async()
    )
    claimed = await work(claim_due_telemetry, moment, active)
    if not claimed:
        return 0
    sem = asyncio.Semaphore(TELEMETRY_MAX_CONCURRENCY)
    await asyncio.gather(
        *(_run_and_push(item, work, moment, runner, sem, stream_hub, notifier) for item in claimed)
    )
    return len(claimed)


def warn_if_live_push_refused() -> bool:
    """Log once at boot when live streaming is refused here (several workers, no Redis), naming what turns it on;
    True when it is."""
    if not live_push_refused():
        return False
    logger.warning("Dashboard live streaming is off: %s", live_push_refused_sentence())
    return True


class DashboardTelemetryScheduler:
    """Async background loop driving ``run_telemetry_tick`` every ``DASHBOARD_TELEMETRY_TICK_SECONDS``."""

    def __init__(self) -> None:
        self._stop_event: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task[None]] = None
        self._drain_installed = False

    def start(self) -> None:
        if not (config.DASHBOARDS_ENABLED and config.DASHBOARD_TELEMETRY_ENABLED):
            return
        if self._task is not None and not self._task.done():
            return
        warn_if_live_push_refused()
        if not self._drain_installed:  # a stop signal ends this worker's open streams first (stream_snapshot)
            self._drain_installed = install_stream_drain(get_dashboard_stream_hub().end_streams,
                                                         asyncio.get_running_loop())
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
    "TELEMETRY_MAX_CONCURRENCY", "DashboardTelemetryScheduler", "build_feed_updates", "claim_due_telemetry",
    "telemetry_lease_seconds",
    "get_dashboard_telemetry_scheduler", "run_telemetry_tick", "warn_if_live_push_refused",
]
