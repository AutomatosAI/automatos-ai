"""DashboardFeedsScheduler: the timer that runs dashboards' tool feeds (PRD-300 §5.7, US-111).

Mirrors ``services/model_catalog_scheduler.py``: an anchored interval of ``config.DASHBOARD_FEEDS_TICK_SECONDS``
on the platform schedule queues a ``dashboards.feeds`` job, one at a time (``concurrency=1``), and a backlog of
missed ticks runs once (catch-up ``latest``), not once for each. A worker runs it (``run_tick``):

1. with ``DASHBOARDS_ENABLED`` off it does nothing;
2. the due feeds are claimed (``feed_claims.claim_due``): at most ``feeds_per_tick()``, oldest first, and at most
   ``FEEDS_PER_WORKSPACE_PER_TICK`` of one workspace, each given a short lease and committed before any runs;
3. the workspaces at once: where background work is not allowed (``background_ok``), its feeds are not run and
   say so (``pause``); otherwise each runs once (``feed_run.run_tool_feed``) and its outcome is stored
   (``settle_run``). At most ``config.DASHBOARD_FEEDS_AT_ONCE`` feeds run at once in a tick, and at most
   ``config.DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE`` of one workspace, so one workspace's slow apps never hold
   every slot and a tick's wall time is bounded (``feed_claims``: two waves of runs).

Database work is synchronous and runs off the event loop, each step on a session of its own
(``own_session_work``). Each feed is guarded on its own: one that fails is logged and the rest still run, and
each run has a deadline (``run_within_deadline``: the app's timeout and a margin), past which it has failed. A run
that fails backs off, and one that has failed too often in a row is stopped (``feed_claims``); the run that stops
it tells the dashboard's managers once (``tell_stopped``, on ``feed_claims.settle_run``'s word, from either way
a run is stored). A run whose outcome cannot be stored (its data
refused by the database) is logged and stored as ``failed`` with
``NOT_STORED_SENTENCE`` and no data (``settle_failed``), so its tile says so rather than waiting for ever; its last
good data is kept. A failure to claim is raised, so the queue retries the tick.

Its service is in ``services/scheduler_boot.py``'s list, switched by ``DASHBOARDS_ENABLED``, and its module in
``core/jobs/worker.py``'s ``HANDLER_MODULES``, so every worker can run the kind.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

from config import config
from core.jobs.registry import CATCH_UP_LATEST, job_handler
from services.dashboards.feed_claims import (
    Claimed, Settled, background_ok, claim_due, feed_deadline_seconds, pause, settle_run,
)
from services.dashboards.feed_rows import utc_now
from services.dashboards.feed_run import DbWork, FeedOutcome, run_tool_feed, took_since
from services.dashboards.feed_stopped import stop_notice, tell_managers
from services.dashboards.feeds.problem import STATUS_FAILED

DASHBOARD_FEEDS_KIND = "dashboards.feeds"
RAN, PAUSED_FEEDS, NOT_STORED = "ran", "paused", "not_stored"
RUN_TOO_LONG = ("This feed took longer than {seconds} seconds to run, so this run was stopped. It tries again "
                "later.")
NOT_STORED_SENTENCE = ("The figures of this run could not be stored. The feed tries again at its next interval; "
                       "if this goes on, change what it reads.")

logger = logging.getLogger(__name__)


async def own_session_work(work: Any, *args: Any) -> Any:
    """``work(db, *args)`` off the event loop, on a session of its own, always closed."""
    from core.jobs.worker import on_own_session

    return await asyncio.to_thread(on_own_session, work, *args)


async def run_within_deadline(item: Claimed, now: datetime, db_work: DbWork, executor: Optional[Any]) -> FeedOutcome:
    """``run_tool_feed`` within ``feed_claims.feed_deadline_seconds()``: past it the run has failed with
    ``RUN_TOO_LONG`` (and counts toward the feed's backoff), so one slow app never holds a slot past its deadline."""
    seconds = feed_deadline_seconds()
    started = time.monotonic()
    try:
        return await asyncio.wait_for(
            run_tool_feed(item.feed, item.workspace_id, db_work=db_work, executor=executor, now=now), timeout=seconds)
    except asyncio.TimeoutError:
        logger.warning("[dashboards] the feed %s of dashboard %s took over %ss and was stopped", item.feed.key,
                       item.dashboard_id, seconds)
        return FeedOutcome(STATUS_FAILED, None, RUN_TOO_LONG.format(seconds=f"{seconds:g}"), took_since(started))


async def tell_stopped(item: Claimed, db_work: DbWork) -> None:
    """Tell the dashboard's managers that the run just stored stopped the feed (``feed_stopped``); a notice that
    cannot be sent is logged, and the tick goes on."""
    try:
        notice = await db_work(stop_notice, item)
        if notice is not None:
            await tell_managers(notice)
    except Exception:  # logged: the feed is stopped either way, and its tile says so
        logger.exception("[dashboards] the managers could not be told that the feed %s of dashboard %s stopped",
                         item.feed.key, item.dashboard_id)


async def _run_one(item: Claimed, now: datetime, db_work: DbWork, executor: Optional[Any]) -> bool:
    """Run one claimed feed and store its outcome; False (logged, and stored as failed) when its outcome could not
    be stored. A run that stopped the feed, stored either way, is told to the managers (``tell_stopped``)."""
    outcome = await run_within_deadline(item, now, db_work, executor)
    try:
        settled = await db_work(settle_run, item, outcome, now)
    except Exception:  # one feed's failure is logged, and the rest still run
        logger.exception("[dashboards] the outcome of the feed %s of dashboard %s could not be stored",
                         item.feed.key, item.dashboard_id)
        settled = await settle_failed(item, outcome, now, db_work, settle_run)
        stored = False
    else:
        stored = settled.stored
    if isinstance(settled, Settled) and settled.stopped:
        await tell_stopped(item, db_work)
    return stored


async def settle_failed(item: Claimed, outcome: FeedOutcome, now: datetime, db_work: DbWork, store: Any) -> Any:
    """Store a run whose outcome could not be stored as ``failed`` with ``NOT_STORED_SENTENCE`` and no data, on a
    step of its own, through ``store`` (this timer's ``settle_run`` or the telemetry ticker's), and answer what
    ``store`` answered; None, logged, when even that cannot be stored. A run whose figures may no longer be shown
    (``clears_data``) still clears them."""
    failed = FeedOutcome(STATUS_FAILED, None, NOT_STORED_SENTENCE, outcome.took_ms, clears_data=outcome.clears_data)
    try:
        return await db_work(store, item, failed, now)
    except Exception:  # logged: the tick goes on with the next feed
        logger.exception("[dashboards] the feed %s of dashboard %s could not be marked failed either",
                         item.feed.key, item.dashboard_id)
        return None


async def _run_bounded(item: Claimed, now: datetime, db_work: DbWork, executor: Optional[Any],
                       bounds: Tuple[asyncio.Semaphore, asyncio.Semaphore]) -> bool:
    """``_run_one`` inside the workspace's bound, then the tick's: a workspace waiting on its own bound holds none
    of the tick's slots."""
    workspace_bound, tick_bound = bounds
    async with workspace_bound:
        async with tick_bound:
            return await _run_one(item, now, db_work, executor)


async def _run_workspace(workspace_id: Any, items: list, now: datetime, db_work: DbWork,
                         executor: Optional[Any], tick_bound: asyncio.Semaphore) -> Dict[str, int]:
    """One workspace's claimed feeds: paused when it may not spend in the background, else run at once within the
    workspace's bound and the tick's."""
    if not await db_work(background_ok, workspace_id):
        await db_work(pause, items)
        return {PAUSED_FEEDS: len(items)}
    bounds = (asyncio.Semaphore(max(1, int(config.DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE))), tick_bound)
    stored = await asyncio.gather(*(_run_bounded(item, now, db_work, executor, bounds) for item in items))
    return {RAN: len(stored), NOT_STORED: list(stored).count(False)}


async def _guarded_workspace(workspace_id: Any, items: list, now: datetime, db_work: DbWork,
                             executor: Optional[Any], tick_bound: asyncio.Semaphore) -> Dict[str, int]:
    """``_run_workspace``; a failure is logged and counts nothing, and the other workspaces still run."""
    try:
        return await _run_workspace(workspace_id, items, now, db_work, executor, tick_bound)
    except Exception:  # one workspace's failure is logged, and the others still run
        logger.exception("[dashboards] the feeds of workspace %s could not be run this tick", workspace_id)
        return {}


async def run_tick(now: Optional[datetime] = None, *, executor: Optional[Any] = None,
                   db_work: Optional[DbWork] = None) -> Dict[str, int]:
    """One tick (module docstring): how many feeds ran, were paused, or ran and could not be stored."""
    counts = {RAN: 0, PAUSED_FEEDS: 0, NOT_STORED: 0}
    if not config.DASHBOARDS_ENABLED:
        return counts
    work = db_work or own_session_work
    moment = now or utc_now()
    claimed = await work(claim_due, moment)
    groups: Dict[Any, list] = {}
    for item in claimed:
        groups.setdefault(item.workspace_id, []).append(item)
    tick_bound = asyncio.Semaphore(max(1, int(config.DASHBOARD_FEEDS_AT_ONCE)))
    done = await asyncio.gather(*(_guarded_workspace(workspace_id, items, moment, work, executor, tick_bound)
                                  for workspace_id, items in groups.items()))
    for each in done:
        counts = {name: counts[name] + each.get(name, 0) for name in counts}
    return counts


class DashboardFeedsScheduler:
    """Declares the dashboards' feed timer on the shared scheduler."""

    def __init__(self) -> None:
        self._scheduler: Any = None

    async def start(self, scheduler: Any) -> None:
        """Declare the anchored interval on the platform schedule (PRD-276 Wave 2c's pattern)."""
        from core.jobs.schedules import PLATFORM, interval, schedule

        self._scheduler = scheduler
        seconds = int(config.DASHBOARD_FEEDS_TICK_SECONDS)
        schedule(scheduler, DASHBOARD_FEEDS_KIND, PLATFORM, interval(seconds=seconds))
        logger.info("[dashboards] tool feeds are looked at every %ds", seconds)


_instance: Optional[DashboardFeedsScheduler] = None


def get_dashboard_feeds_scheduler() -> DashboardFeedsScheduler:
    """The process's one scheduler service."""
    global _instance
    if _instance is None:
        _instance = DashboardFeedsScheduler()
    return _instance


@job_handler(DASHBOARD_FEEDS_KIND, concurrency=1, workspace_concurrency=1, catch_up=CATCH_UP_LATEST)
async def run_dashboard_feeds(job: Any) -> None:
    """A tick's slot."""
    await run_tick()


__all__ = [
    "DASHBOARD_FEEDS_KIND", "DashboardFeedsScheduler", "NOT_STORED_SENTENCE", "RUN_TOO_LONG", "get_dashboard_feeds_scheduler",
    "own_session_work", "run_dashboard_feeds", "run_tick", "run_within_deadline", "settle_failed", "tell_stopped",
]
