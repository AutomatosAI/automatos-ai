"""PRD-300 §5.7 (US-111): the timer's work on the database, each step its own short transaction.

The timer (``feed_scheduler.run_tick``) runs each of these off the event loop, on a session of its own, and each
commits what it did: they are the job's own steps.

* ``claim_due``: the rows that are due (``next_run_at`` now or earlier), oldest first, at most ``feeds_per_tick()``,
  and at most ``FEEDS_PER_WORKSPACE_PER_TICK`` of any one workspace (its oldest), locked ``FOR UPDATE SKIP LOCKED``.
  A workspace that is paused or deleted (``workspaces.paused_at``, ``deleted_at``) has none claimed. The cap per
  workspace keeps one workspace's many due feeds from filling every tick while another's wait. Each claimed row's
  ``next_run_at`` is set to a short lease (``claim_lease_seconds()``: longer than a whole tick can take), then the
  transaction commits, and only then are they run. ``settle`` (and ``pause``) then set the real next time, the
  claim's time plus the feed's interval; a process that stops mid-tick leaves the lease, so its feeds run again
  when it ends, not an interval later. Two ticks that overlap, or two workers, still never run one feed twice for
  one due time: the claim moves ``next_run_at`` past now and commits before any run, a locked row is skipped, and
  the lease outlasts the longest a tick's runs can take, however its feeds are split among workspaces
  (``slots_at_most``, in slots of ``slot_seconds()``), so a run has settled before its row can be due again.
  ``settle`` moves ``next_run_at`` only while it still holds the claim's lease: a refresh asked meanwhile (due now) is kept. A row
  whose definition is not the shown version's any
  more (or whose dashboard shows nothing) is not run: once the claim has committed, its dashboard is brought in
  line in a transaction of its own (``feed_realign.realign_all``: the page rows locked, then the feed rows, the
  order a save locks them in, so the timer never holds a feed row while it waits for another). A row whose
  stored definition no longer passes its check (a setting changed since it was saved) is kept, with its data, and
  looked at again after ``EVERY_DEFAULT_SECONDS``: the dashboard shows it ``failed`` with the sentence meanwhile,
  and it runs again once the definition passes. The claimed feeds come back one workspace's after another's, in
  the order their first feed was due.
* ``background_ok``: whether the workspace may spend in the background (``credits.routing.background_allowed``).
* ``pause``: a workspace where it may not: its claimed feeds are ``unavailable`` with a sentence, their data kept,
  and due again an interval after the claim; their rows are locked in one query in ``(dashboard_id, feed_key)``
  order (``feed_rows.locked_rows``).
* ``settle``: the outcome of a run stored on its row: ``ok`` or ``partial`` store the data, the time, the duration,
  failures 0, and the outcome's sentence (a ``partial`` run's says why its figures may not be the whole, and its
  tile shows it); anything else keeps the last data, stores the state and the sentence, and adds one to failures.
  Either way the run's time goes in ``tried_at`` (PRD-300 W2, US-201). The next run is the claim's time plus the
  feed's interval after a good run, and after a failed one the interval times 2^(failures - 1), at most
  ``BACKOFF_MAX_FACTOR`` intervals and ``EVERY_MAX_SECONDS`` (``backoff_seconds``). A live (datasource) feed's run
  also waits at least what its source's 429 ``Retry-After`` asked (``FeedOutcome.retry_after``, set by the
  telemetry runner); a tool feed's run never carries one, since the executor does not pass the provider's headers
  on, so a rate-limited tool feed backs off by its interval like any failure. A tool feed that has failed
  ``config.DASHBOARD_FEED_STOP_AFTER_FAILURES`` times in a row is stopped (``stop``): ``unavailable`` with
  ``STOPPED``, its data kept, and no next run, so the timer no longer calls it; the timer tells the dashboard's
  managers once (``feed_stopped``), on ``settle_run``'s word that this run stopped a feed that did not show a
  stop. A refresh of the dashboard (``live.refresh_dashboard``) makes it due again, and a new definition resets its row; a good run sets failures back to 0. A datasource feed is never stopped (its
  alert rules must keep running): it backs off alone, and one an alert rule watches (``has_alert_rule``) waits at
  most ``WATCHED_BACKOFF_MAX_INTERVALS`` intervals and ``WATCHED_BACKOFF_MAX_SECONDS`` (``longest_wait_seconds``),
  Retry-After included, so a failing source never leaves its rule unevaluated for long. A row whose definition
  changed while it ran is left alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from sqlalchemy import and_, func
from sqlalchemy.orm import Session

from config import config
from core.models.dashboards import FEED_ERROR_MAX, DashboardFeedValue
from core.models.workspaces import Workspace
from services.credits.routing import background_allowed
from services.dashboards.feed_realign import DashboardRef, realign_all
from services.dashboards.feed_rows import locked_rows
from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL, FeedOutcome
from services.dashboards.feeds.definition import EVERY_DEFAULT_SECONDS, EVERY_MAX_SECONDS, KIND_TOOL, Feed
from services.dashboards.feeds.problem import STATUS_UNAVAILABLE
from services.dashboards.shown import feeds_by_key, shown_documents

# A tick claims twice as many feeds as it runs at once (``config.DASHBOARD_FEEDS_AT_ONCE``: 20 at the default 10).
# The job runs one tick at a time and a backlog of ticks runs once, so a slow tick delays the next one and never
# stacks; how long one can take at worst is ``slots_at_most``.
CLAIMS_PER_RUN_AT_ONCE = 2
# A run's deadline is the app's own timeout (``config.DASHBOARD_FEED_TIMEOUT_SECONDS``) and this much more for its
# reads before and after the call, so the call's own timeout, and its sentence, comes first.
FEED_DEADLINE_MARGIN_SECONDS = 5
# The most feeds of one workspace a tick claims. 10 a minute serves 50 tool feeds (the default
# DASHBOARD_TOOL_FEEDS_PER_WORKSPACE) at the shortest interval (300 s), and leaves half a tick to other workspaces.
FEEDS_PER_WORKSPACE_PER_TICK = 10
GOOD_STATUSES = (STATUS_OK, STATUS_PARTIAL)
# A failed feed waits at most this many of its intervals before it runs again (2^5: the sixth failure in a row).
BACKOFF_MAX_FACTOR = 32
# A datasource feed an alert rule watches backs off far less, so a failing source never holds its rule unevaluated
# for long: at most this many of its intervals, and at most this many seconds (never less than one interval), for
# the backoff and for a Retry-After alike.
WATCHED_BACKOFF_MAX_INTERVALS = 3
WATCHED_BACKOFF_MAX_SECONDS = 300
STOPPED = ("This feed failed {failures} times in a row, so it is no longer run on its timer. It shows the last data "
           "it had. Refresh the dashboard to run it again, or change what it reads.")
PAUSED = ("Background work is paused for this workspace, so this feed is not refreshed now. It shows the data it "
          "had, and runs again once background work is allowed.")


@dataclass(frozen=True)
class Claimed:
    """A feed claimed for one run: its dashboard, its workspace and its checked definition; when it was claimed and
    the ``next_run_at`` the claim set (its lease), so the run's outcome sets the real next time only while the row
    still holds that lease. A claim made elsewhere (a test, a trial) has neither, and leaves ``next_run_at``."""

    dashboard_id: Any
    workspace_id: Any
    feed: Feed
    claimed_at: Optional[datetime] = None
    lease_until: Optional[datetime] = None


def feed_deadline_seconds() -> int:
    """The longest one run of a tool feed may take in the timer, its reads included (``FEED_DEADLINE_MARGIN_SECONDS``)."""
    return int(config.DASHBOARD_FEED_TIMEOUT_SECONDS) + FEED_DEADLINE_MARGIN_SECONDS


def feeds_per_tick() -> int:
    """The most feeds one tick claims: ``CLAIMS_PER_RUN_AT_ONCE`` for each run ``config.DASHBOARD_FEEDS_AT_ONCE``
    lets go at once."""
    return CLAIMS_PER_RUN_AT_ONCE * max(1, int(config.DASHBOARD_FEEDS_AT_ONCE))


def slot_seconds() -> int:
    """How long one run holds its place in a tick at most: its deadline, and a margin for storing its outcome and
    telling its managers, which it does before it lets its place go."""
    return feed_deadline_seconds() + FEED_DEADLINE_MARGIN_SECONDS


def slots_at_most(claimed: int, at_once: int, of_one: int = 1, of_one_at_once: Optional[int] = None) -> float:
    """How many slots' time a tick of ``claimed`` runs takes at most, when at most ``at_once`` run at once and, with
    ``of_one_at_once``, at most that many of one workspace's ``of_one``; each run holds its places for at most one
    slot, and a run waiting for a place takes one as soon as one is free (``asyncio.Semaphore``).

    Why it holds for any split among workspaces and any order: take the run that ends last, and the time it waited
    for its places. While it waited, either every place of the tick was taken (``at_once`` other runs were going),
    or its workspace's were: its holders ran, or waited for a tick place, which means every tick place was taken.
    The others are at most ``claimed - 1`` runs of one slot each, so the first holds for at most
    ``(claimed - 1) / at_once`` slots; its workspace's others are at most ``of_one - 1``, so the second for at most
    ``(of_one - 1) / of_one_at_once``. Then it runs for one slot."""
    waits = (max(1, claimed) - 1) / max(1, at_once)
    if of_one_at_once is not None:
        waits += (max(1, of_one) - 1) / max(1, of_one_at_once)
    return waits + 1


def claim_lease_seconds() -> int:
    """How long a claim holds its row: the longest a tick's runs can take (``slots_at_most`` with the tick's own
    bounds, ``slot_seconds()`` each), and a margin for the reads before them. 193 s at the defaults (4.7 slots of
    40 s, and 5); it grows past an interval only when the bounds are set very low, which costs a process that stops
    mid-tick a longer wait, never a second run."""
    claimed = feeds_per_tick()
    slots = slots_at_most(claimed, int(config.DASHBOARD_FEEDS_AT_ONCE),
                          min(FEEDS_PER_WORKSPACE_PER_TICK, claimed),
                          int(config.DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE))
    return math.ceil(slots * slot_seconds()) + FEED_DEADLINE_MARGIN_SECONDS


def next_due(item: Claimed, now: datetime) -> datetime:
    """When a claimed feed runs next after this run: the claim's time plus the feed's interval."""
    return (item.claimed_at or now) + timedelta(seconds=int(item.feed.every))


def backoff_seconds(every: int, failures: int) -> int:
    """How long a feed waits after ``failures`` failed runs in a row: its interval times 2^(failures - 1), at most
    ``BACKOFF_MAX_FACTOR`` intervals and ``EVERY_MAX_SECONDS``."""
    factor = min(2 ** max(0, failures - 1), BACKOFF_MAX_FACTOR)
    return min(int(every) * factor, EVERY_MAX_SECONDS)


def longest_wait_seconds(row: DashboardFeedValue, every: int) -> int:
    """The longest a failed feed waits before it runs again: ``EVERY_MAX_SECONDS``, or for a feed an alert rule
    watches (``has_alert_rule``) ``WATCHED_BACKOFF_MAX_INTERVALS`` intervals and at most
    ``WATCHED_BACKOFF_MAX_SECONDS``, never less than one interval."""
    if not row.has_alert_rule:
        return EVERY_MAX_SECONDS
    return max(int(every), min(int(every) * WATCHED_BACKOFF_MAX_INTERVALS, WATCHED_BACKOFF_MAX_SECONDS))


def next_after(item: Claimed, row: DashboardFeedValue, outcome: FeedOutcome, now: datetime) -> datetime:
    """When a claimed feed runs next after this run (module docstring, ``settle``): the backoff, or a live feed's
    Retry-After when longer (a tool feed's run carries none), both at most ``longest_wait_seconds``."""
    if outcome.status in GOOD_STATUSES:
        return next_due(item, now)
    every = int(item.feed.every)
    wait = backoff_seconds(every, int(row.failures or 0))
    if outcome.retry_after:
        wait = max(wait, int(outcome.retry_after))
    return (item.claimed_at or now) + timedelta(seconds=min(wait, longest_wait_seconds(row, every)))


def stop_after() -> int:
    """How many failed runs in a row stop a tool feed (``config.DASHBOARD_FEED_STOP_AFTER_FAILURES``, at least 1)."""
    return max(1, int(config.DASHBOARD_FEED_STOP_AFTER_FAILURES))


def is_stopped(row: DashboardFeedValue) -> bool:
    """Whether the row is a tool feed stopped by its failures: no next run, and failures at the limit or past it."""
    return (row.feed_kind == KIND_TOOL and row.next_run_at is None
            and int(row.failures or 0) >= stop_after())


def stop(row: DashboardFeedValue) -> None:
    """Stop a tool feed after its failures: ``unavailable`` with ``STOPPED``, its data kept, no next run."""
    row.status, row.next_run_at = STATUS_UNAVAILABLE, None
    row.error = STOPPED.format(failures=int(row.failures or 0))[:FEED_ERROR_MAX]


def schedule_after(row: DashboardFeedValue, item: Claimed, outcome: FeedOutcome, now: datetime) -> None:
    """After a stored outcome, while the row still holds the claim's lease: a tool feed at its failure limit is
    stopped, any other is due at ``next_after``."""
    if item.lease_until is None or row.next_run_at != item.lease_until:
        return
    failed = outcome.status not in GOOD_STATUSES
    if failed and row.feed_kind == KIND_TOOL and int(row.failures or 0) >= stop_after():
        stop(row)
        return
    row.next_run_at = next_after(item, row, outcome, now)


def reschedule(row: DashboardFeedValue, item: Claimed, when: datetime) -> None:
    """Set the row's next run to ``when`` while it still holds the claim's lease; else leave it (a refresh made it
    due meanwhile, or the claim was made with no lease)."""
    if item.lease_until is not None and row.next_run_at == item.lease_until:
        row.next_run_at = when


def _due_rows(db: Session, now: datetime, limit: int) -> List[DashboardFeedValue]:
    """The due rows, oldest first, at most ``FEEDS_PER_WORKSPACE_PER_TICK`` of each workspace (its oldest), locked;
    a row another tick holds is skipped. The places are counted in a subquery, since a locking query may not hold
    a window function, and only ``dashboard_feed_values`` is locked."""
    oldest_first = (DashboardFeedValue.next_run_at, DashboardFeedValue.dashboard_id, DashboardFeedValue.feed_key)
    due = (
        DashboardFeedValue.feed_kind == KIND_TOOL,
        DashboardFeedValue.next_run_at.isnot(None),
        DashboardFeedValue.next_run_at <= now,
    )
    ranked = (db.query(DashboardFeedValue.dashboard_id, DashboardFeedValue.feed_key,
                       func.row_number().over(partition_by=DashboardFeedValue.workspace_id,
                                              order_by=oldest_first).label("place"))
              .join(Workspace, Workspace.id == DashboardFeedValue.workspace_id)
              .filter(*due, Workspace.paused_at.is_(None), Workspace.deleted_at.is_(None))
              .subquery())
    # ``due`` is asked again of the locked row itself, so a row another tick claimed meanwhile is not claimed twice.
    return (db.query(DashboardFeedValue)
            .join(ranked, and_(DashboardFeedValue.dashboard_id == ranked.c.dashboard_id,
                               DashboardFeedValue.feed_key == ranked.c.feed_key))
            .filter(*due, ranked.c.place <= FEEDS_PER_WORKSPACE_PER_TICK)
            .order_by(*oldest_first)
            .limit(limit)
            .with_for_update(skip_locked=True, of=DashboardFeedValue)
            .all())


def by_workspace(claimed: Sequence[Claimed]) -> Tuple[Claimed, ...]:
    """``claimed`` one workspace's after another's, workspaces in the order their first feed comes."""
    groups: Dict[Any, List[Claimed]] = {}
    for item in claimed:
        groups.setdefault(item.workspace_id, []).append(item)
    return tuple(item for items in groups.values() for item in items)


def claim_due(db: Session, now: datetime, limit: Optional[int] = None) -> Tuple[Claimed, ...]:
    """Claim the feeds due at ``now`` (module docstring), and commit."""
    rows = _due_rows(db, now, limit or feeds_per_tick())
    lease_until = now + timedelta(seconds=claim_lease_seconds())
    documents = shown_documents(db, {row.dashboard_id for row in rows})
    shown_feeds = {key: feeds_by_key(document) for key, document in documents.items()}
    claimed: List[Claimed] = []
    out_of_line: Set[DashboardRef] = set()
    for row in rows:
        feeds = shown_feeds.get((row.workspace_id, str(row.dashboard_id)), {})
        feed = feeds.get(row.feed_key)
        if isinstance(feed, str):  # its stored definition no longer passes its check: kept, looked at again later
            row.next_run_at = now + timedelta(seconds=EVERY_DEFAULT_SECONDS)
            continue
        if feed is None or feed.digest != row.definition_digest:
            out_of_line.add((row.workspace_id, row.dashboard_id))
            continue
        row.next_run_at = lease_until
        claimed.append(Claimed(dashboard_id=row.dashboard_id, workspace_id=row.workspace_id, feed=feed,
                               claimed_at=now, lease_until=lease_until))
    db.commit()  # the claim holds no row while a dashboard is realigned (feed_realign: one lock order)
    realign_all(db, out_of_line, now)
    return by_workspace(claimed)


def background_ok(db: Session, workspace_id: Any) -> bool:
    """Whether the workspace may spend in the background now."""
    return bool(background_allowed(db, workspace_id))


def _row_of(db: Session, item: Claimed) -> Any:
    """The claimed feed's row, locked, when it is still for the same definition; else None."""
    row = (db.query(DashboardFeedValue)
           .filter(DashboardFeedValue.workspace_id == item.workspace_id,
                   DashboardFeedValue.dashboard_id == item.dashboard_id,
                   DashboardFeedValue.feed_key == item.feed.key)
           .with_for_update()
           .first())
    return row if row is not None and row.definition_digest == item.feed.digest else None


def pause(db: Session, items: Sequence[Claimed]) -> int:
    """Mark each claimed feed ``unavailable`` because background work is paused, its data kept, due again an
    interval after its claim; commit. Answers how many rows were marked. The rows are locked in one query in
    ``(dashboard_id, feed_key)`` order (``feed_rows.locked_rows``), the order a save takes them in."""
    marked = 0
    rows: Dict[Tuple[str, str], DashboardFeedValue] = {}
    for workspace_id in {item.workspace_id for item in items}:  # one workspace's feeds, as the timer pauses them
        rows.update(locked_rows(db, workspace_id, [(item.dashboard_id, item.feed.key) for item in items
                                                   if item.workspace_id == workspace_id]))
    for item in items:
        row = rows.get((str(item.dashboard_id), item.feed.key))
        if row is not None and row.definition_digest == item.feed.digest:
            row.status, row.error = STATUS_UNAVAILABLE, PAUSED
            if item.claimed_at is not None:
                reschedule(row, item, next_due(item, item.claimed_at))
            marked += 1
    db.commit()
    return marked


def stored_error(outcome: FeedOutcome) -> Optional[str]:
    """The outcome's sentence as a row stores it: cut at ``FEED_ERROR_MAX``, None when there is none."""
    return (outcome.error or "")[:FEED_ERROR_MAX] or None


def store_outcome(row: DashboardFeedValue, outcome: FeedOutcome, now: datetime) -> None:
    """Write a run's outcome onto its row (``settle`` in the module docstring), for this timer and the telemetry
    ticker alike."""
    if outcome.status in GOOD_STATUSES:
        row.data, row.fetched_at, row.failures = outcome.data, now, 0
    else:
        row.failures = int(row.failures or 0) + 1
    if outcome.clears_data:
        row.data, row.fetched_at = None, None
    row.error = stored_error(outcome)
    row.status, row.duration_ms, row.tried_at = outcome.status, outcome.took_ms, now


@dataclass(frozen=True)
class Settled:
    """What storing a run did: whether its outcome was stored, and whether this run stopped a tool feed that was
    not stopped before it (the timer tells the managers then, and only then)."""

    stored: bool
    stopped: bool = False


def shows_stop(row: DashboardFeedValue) -> bool:
    """Whether the row shows a stop already: ``unavailable`` with ``STOPPED`` for its failures. A refresh of a
    stopped feed leaves this until its run is stored, so a run after a refresh that stops it again says nothing."""
    said = STOPPED.format(failures=int(row.failures or 0))[:FEED_ERROR_MAX]
    return row.status == STATUS_UNAVAILABLE and (row.error or "") == said


def settle_run(db: Session, item: Claimed, outcome: FeedOutcome, now: datetime) -> Settled:
    """Store a run's outcome on its row (module docstring) and commit; ``stored`` False when the row was left
    alone. ``stopped`` is read from the row before and after: this run stopped it, and it did not show a stop
    before. So a stop is told whatever brought the failures to the limit (a refresh during the run, a lower
    limit, a run whose outcome is stored as ``NOT_STORED_SENTENCE``)."""
    row = _row_of(db, item)
    if row is None:
        db.commit()
        return Settled(stored=False)
    stopped_before = shows_stop(row)
    store_outcome(row, outcome, now)
    schedule_after(row, item, outcome, now)
    stopped = is_stopped(row) and not stopped_before
    db.commit()
    return Settled(stored=True, stopped=stopped)


def settle(db: Session, item: Claimed, outcome: FeedOutcome, now: datetime) -> bool:
    """``settle_run``, answering only whether the outcome was stored."""
    return settle_run(db, item, outcome, now).stored


__all__ = [
    "BACKOFF_MAX_FACTOR", "FEEDS_PER_WORKSPACE_PER_TICK", "FEED_DEADLINE_MARGIN_SECONDS", "PAUSED", "STOPPED",
    "WATCHED_BACKOFF_MAX_INTERVALS", "WATCHED_BACKOFF_MAX_SECONDS", "CLAIMS_PER_RUN_AT_ONCE", "Claimed", "background_ok",
    "backoff_seconds", "by_workspace", "claim_due", "claim_lease_seconds", "feed_deadline_seconds", "feeds_per_tick",
    "slot_seconds", "slots_at_most",
    "Settled", "is_stopped", "longest_wait_seconds", "next_after", "next_due", "pause", "reschedule", "schedule_after",
    "settle", "settle_run", "shows_stop", "stop", "stop_after", "store_outcome", "stored_error",
]
