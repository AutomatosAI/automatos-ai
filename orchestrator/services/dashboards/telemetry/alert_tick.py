"""PRD-300 dashboards review, package 5: what a settled live run does to the alert rule that watches its feed, and
the work that follows once the run's transaction has committed.

``evaluate_alerts`` runs in the run's own transaction (``ticker._settle_if_current``), after the run is stored:

* the threshold (``threshold_alerts.evaluate_threshold_tick``), given when the feed's last good run was, read from
  the row before the store (``RunBefore``), so a breach after a gap is pending afresh;
* when that changes no state, a handoff owed after a failure (``alert_owed.retry_due``);
* the source's silence (LV-7, ``no_data.follow_source``): a "no data" alert raised by the failed run that reaches
  ``config.DASHBOARD_ALERT_NO_DATA_AFTER_FAILURES``, resolved by the good run after.

It answers the ``AlertWork`` the ticker hands to ``dispatch_alert_work`` after the commit. That runs the handoff
(``alert_handoff.execute_alert_transition_db``) in a step of its own, then sends its notice. When the handoff's step
fails (LV-4), a ``fired`` incident is marked owed (``alert_owed.mark_owed``) and its managers are told anyway, with
``OWED_NOTE``, through the notice path every dashboard alert takes (``alert_handoff.build_alert_notification_spec``,
the ``NotificationDispatcher``, the workspace's active managers): once for the incident, since a ``retry`` that
fails again tells nobody. A "no data" alert just raised is told to the same managers the same way, with
``NO_DATA_TITLE`` and ``NO_DATA_MESSAGE``: once per outage. A notice that cannot be sent is logged; nothing here
stops the tick.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard, DashboardFeedValue
from services.dashboards.feed_claims import Claimed
from services.dashboards.feed_run import DbWork, FeedOutcome
from services.dashboards.feeds.definition import Feed
from services.dashboards.telemetry.alert_handoff import (
    AlertNotificationSpec, build_alert_notification_spec, deliver_alert_notifications_own_session,
    execute_alert_transition_db,
)
from services.dashboards.telemetry.alert_handoff import active_workspace_managers
from services.dashboards.telemetry.alert_owed import incident_start, mark_owed, retry_due
from services.dashboards.telemetry.no_data import NoData, follow_source
from services.dashboards.telemetry.threshold_alerts import (
    ALERT_STATUS_FIRING, HEALTHY_OUTCOME_STATUSES, AlertTransition, evaluate_threshold_tick, gap_allowed,
)

logger = logging.getLogger(__name__)

KIND_FIRED = "fired"
OWED_NOTE = ("The {what} for this alert could not be opened, so this notice comes instead. It is tried again at the "
             "next checks while the alert fires.")
OWED_WHAT = {"create_task": "board task", "open_war_room": "war room"}
OWED_WHAT_DEFAULT = "handoff"
NO_DATA_TITLE = "[WARNING] No data: {key}"
NO_DATA_MESSAGE = ("The source of the feed {key} of the dashboard {dashboard} failed {failures} times in a row, so its "
                   "alert rule cannot be checked. A \"No data\" alert shows on the alerts page until the source answers "
                   "again.")
NO_DATA_STATUS = "warning"
Notifier = Callable[[AlertNotificationSpec], Any]


@dataclass(frozen=True)
class RunBefore:
    """What a feed's row said before its run was stored: its last good run's time, and its failed runs in a row."""

    good_at: Optional[datetime]
    failures: int


@dataclass(frozen=True)
class AlertWork:
    """What follows a settled run once its transaction has committed: a transition's handoff to run, a "no data"
    alert to tell."""

    transition: Optional[AlertTransition] = None
    no_data: Optional[NoData] = None


def run_before(row: DashboardFeedValue) -> RunBefore:
    """``RunBefore`` of ``row``, read before the run is stored."""
    return RunBefore(good_at=row.fetched_at, failures=int(row.failures or 0))


def feed_gap_allowed(feed: Feed) -> int:
    """The gap a live feed's breaches may have between good runs (``threshold_alerts.gap_allowed``), measured on its
    real cadence: its interval, or its claim's lease when that is longer, so a tick that runs late is no gap."""
    from services.dashboards.telemetry.ticker import telemetry_lease_seconds  # the ticker imports this module

    every = int(feed.every)
    return gap_allowed(every, telemetry_lease_seconds(every))


def evaluate_alerts(db: Session, *, row: DashboardFeedValue, feed: Feed, outcome: FeedOutcome, now: datetime,
                    before: RunBefore) -> Optional[AlertWork]:
    """The run's effect on its alert rule (module docstring), written on ``row`` and the alert's row; the work to
    do after the commit, or None."""
    transition = evaluate_threshold_tick(db, row=row, feed=feed, outcome=outcome, now=now,
                                         previous_good_at=before.good_at, previous_failures=before.failures,
                                         gap_allowed_seconds=feed_gap_allowed(feed))
    if transition is None and outcome.status in HEALTHY_OUTCOME_STATUSES:
        transition = retry_due(db, row, feed, outcome, now)
    no_data = follow_source(db, row, feed, outcome, now, before.failures)
    if transition is None and no_data is None:
        return None
    return AlertWork(transition=transition, no_data=no_data)


def still_firing(row: DashboardFeedValue, transition: AlertTransition) -> bool:
    """Whether the incident a ``fired`` or ``retry`` handoff is for still fires on ``row``: a rule edit, a purge or a
    dashboard change that committed after the run may have resolved it, and its handoff then opens nothing. A
    ``resolved`` transition's recovery notice always runs."""
    if transition.kind == "resolved":
        return True
    fired_at = row.alert_active_fired_at
    return (row.alert_status == ALERT_STATUS_FIRING and fired_at is not None
            and incident_start(fired_at) == incident_start(transition.starts_at))


def _run_handoff(db: Session, item: Claimed, transition: AlertTransition) -> Optional[AlertNotificationSpec]:
    """The handoff's database step, committed; the notice to send, or None when the dashboard or row is gone."""
    dashboard = db.get(Dashboard, item.dashboard_id)
    row = (db.query(DashboardFeedValue)
           .filter(DashboardFeedValue.workspace_id == item.workspace_id,
                   DashboardFeedValue.dashboard_id == item.dashboard_id,
                   DashboardFeedValue.feed_key == item.feed.key)
           .first())
    if dashboard is None or row is None or not still_firing(row, transition):
        return None
    _result, spec = execute_alert_transition_db(db, transition=transition, dashboard=dashboard, feed_row=row)
    db.commit()
    return spec


def owed_notice(db: Session, item: Claimed, transition: AlertTransition) -> Optional[AlertNotificationSpec]:
    """After a failed handoff: for a ``fired`` incident, mark it owed and answer the managers' notice with
    ``OWED_NOTE``, committed; None for any other transition (a failed retry or recovery tells nobody again)."""
    if transition.kind != KIND_FIRED:
        return None
    rule = transition.rule
    mark_owed(db, transition)
    note = OWED_NOTE.format(what=OWED_WHAT.get(rule.on_fire, OWED_WHAT_DEFAULT))
    spec = build_alert_notification_spec(db, workspace_id=item.workspace_id, dashboard_id=item.dashboard_id,
                                         rule=rule, observed=transition.observed, note=note)
    db.commit()
    return spec


def no_data_notice(db: Session, item: Claimed, event: NoData) -> AlertNotificationSpec:
    """The managers' notice of a "no data" alert just raised (module docstring). Writes nothing."""
    dashboard = db.get(Dashboard, item.dashboard_id)
    said = {"key": item.feed.key, "dashboard": dashboard.title if dashboard is not None else str(item.dashboard_id),
            "failures": event.failures}
    managers = active_workspace_managers(db, item.workspace_id)
    return AlertNotificationSpec(
        workspace_id=item.workspace_id, dashboard_id=item.dashboard_id,
        recipients=tuple(managers) if managers else (None,),
        title=NO_DATA_TITLE.format(**said), message=NO_DATA_MESSAGE.format(**said),
        status=NO_DATA_STATUS, severity=None,
    )


async def _no_data_spec(work: DbWork, item: Claimed, event: NoData) -> Optional[AlertNotificationSpec]:
    """``no_data_notice`` on a session of its own; None, logged, when it fails."""
    try:
        return await work(no_data_notice, item, event)
    except Exception:  # noqa: BLE001 — logged; a failed notice never breaks live telemetry ticks
        logger.exception("The no-data notice of feed %s could not be made", item.feed.key)
        return None


async def _handoff_or_owed(work: DbWork, item: Claimed, transition: AlertTransition) -> Optional[AlertNotificationSpec]:
    """The handoff's notice; when its step fails, the owed notice (``owed_notice``), or None when that fails too."""
    try:
        return await work(_run_handoff, item, transition)
    except Exception:  # noqa: BLE001 — logged; the incident is marked owed and its managers told below
        logger.exception("Telemetry alert handoff failed for feed %s", item.feed.key)
    try:
        return await work(owed_notice, item, transition)
    except Exception:  # noqa: BLE001 — logged; a failed notice never breaks live telemetry ticks
        logger.exception("Marking the alert handoff of feed %s owed failed", item.feed.key)
        return None


async def _send(notifier: Notifier, spec: Optional[AlertNotificationSpec], item: Claimed) -> None:
    """Send ``spec`` when there is one; a failure is logged."""
    if spec is None:
        return
    try:
        await notifier(spec)
    except Exception:  # noqa: BLE001 — logged; a failed notice never breaks live telemetry ticks
        logger.exception("Telemetry alert notice failed for feed %s", item.feed.key)


async def dispatch_alert_work(work: DbWork, item: Claimed, alert_work: AlertWork,
                              notifier: Optional[Notifier] = None) -> None:
    """Run what a settled run left to do (module docstring), each step on a session of its own, then send its
    notices. Never raises."""
    send = notifier or deliver_alert_notifications_own_session
    if alert_work.transition is not None:
        await _send(send, await _handoff_or_owed(work, item, alert_work.transition), item)
    if alert_work.no_data is not None:
        await _send(send, await _no_data_spec(work, item, alert_work.no_data), item)


__all__ = [
    "NO_DATA_MESSAGE", "NO_DATA_TITLE", "OWED_NOTE", "AlertWork", "RunBefore", "dispatch_alert_work",
    "evaluate_alerts", "feed_gap_allowed", "no_data_notice", "owed_notice", "run_before", "still_firing",
]
