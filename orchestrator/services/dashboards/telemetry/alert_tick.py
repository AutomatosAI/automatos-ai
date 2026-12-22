"""PRD-300 dashboards review, package 5: what a settled live run does to the alert rule that watches its feed, and
the work that follows once the run's transaction has committed.

``evaluate_alerts`` runs in the run's own transaction (``ticker._settle_if_current``), after the run is stored:

* the threshold (``threshold_alerts.evaluate_threshold_tick``), given when the feed's last good run was, read from
  the row before the store (``RunBefore``), so a breach after a gap is pending afresh;
* when that changes no state, a handoff owed after a failure (``alert_owed.retry_due``).

It answers the ``AlertWork`` the ticker hands to ``dispatch_alert_work`` after the commit. That runs the handoff
(``alert_handoff.execute_alert_transition_db``) in a step of its own, then sends its notice. When the handoff's step
fails (LV-4), a ``fired`` incident is marked owed (``alert_owed.mark_owed``) and its managers are told anyway, with
``OWED_NOTE``, through the notice path every dashboard alert takes (``alert_handoff.build_alert_notification_spec``,
the ``NotificationDispatcher``, the workspace's active managers): once for the incident, since a ``retry`` that
fails again tells nobody. A notice that cannot be sent is logged; nothing here stops the tick.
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
from services.dashboards.telemetry.alert_owed import mark_owed, retry_due
from services.dashboards.telemetry.threshold_alerts import (
    HEALTHY_OUTCOME_STATUSES, AlertTransition, evaluate_threshold_tick,
)

logger = logging.getLogger(__name__)

KIND_FIRED = "fired"
OWED_NOTE = ("The {what} for this alert could not be opened, so this notice comes instead. It is tried again at the "
             "next checks while the alert fires.")
OWED_WHAT = {"create_task": "board task", "open_war_room": "war room"}
OWED_WHAT_DEFAULT = "handoff"
Notifier = Callable[[AlertNotificationSpec], Any]


@dataclass(frozen=True)
class RunBefore:
    """What a feed's row said before its run was stored: its last good run's time, and its failed runs in a row."""

    good_at: Optional[datetime]
    failures: int


@dataclass(frozen=True)
class AlertWork:
    """What follows a settled run once its transaction has committed: a transition's handoff to run."""

    transition: Optional[AlertTransition] = None


def run_before(row: DashboardFeedValue) -> RunBefore:
    """``RunBefore`` of ``row``, read before the run is stored."""
    return RunBefore(good_at=row.fetched_at, failures=int(row.failures or 0))


def evaluate_alerts(db: Session, *, row: DashboardFeedValue, feed: Feed, outcome: FeedOutcome, now: datetime,
                    before: RunBefore) -> Optional[AlertWork]:
    """The run's effect on its alert rule (module docstring), written on ``row`` and the alert's row; the work to
    do after the commit, or None."""
    transition = evaluate_threshold_tick(db, row=row, feed=feed, outcome=outcome, now=now,
                                         previous_good_at=before.good_at)
    if transition is None and outcome.status in HEALTHY_OUTCOME_STATUSES:
        transition = retry_due(db, row, feed, outcome, now)
    return AlertWork(transition=transition) if transition is not None else None


def _run_handoff(db: Session, item: Claimed, transition: AlertTransition) -> Optional[AlertNotificationSpec]:
    """The handoff's database step, committed; the notice to send, or None when the dashboard or row is gone."""
    dashboard = db.get(Dashboard, item.dashboard_id)
    row = (db.query(DashboardFeedValue)
           .filter(DashboardFeedValue.workspace_id == item.workspace_id,
                   DashboardFeedValue.dashboard_id == item.dashboard_id,
                   DashboardFeedValue.feed_key == item.feed.key)
           .first())
    if dashboard is None or row is None:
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


__all__ = [
    "OWED_NOTE", "AlertWork", "RunBefore", "dispatch_alert_work", "evaluate_alerts", "owed_notice", "run_before",
]
