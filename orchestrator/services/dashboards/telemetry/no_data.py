"""PRD-300 dashboards review (LV-7): a live source that stays down raises a "no data" alert, told once per outage.

A failed run is neither a breach nor clean (``threshold_alerts``), so while a rule's source was down the rule was
never evaluated, and nobody heard of it. Now, after ``config.DASHBOARD_ALERT_NO_DATA_AFTER_FAILURES`` failed runs in
a row of a feed an alert rule watches (``row.failures``, which ``feed_claims.store_outcome`` counts and a good run sets
back to 0):

* a "no data" alert fires on the workspace's ``infrastructure_alerts``: status ``firing``, the word every reader of
  the table already knows (the alerts page and its firing count, the menu's count, the monitoring tool), severity
  ``warning``, a fingerprint of its own for the feed (``no_data_fingerprint``), and the label ``alert_kind``
  ``no_data`` (``NO_DATA_KIND``), which the alerts page shows as "No data" instead of "firing";
* the dashboard's managers are told once, through the notice path of every dashboard alert (``alert_tick``).

Only the run that reaches the count raises it (fewer failures before that run, as many or more after it), so one
outage is told once, never at each tick. The next good run resolves it (``follow_source``, when the run before it had
failed), and so do the rule's removal, a definition change, a datasource change and the dashboard's deletion
(``threshold_alerts.resolve_firing_alert_row`` calls ``resolve_no_data``). The threshold alert keeps its own state
meanwhile: a firing alert stays firing, a pending one pending. ``infrastructure_alerts`` is not an audited table
(``core.workspaces.audit_watched``), so the resolve is plain SQL.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from core.models.dashboards import DashboardFeedValue
from core.monitoring.automatos_alerts import upsert_workspace_alert
from services.dashboards.feed_run import FeedOutcome
from services.dashboards.feeds.definition import Feed
from services.dashboards.telemetry.threshold_alerts import HEALTHY_OUTCOME_STATUSES, ThresholdRule

KIND_LABEL = "alert_kind"
NO_DATA_KIND = "no_data"
NO_DATA_SEVERITY = "warning"
FINGERPRINT_LENGTH = 16
SUMMARY = ("No data: the source of the feed {key} failed {failures} times in a row, so its alert rule cannot be "
           "checked until it answers again.")
BACK = "The source answered again."

_RESOLVE = text(
    """
    UPDATE infrastructure_alerts
    SET status = 'resolved', ends_at = :now, resolved_at = NOW(), updated_at = NOW(),
        annotations = COALESCE(annotations, CAST('{}' AS jsonb)) || CAST(:patch AS jsonb)
    WHERE workspace_id = CAST(:workspace_id AS uuid) AND status = 'firing'
      AND labels->>'dashboard_id' = :dashboard_id AND labels->>'feed_key' = :feed_key
      AND labels->>'alert_kind' = :kind
    """
)


@dataclass(frozen=True)
class NoData:
    """A "no data" alert just raised: the rule whose source is down, its failed runs in a row, and when."""

    rule: ThresholdRule
    failures: int
    at: datetime


def no_data_after() -> int:
    """How many failed runs in a row raise "no data" (``config.DASHBOARD_ALERT_NO_DATA_AFTER_FAILURES``, at least 1)."""
    return max(1, int(config.DASHBOARD_ALERT_NO_DATA_AFTER_FAILURES))


def no_data_fingerprint(workspace_id: Any, dashboard_id: Any, feed_key: str) -> str:
    """The workspace-scoped fingerprint of a feed's "no data" alert: one per feed, whatever its rule's threshold."""
    raw = f"{workspace_id}:{dashboard_id}:{feed_key}:{NO_DATA_KIND}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:FINGERPRINT_LENGTH]


def _labels(rule: ThresholdRule) -> Dict[str, Any]:
    return {"alertname": f"dashboard_feed_{rule.feed_key}_no_data", "workspace_id": str(rule.workspace_id),
            "dashboard_id": str(rule.dashboard_id), "feed_key": rule.feed_key, "severity": NO_DATA_SEVERITY,
            "source": "dashboard_threshold", KIND_LABEL: NO_DATA_KIND}


def _raise(db: Session, rule: ThresholdRule, failures: int, now: datetime) -> None:
    """Write the firing "no data" alert of the rule's feed, started ``now``."""
    labels = _labels(rule)
    upsert_workspace_alert(
        db, workspace_id=rule.workspace_id,
        fingerprint=no_data_fingerprint(rule.workspace_id, rule.dashboard_id, rule.feed_key),
        alertname=labels["alertname"], severity=NO_DATA_SEVERITY, status="firing", starts_at=now,
        service=rule.feed_key, labels=labels,
        annotations={"summary": SUMMARY.format(key=rule.feed_key, failures=failures),
                     "dashboard_id": str(rule.dashboard_id), "feed_key": rule.feed_key, "failures": failures,
                     "query": rule.query},
        generator_url=f"/dashboards/{rule.dashboard_id}",
        raw_payload={KIND_LABEL: NO_DATA_KIND, "failures": failures},
    )


def resolve_no_data(db: Session, workspace_id: Any, dashboard_id: Any, feed_key: str, now: datetime,
                    reason: str) -> int:
    """Resolve the feed's firing "no data" alerts, with ``reason``; answers how many there were."""
    found = db.execute(_RESOLVE, {
        "now": now, "patch": json.dumps({"resolve_reason": reason}), "workspace_id": str(workspace_id),
        "dashboard_id": str(dashboard_id), "feed_key": str(feed_key), "kind": NO_DATA_KIND,
    })
    return int(found.rowcount or 0)


def follow_source(db: Session, row: DashboardFeedValue, feed: Feed, outcome: FeedOutcome, now: datetime,
                  failures_before: int) -> Optional[NoData]:
    """After a run of a watched feed is stored on ``row``: raise "no data" when this run reached the count (module
    docstring) and answer it, so its managers are told; resolve it after a good run that follows failures."""
    rule = ThresholdRule.from_feed(row.workspace_id, row.dashboard_id, feed)
    if rule is None:
        return None
    if outcome.status in HEALTHY_OUTCOME_STATUSES:
        if failures_before > 0:
            resolve_no_data(db, row.workspace_id, row.dashboard_id, row.feed_key, now, BACK)
        return None
    failures = int(row.failures or 0)
    if not failures_before < no_data_after() <= failures:
        return None
    _raise(db, rule, failures, now)
    return NoData(rule=rule, failures=failures, at=now)


__all__ = [
    "KIND_LABEL", "NO_DATA_KIND", "NoData", "follow_source", "no_data_after", "no_data_fingerprint",
    "resolve_no_data",
]
