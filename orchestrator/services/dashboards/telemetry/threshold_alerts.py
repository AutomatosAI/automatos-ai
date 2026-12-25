"""PRD-308 §5.4 (Wave 3): feed-level threshold evaluator & anti-flap alert state machine.

State transitions persisted on ``dashboard_feed_values``:
* ``ok -> pending`` on first breach (records ``alert_pending_since = now``).
* ``pending -> firing`` once ``elapsed >= for_seconds`` and ``now >= alert_cooldown_until``:
  sets ``alert_active_fired_at = now``, ``alert_cooldown_until = now + cooldown_seconds``,
  clears ``alert_pending_since``, and performs an internal workspace-scoped upsert into
  ``infrastructure_alerts`` (never HTTP loopback).
* ``firing -> resolved`` after ``resolve_ticks`` consecutive clean ticks (default 2):
  upserts ``status='resolved'`` with the EXACT preserved ``alert_active_fired_at`` as ``starts_at``
  so ``UNIQUE(fingerprint, starts_at)`` updates the single row (``COUNT(*) == 1``), then clears
  ``alert_active_fired_at`` while keeping ``alert_cooldown_until`` independent.
* An empty answer is clean (PRD-300 dashboards review, LV-5): a good run (``ok`` or ``partial``) whose query answered
  no series at all (``adapters.EMPTY_KEY``), as an ordinary PromQL comparison such as ``rate(x[5m]) > 0`` answers
  while all is well, has nothing past the threshold. It clears a pending breach and counts toward resolving a firing
  alert, as a value within the threshold does; it used to be skipped, so such an alert, once firing, never resolved.
  A good run whose samples were there but none of them a usable number (NaN, or text that does not read as one)
  changes nothing, as before. A sample of +Inf or -Inf is a value (``adapters.INFINITE_KEY``): it is compared with the
  threshold like any other, and written as ``+Inf`` / ``-Inf`` wherever JSON holds it (``json_observed``).
* A gap starts the pending time afresh (LV-5): a breach is pending from now when ``PENDING_GAP_FAILURES`` or more
  failed runs came right before it (``previous_failures``), or when its last good run (``previous_good_at``, which
  the ticker reads before it stores the run) came longer ago than ``gap_allowed_seconds``: the ticker gives
  ``PENDING_GAP_INTERVALS`` of the feed's real cadence (its interval, or its claim's lease when that is longer), so a
  tick that runs late under load is never a gap. So one breach, a long stretch with no good run, and one breach
  never fire at once. An evaluation with no ``previous_good_at`` (a run with none before it) measures no wall gap.
* Outage safety: when a feed tick has status ``failed``, ``unavailable``, or ``not_connected``,
  the evaluator is a strict no-op (never fires, never increments ``alert_clean_ticks``): a failed run is neither a
  breach nor clean. ``telemetry.no_data`` tells the managers when the source stays down.
* Delete / edit safety: removing a firing alert rule, deleting a dashboard, or force-deleting a
  datasource emits a ``resolved`` upsert carrying the preserved ``alert_active_fired_at``, and resolves the feed's
  "no data" alert (``telemetry.no_data``) if one fires.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.models.dashboards import DashboardFeedValue
from core.monitoring.automatos_alerts import upsert_workspace_alert
from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL, FeedOutcome
from services.dashboards.feeds.definition import (
    ALERT_DEFAULT_COOLDOWN_SECONDS,
    ALERT_DEFAULT_RESOLVE_TICKS,
    ALERT_DEFAULT_TOKEN_BUDGET_CAP,
    Feed,
)
from services.dashboards.telemetry.adapters import EMPTY_KEY, INF_DOWN, INF_UP, INFINITE_KEY, VALUES_KEY

ALERT_STATUS_OK = "ok"
ALERT_STATUS_PENDING = "pending"
ALERT_STATUS_FIRING = "firing"
ALERT_STATUS_RESOLVED = "resolved"
HEALTHY_OUTCOME_STATUSES = frozenset({STATUS_OK, STATUS_PARTIAL})
INFINITIES = {INF_UP: math.inf, INF_DOWN: -math.inf}
LOWER_OPS = ("lt", "lte")
# A breach after a gap is pending afresh (module docstring): a gap is more than this many of the feed's intervals since
# its last good run. Three let one failed run fall between two breaching ones, since the good run after it comes two
# intervals on (the failed run's own, then its backoff of one interval: ``feed_claims.backoff_seconds``), and leave an
# interval for a tick that comes late (``DASHBOARD_TELEMETRY_TICK_SECONDS``, and at most 10 feeds of one workspace in
# a tick). Two failed runs in a row put the next good run four intervals on: nothing is known of what came between,
# so the breach waits its ``for_seconds`` again.
PENDING_GAP_INTERVALS = 3
# The annotations of an incident's alert row that say its handoff (alert_owed): written owed, tried once, in the
# fire's own transaction, so a handoff that never runs (the process stopped before it) is still tried again.
HANDOFF_OWED = "handoff_owed"
HANDOFF_ATTEMPTS = "handoff_attempts"
# Failed runs in a row before a breach that make it pending afresh: one failed run between breaches keeps the time.
PENDING_GAP_FAILURES = 2


@dataclass(frozen=True)
class ThresholdRule:
    """Validated alert rule bound to one workspace dashboard feed."""

    workspace_id: UUID
    dashboard_id: UUID
    feed_key: str
    op: str
    value: float
    for_seconds: int
    cooldown_seconds: int = ALERT_DEFAULT_COOLDOWN_SECONDS
    resolve_ticks: int = ALERT_DEFAULT_RESOLVE_TICKS
    severity: str = "critical"
    on_fire: str = "notify"
    token_budget_cap: int = ALERT_DEFAULT_TOKEN_BUDGET_CAP
    summary: str = ""
    query: str = ""

    @property
    def fingerprint(self) -> str:
        return fingerprint_for(self.workspace_id, self.dashboard_id, self.feed_key, self.op, self.value)

    @classmethod
    def from_feed(cls, workspace_id: Any, dashboard_id: Any, feed: Feed) -> Optional["ThresholdRule"]:
        if not feed.alert:
            return None
        alert = feed.alert
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        dash_uuid = dashboard_id if isinstance(dashboard_id, UUID) else UUID(str(dashboard_id))
        return cls(
            workspace_id=ws_uuid,
            dashboard_id=dash_uuid,
            feed_key=feed.key,
            op=str(alert["op"]),
            value=float(alert["value"]),
            for_seconds=int(alert["for_seconds"]),
            cooldown_seconds=int(alert.get("cooldown_seconds", ALERT_DEFAULT_COOLDOWN_SECONDS)),
            resolve_ticks=int(alert.get("resolve_ticks", ALERT_DEFAULT_RESOLVE_TICKS)),
            severity=str(alert.get("severity", "critical")),
            on_fire=str(alert.get("on_fire", "notify")),
            token_budget_cap=int(alert.get("token_budget_cap", ALERT_DEFAULT_TOKEN_BUDGET_CAP)),
            summary=str(alert.get("summary") or f"Dashboard feed '{feed.key}' breached {alert['op']} {alert['value']}"),
            query=str(feed.source.get("query") or ""),
        )


@dataclass(frozen=True)
class AlertTransition:
    """Result returned when a threshold tick transitions into ``fired`` or ``resolved``."""

    kind: str  # "fired" | "resolved"
    rule: ThresholdRule
    observed: Optional[float]
    starts_at: datetime
    at: datetime
    alert_id: Optional[int] = None


def fingerprint_for(workspace_id: Any, dashboard_id: Any, feed_key: str, op: str, value: float) -> str:
    """Deterministic workspace-scoped 16-char alert fingerprint."""
    raw = f"{workspace_id}:{dashboard_id}:{feed_key}:{op}:{float(value):.6g}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _as_utc(ts: Optional[datetime]) -> Optional[datetime]:
    if ts is None:
        return None
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _latest_point_y(points: Any) -> Optional[float]:
    if not isinstance(points, list):
        return None
    for item in reversed(points):
        if isinstance(item, Mapping):
            val = _finite_float(item.get("y"))
            if val is not None:
                return val
    return None


def _worst(vals: Sequence[float], op: Optional[str]) -> Optional[float]:
    """The value furthest past a threshold in ``op``'s direction: the least for ``lt``/``lte``, else the most."""
    if not vals:
        return None
    return min(vals) if op in LOWER_OPS else max(vals)


def _infinities(marks: Any) -> List[float]:
    """The infinite values ``adapters.INFINITE_KEY`` marks (a list of marks, or one mark), as floats."""
    listed = marks if isinstance(marks, list) else [marks]
    return [INFINITIES[mark] for mark in listed if isinstance(mark, str) and mark in INFINITIES]


def _worst_of_values(values: Any, infinite: List[float], op: Optional[str]) -> Optional[float]:
    """The worst value of an answer's every series (``adapters.VALUES_KEY``, and its infinite ones), or None."""
    if not isinstance(values, list):
        return None
    return _worst([v for v in (_finite_float(item) for item in values) if v is not None] + infinite, op)


def _series_newest(entry: Any) -> Optional[float]:
    """A series' newest usable value: its infinite mark when its newest sample was infinite, else its last point."""
    if not isinstance(entry, Mapping):
        return None
    marked = _infinities(entry.get(INFINITE_KEY))
    return marked[0] if marked else _latest_point_y(entry.get("points"))


def extract_observed_value(data: Optional[Mapping[str, Any]], *, op: Optional[str] = None) -> Optional[float]:
    """Extract scalar numeric observation; aggregates multi-series by worst-case direction for ``op``: a ``value``
    whose query answered several series (``adapters.VALUES_KEY``) and a ``series`` shape alike, one whose query answered
    more series than its chart is given included (``adapters.VALUES_KEY`` again). +Inf and -Inf
    (``adapters.INFINITE_KEY``) are values; None when the data holds no usable number."""
    if not isinstance(data, Mapping):
        return None
    infinite = _infinities(data.get(INFINITE_KEY))
    worst = _worst_of_values(data.get(VALUES_KEY), infinite, op)
    if worst is not None:
        return worst
    direct = _finite_float(data.get("value"))
    if direct is not None:
        return direct
    if infinite:
        return _worst(infinite, op)
    from_points = _latest_point_y(data.get("points"))
    if from_points is not None:
        return from_points
    series = data.get("series")
    if isinstance(series, list) and series:
        return _worst([v for v in (_series_newest(entry) for entry in series) if v is not None], op)
    return None


def answered_empty(data: Any) -> bool:
    """Whether a good run's data says its query answered no series at all (``adapters.EMPTY_KEY``)."""
    return isinstance(data, Mapping) and data.get(EMPTY_KEY) is True


def json_observed(observed: Optional[float]) -> Any:
    """An observed value as JSON holds it: the number, or ``+Inf`` / ``-Inf`` for an infinite one, or None."""
    if observed is None or math.isfinite(observed):
        return observed
    return INF_UP if observed > 0 else INF_DOWN


def _is_breached(observed: float, op: str, threshold: float) -> bool:
    if op == "gt":
        return observed > threshold
    if op == "gte":
        return observed >= threshold
    if op == "lt":
        return observed < threshold
    if op == "lte":
        return observed <= threshold
    return False


def breaches(rule: ThresholdRule, observed: Optional[float]) -> bool:
    """Whether ``observed`` is a usable value past the rule's threshold."""
    return observed is not None and _is_breached(observed, rule.op, rule.value)


def _alert_labels(rule: ThresholdRule) -> Dict[str, Any]:
    return {
        "alertname": f"dashboard_feed_{rule.feed_key}",
        "workspace_id": str(rule.workspace_id),
        "dashboard_id": str(rule.dashboard_id),
        "feed_key": rule.feed_key,
        "severity": rule.severity,
        "source": "dashboard_threshold",
    }


def _alert_annotations(rule: ThresholdRule, observed: Optional[float], reason: Optional[str] = None) -> Dict[str, Any]:
    return {
        "summary": reason or rule.summary,
        "dashboard_id": str(rule.dashboard_id),
        "feed_key": rule.feed_key,
        "op": rule.op,
        "threshold": rule.value,
        "observed_value": json_observed(observed),
        "on_fire": rule.on_fire,
        "query": rule.query,
    }


def _fire_row(db: Session, row: DashboardFeedValue, rule: ThresholdRule, observed: float, now: datetime) -> AlertTransition:
    row.alert_status = ALERT_STATUS_FIRING
    row.alert_active_fired_at = now
    row.alert_cooldown_until = now + timedelta(seconds=rule.cooldown_seconds)
    row.alert_pending_since = None
    row.alert_clean_ticks = 0
    alert_id = upsert_workspace_alert(
        db,
        workspace_id=rule.workspace_id,
        fingerprint=rule.fingerprint,
        alertname=f"dashboard_feed_{rule.feed_key}",
        severity=rule.severity,
        status="firing",
        starts_at=now,
        service=rule.feed_key,
        labels=_alert_labels(rule),
        annotations={**_alert_annotations(rule, observed), HANDOFF_OWED: True, HANDOFF_ATTEMPTS: 1},
        generator_url=f"/dashboards/{rule.dashboard_id}",
        raw_payload={"observed": json_observed(observed), "threshold": rule.value, "op": rule.op},
    )
    return AlertTransition(kind="fired", rule=rule, observed=observed, starts_at=now, at=now, alert_id=alert_id)


def _resolve_row(
    db: Session, row: DashboardFeedValue, rule: ThresholdRule, observed: Optional[float], now: datetime
) -> AlertTransition:
    starts_at = _as_utc(row.alert_active_fired_at) or now
    alert_id = upsert_workspace_alert(
        db,
        workspace_id=rule.workspace_id,
        fingerprint=rule.fingerprint,
        alertname=f"dashboard_feed_{rule.feed_key}",
        severity=rule.severity,
        status="resolved",
        starts_at=starts_at,
        ends_at=now,
        service=rule.feed_key,
        labels=_alert_labels(rule),
        annotations=_alert_annotations(rule, observed),
        generator_url=f"/dashboards/{rule.dashboard_id}",
        raw_payload={"observed": json_observed(observed), "threshold": rule.value, "op": rule.op, "resolved": True},
    )
    row.alert_status = ALERT_STATUS_RESOLVED
    row.alert_active_fired_at = None
    row.alert_pending_since = None
    row.alert_clean_ticks = 0
    return AlertTransition(kind="resolved", rule=rule, observed=observed, starts_at=starts_at, at=now, alert_id=alert_id)


def _handle_breach(
    db: Session, row: DashboardFeedValue, rule: ThresholdRule, observed: float, now: datetime
) -> Optional[AlertTransition]:
    row.alert_clean_ticks = 0
    if row.alert_status == ALERT_STATUS_FIRING:
        return None
    cooldown_until = _as_utc(row.alert_cooldown_until)
    if cooldown_until is not None and now < cooldown_until:
        return None
    pending_since = _as_utc(row.alert_pending_since)
    if pending_since is None:
        row.alert_pending_since = now
        pending_since = now
    if (now - pending_since).total_seconds() >= rule.for_seconds:
        return _fire_row(db, row, rule, observed, now)
    row.alert_status = ALERT_STATUS_PENDING
    return None


def _handle_clean(
    db: Session, row: DashboardFeedValue, rule: ThresholdRule, observed: Optional[float], now: datetime
) -> Optional[AlertTransition]:
    row.alert_pending_since = None
    if row.alert_status == ALERT_STATUS_FIRING:
        row.alert_clean_ticks = int(row.alert_clean_ticks or 0) + 1
        if row.alert_clean_ticks >= rule.resolve_ticks:
            return _resolve_row(db, row, rule, observed, now)
        return None
    row.alert_clean_ticks = 0
    if row.alert_status in (None, ALERT_STATUS_PENDING):
        row.alert_status = ALERT_STATUS_OK
    return None


def _clear_pending_after_gap(
    row: DashboardFeedValue,
    previous_good_at: Optional[datetime],
    now: datetime,
    *,
    previous_failures: int,
    gap_allowed_seconds: int,
) -> None:
    """Clear a pending breach's start after a gap (module docstring), so the breach now is pending from now."""
    if row.alert_pending_since is None:
        return
    if previous_failures >= PENDING_GAP_FAILURES:
        row.alert_pending_since = None
        return
    last_good = _as_utc(previous_good_at)
    if last_good is not None and (now - last_good).total_seconds() > gap_allowed_seconds:
        row.alert_pending_since = None


def gap_allowed(every: Optional[int], cadence_seconds: Optional[int] = None) -> int:
    """The longest stretch since the last good run that is not a gap: ``PENDING_GAP_INTERVALS`` of the feed's real
    cadence, its interval or ``cadence_seconds`` (the ticker's lease) when that is longer."""
    return PENDING_GAP_INTERVALS * max(1, int(every or 1), int(cadence_seconds or 0))


def evaluate_threshold_tick(
    db: Session,
    *,
    row: DashboardFeedValue,
    feed: Feed,
    outcome: FeedOutcome,
    now: datetime,
    previous_good_at: Optional[datetime] = None,
    previous_failures: int = 0,
    gap_allowed_seconds: Optional[int] = None,
) -> Optional[AlertTransition]:
    """Evaluate one settled telemetry tick against ``feed.alert``; persists state onto ``row``. ``previous_good_at``
    is when the feed's last good run before this one was (the row's ``fetched_at`` before this run is stored) and
    ``previous_failures`` its failed runs in a row before this one: a breach after a gap is pending afresh;
    ``gap_allowed_seconds`` defaults to ``gap_allowed(feed.every)``. A good run that answered no series is clean; one whose samples
    held no usable number changes nothing (module docstring)."""
    rule = ThresholdRule.from_feed(row.workspace_id, row.dashboard_id, feed)
    if rule is None:
        return None
    # Outage safety: never fire and never increment alert_clean_ticks on non-ok ticks.
    if outcome.status not in HEALTHY_OUTCOME_STATUSES:
        return None
    observed = extract_observed_value(outcome.data, op=rule.op)
    if observed is None and not answered_empty(outcome.data):
        return None  # samples were there, but none a usable number: neither a breach nor clean
    moment = _as_utc(now) or datetime.now(timezone.utc)
    if observed is not None and _is_breached(observed, rule.op, rule.value):
        allowed = gap_allowed_seconds if gap_allowed_seconds is not None else gap_allowed(feed.every)
        _clear_pending_after_gap(row, previous_good_at, moment, previous_failures=previous_failures,
                                 gap_allowed_seconds=allowed)
        return _handle_breach(db, row, rule, observed, moment)
    return _handle_clean(db, row, rule, observed, moment)


def _find_firing_alert(db: Session, row: DashboardFeedValue, starts_at: datetime):
    return db.execute(
        text(
            """
            SELECT fingerprint, alertname, severity, service, labels, annotations
            FROM infrastructure_alerts
            WHERE workspace_id = CAST(:workspace_id AS uuid)
              AND status = 'firing'
              AND starts_at = :starts_at
              AND labels->>'dashboard_id' = :dashboard_id
              AND labels->>'feed_key' = :feed_key
            LIMIT 1
            """
        ),
        {
            "workspace_id": str(row.workspace_id),
            "starts_at": starts_at,
            "dashboard_id": str(row.dashboard_id),
            "feed_key": row.feed_key,
        },
    ).fetchone()


def resolve_firing_alert_row(
    db: Session,
    row: DashboardFeedValue,
    now: datetime,
    *,
    reason: str = "Alert rule removed or dashboard deleted.",
) -> bool:
    """Resolve any firing ``infrastructure_alerts`` row linked to ``row`` when deleted/reset, its "no data" alert
    too (``no_data.resolve_no_data``), whatever the rule's state; True when a threshold alert was resolved."""
    from services.dashboards.telemetry.no_data import resolve_no_data

    moment = _as_utc(now) or datetime.now(timezone.utc)
    resolve_no_data(db, row.workspace_id, row.dashboard_id, row.feed_key, moment, reason)
    if row.alert_status != ALERT_STATUS_FIRING or row.alert_active_fired_at is None:
        return False
    starts_at = _as_utc(row.alert_active_fired_at)
    existing = _find_firing_alert(db, row, starts_at)
    if existing is not None:
        annotations = dict(existing.annotations) if isinstance(existing.annotations, dict) else {}
        annotations["resolve_reason"] = reason
        upsert_workspace_alert(
            db,
            workspace_id=row.workspace_id,
            fingerprint=existing.fingerprint,
            alertname=existing.alertname,
            severity=existing.severity,
            status="resolved",
            starts_at=starts_at,
            ends_at=moment,
            service=existing.service,
            labels=existing.labels if isinstance(existing.labels, dict) else {},
            annotations=annotations,
            generator_url=f"/dashboards/{row.dashboard_id}",
            raw_payload={"resolved": True, "reason": reason},
        )
    row.alert_status = ALERT_STATUS_RESOLVED
    row.alert_active_fired_at = None
    row.alert_pending_since = None
    row.alert_clean_ticks = 0
    return existing is not None


__all__ = [
    "ALERT_STATUS_FIRING", "ALERT_STATUS_OK", "ALERT_STATUS_PENDING", "ALERT_STATUS_RESOLVED",
    "HANDOFF_ATTEMPTS", "HANDOFF_OWED", "PENDING_GAP_FAILURES", "PENDING_GAP_INTERVALS",
    "AlertTransition", "ThresholdRule", "answered_empty", "breaches", "evaluate_threshold_tick", "gap_allowed",
    "extract_observed_value", "fingerprint_for", "json_observed", "resolve_firing_alert_row",
]
