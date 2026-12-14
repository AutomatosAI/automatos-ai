"""Feed-level threshold state machine and closed-loop alert handoff into Automatos alerts & Board Tasks."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Literal, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.core import BoardTask
from core.monitoring.automatos_alerts import Alert, AlertManagerPayload, _upsert_alert

Op = Literal["gt", "gte", "lt", "lte"]
AlertStatus = Literal["ok", "pending", "firing", "resolved"]
Transition = Optional[Literal["fire", "resolve"]]


@dataclass(frozen=True)
class ThresholdRule:
    """Declarative threshold and alert rule attached to a dashboard telemetry feed."""

    workspace_id: UUID
    dashboard_id: UUID
    feed_key: str
    query: str
    op: Op
    value: float
    for_seconds: int = 30
    cooldown_seconds: int = 300
    severity: Literal["warning", "critical"] = "critical"
    on_fire: Literal["notify", "create_task", "open_war_room"] = "open_war_room"
    token_budget_cap: int = 25000
    resolve_ticks: int = 2

    def fingerprint(self) -> str:
        """Workspace-scoped deterministic fingerprint preventing cross-workspace collisions."""
        raw = f"{self.workspace_id}:{self.dashboard_id}:{self.feed_key}:{self.op}:{self.value}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def breaches(self, observed: Optional[float]) -> bool:
        if observed is None:
            return False
        if self.op == "gt":
            return observed > self.value
        if self.op == "gte":
            return observed >= self.value
        if self.op == "lt":
            return observed < self.value
        if self.op == "lte":
            return observed <= self.value
        raise ValueError(f"Unsupported threshold operator: {self.op!r}")


@dataclass(frozen=True)
class AlertState:
    """Persistent per-feed alert evaluation state."""

    status: AlertStatus = "ok"
    pending_since: Optional[datetime] = None
    last_fired_at: Optional[datetime] = None
    clean_ticks: int = 0
    active_task_id: Optional[int] = None


def _cooldown_active(rule: ThresholdRule, state: AlertState, now: datetime) -> bool:
    if state.last_fired_at is None:
        return False
    return (now - state.last_fired_at).total_seconds() < rule.cooldown_seconds


def evaluate_threshold(
    rule: ThresholdRule,
    state: AlertState,
    observed: Optional[float],
    now: datetime,
) -> Tuple[AlertState, Transition]:
    """Advance alert state (`ok -> pending -> firing -> resolved`) with anti-flap and cooldown guards."""
    breached = rule.breaches(observed)
    if not breached:
        if state.status == "firing":
            clean = state.clean_ticks + 1
            if clean >= rule.resolve_ticks:
                return replace(state, status="resolved", pending_since=None, clean_ticks=0), "resolve"
            return replace(state, clean_ticks=clean), None
        return replace(state, status="ok", pending_since=None, clean_ticks=0), None

    if state.status == "firing":
        return replace(state, clean_ticks=0), None

    pending_since = state.pending_since if state.status == "pending" and state.pending_since else now
    elapsed = (now - pending_since).total_seconds()
    if elapsed >= rule.for_seconds and not _cooldown_active(rule, state, now):
        return replace(state, status="firing", pending_since=None, last_fired_at=now, clean_ticks=0), "fire"
    return replace(state, status="pending", pending_since=pending_since, clean_ticks=0), None


def build_alertmanager_payload(
    rule: ThresholdRule,
    status: Literal["firing", "resolved"],
    observed: float,
    now: datetime,
    *,
    starts_at: Optional[datetime] = None,
    window_seconds: int = 300,
) -> AlertManagerPayload:
    """Build an AlertManagerPayload compatible with core's `POST /api/alerts/ingest`."""
    started = starts_at or now
    window_start = (now - timedelta(seconds=window_seconds)).isoformat()
    window_end = now.isoformat()
    dashboard_url = f"/dashboards/{rule.dashboard_id}"
    labels = {
        "alertname": f"dashboard_feed_{rule.feed_key}",
        "severity": rule.severity,
        "workspace_id": str(rule.workspace_id),
        "dashboard_id": str(rule.dashboard_id),
        "feed_key": rule.feed_key,
    }
    annotations = {
        "summary": f"{rule.feed_key} {rule.op} {rule.value} (observed {observed})",
        "query": rule.query,
        "observed_value": str(observed),
        "threshold": str(rule.value),
        "window_start": window_start,
        "window_end": window_end,
        "dashboard_url": dashboard_url,
        "token_budget_cap": str(rule.token_budget_cap),
    }
    alert = Alert(
        status=status,
        labels=labels,
        annotations=annotations,
        startsAt=started.isoformat(),
        endsAt=window_end if status == "resolved" else None,
        generatorURL=dashboard_url,
        fingerprint=rule.fingerprint(),
    )
    return AlertManagerPayload(status=status, receiver=rule.on_fire, alerts=[alert])


def _build_investigation_task(
    rule: ThresholdRule, fp: str, observed: float, now: datetime, window_seconds: int
) -> BoardTask:
    window_start = (now - timedelta(seconds=window_seconds)).isoformat()
    window_end = now.isoformat()
    dashboard_url = f"/dashboards/{rule.dashboard_id}"
    return BoardTask(
        workspace_id=rule.workspace_id,
        title=f"[{rule.severity.upper()}] Investigate {rule.feed_key} threshold breach",
        description=(
            f"Feed `{rule.feed_key}` observed `{observed}` ({rule.op} `{rule.value}`).\n"
            f"Query: `{rule.query}`\nWindow: {window_start} .. {window_end}\nDashboard: {dashboard_url}"
        ),
        status="inbox",
        priority="high" if rule.severity == "critical" else "medium",
        source_type="alert",
        source_id=fp,
        created_by_type="system",
        created_by_id="dashboard_threshold_alert",
        planning_data={
            "alert_handoff": {
                "fingerprint": fp,
                "dashboard_id": str(rule.dashboard_id),
                "dashboard_url": dashboard_url,
                "feed_key": rule.feed_key,
                "query": rule.query,
                "threshold": rule.value,
                "observed_value": observed,
                "window_start": window_start,
                "window_end": window_end,
                "on_fire": rule.on_fire,
                "token_budget_cap": rule.token_budget_cap,
            }
        },
    )


def open_or_reuse_tile_investigation(
    db: Session,
    rule: ThresholdRule,
    observed: float,
    now: datetime,
    *,
    window_seconds: int = 300,
) -> Tuple[BoardTask, bool]:
    """Create or reuse an open investigation BoardTask for a breaching tile (idempotent by fingerprint)."""
    fp = rule.fingerprint()
    existing = (
        db.query(BoardTask)
        .filter(
            BoardTask.workspace_id == rule.workspace_id,
            BoardTask.source_type == "alert",
            BoardTask.source_id == fp,
            BoardTask.status.notin_(("done", "cancelled")),
        )
        .first()
    )
    if existing is not None:
        return existing, False
    task = _build_investigation_task(rule, fp, observed, now, window_seconds)
    db.add(task)
    db.flush()
    return task, True


def dispatch_threshold_transition(
    db: Session,
    rule: ThresholdRule,
    state: AlertState,
    transition: Transition,
    observed: float,
    now: datetime,
    *,
    window_seconds: int = 300,
) -> Tuple[AlertState, Dict[str, Any]]:
    """Route a threshold transition into `infrastructure_alerts` and (on fire) an investigation task."""
    if transition is None:
        return state, {"transition": None}

    alert_status: Literal["firing", "resolved"] = "firing" if transition == "fire" else "resolved"
    payload = build_alertmanager_payload(
        rule, alert_status, observed, now, starts_at=state.last_fired_at or now, window_seconds=window_seconds
    )
    for alert in payload.alerts:
        _upsert_alert(db, alert, payload.receiver)

    if transition == "fire":
        task, created = open_or_reuse_tile_investigation(db, rule, observed, now, window_seconds=window_seconds)
        db.flush()
        return replace(state, active_task_id=task.id), {
            "transition": "fire",
            "fingerprint": rule.fingerprint(),
            "task_id": task.id,
            "task_created": created,
            "annotations": json.loads(json.dumps(payload.alerts[0].annotations)),
        }

    db.flush()
    return replace(state, active_task_id=None), {
        "transition": "resolve",
        "fingerprint": rule.fingerprint(),
    }
