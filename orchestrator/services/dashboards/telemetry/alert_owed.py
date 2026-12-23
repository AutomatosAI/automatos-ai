"""PRD-300 dashboards review (LV-4): an alert's handoff that failed is owed, and tried again while the alert fires.

An alert goes to ``firing`` in the run's own transaction (``threshold_alerts``), and its handoff (the notice, the
board task or the war room, ``alert_handoff.execute_alert_transition_db``) runs after, in a step of its own. When
that step fails, the alert still fires but nobody was told and nothing was opened, and the rule never transitions
again until it resolves. So the failure is written on the alert's own row of ``infrastructure_alerts``, in its
``annotations`` (no column of ``dashboard_feed_values`` says it, and this needs no migration):

* ``HANDOFF_OWED`` True and ``HANDOFF_ATTEMPTS`` 1, written with the fire itself (``threshold_alerts._fire_row``, in
  the run's transaction), so a handoff that never runs, because the process stopped before it, is still owed; and
  again by ``mark_owed`` after the first try failed, when the ticker tells the managers through the same notice path
  (``telemetry.alert_tick``), once for the incident.
* ``retry_due``, asked at each later good run while the alert still fires and the run still breaches, answers a
  ``retry`` transition when the handoff is owed and has been tried fewer than ``HANDOFF_MAX_ATTEMPTS`` times, and
  counts the try before it is made, in the run's transaction, so the bound holds even when a try never comes back.
  A clean or unreadable run is no retry: the incident is clearing, and the task or room would open on a value that
  no longer breaches.
* ``record_done`` after a handoff that worked: ``HANDOFF_OWED`` False, and the board task's id (``TASK_ID``) and the
  room's (``ROOM_ID``), which the alerts page links to. ``upsert_workspace_alert`` merges annotations, so they stay
  on the row once it resolves.

A retry never opens a second task or room for one incident: a task is reused while one is open for the alert's
fingerprint (``uq_board_tasks_open_alert_fingerprint``), and a room is reused through ``alert_active_room_id``, under
the advisory lock per fingerprint; the room's message for the incident is posted once
(``alert_handoff.post_incident_to_room``). ``infrastructure_alerts`` is not an audited table
(``core.workspaces.audit_watched``), so the update is plain SQL.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.models.dashboards import DashboardFeedValue
from services.dashboards.feed_run import FeedOutcome
from services.dashboards.feeds.definition import Feed
from services.dashboards.telemetry.threshold_alerts import (
    ALERT_STATUS_FIRING, HANDOFF_ATTEMPTS, HANDOFF_OWED, AlertTransition, ThresholdRule, breaches,
    extract_observed_value,
)

TASK_ID, ROOM_ID = "task_id", "room_id"
KIND_RETRY = "retry"
# The most times one incident's handoff is tried: when it fires, and at the next four good runs while it still
# fires, one interval of its feed apart. A fault that outlasts five tries is not passing; the managers were told
# at the first failure, the alert still fires on the alerts page, and "Investigate spike" opens the task by hand.
HANDOFF_MAX_ATTEMPTS = 5

_PATCH = text(
    """
    UPDATE infrastructure_alerts
    SET annotations = COALESCE(annotations, CAST('{}' AS jsonb)) || CAST(:patch AS jsonb), updated_at = NOW()
    WHERE workspace_id = CAST(:workspace_id AS uuid) AND fingerprint = :fingerprint AND starts_at = :starts_at
    """
)
_READ = text(
    """
    SELECT annotations FROM infrastructure_alerts
    WHERE workspace_id = CAST(:workspace_id AS uuid) AND fingerprint = :fingerprint AND starts_at = :starts_at
    """
)


def incident_start(moment: datetime) -> datetime:
    """When an incident started, in UTC: the alert row's ``starts_at`` and its key in a room's messages."""
    return moment.astimezone(timezone.utc) if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _keys(rule: ThresholdRule, starts_at: datetime) -> Dict[str, Any]:
    return {"workspace_id": str(rule.workspace_id), "fingerprint": rule.fingerprint,
            "starts_at": incident_start(starts_at)}


def patch_annotations(db: Session, rule: ThresholdRule, starts_at: datetime, patch: Mapping[str, Any]) -> None:
    """Merge ``patch`` into the annotations of the incident's alert row (the rule's fingerprint, ``starts_at``)."""
    db.execute(_PATCH, {**_keys(rule, starts_at), "patch": json.dumps(dict(patch), default=str)})


def handoff_state(db: Session, rule: ThresholdRule, starts_at: datetime) -> Tuple[bool, int]:
    """Whether the incident's handoff is owed, and how many times it has been tried."""
    found = db.execute(_READ, _keys(rule, starts_at)).fetchone()
    said = found[0] if found is not None and isinstance(found[0], dict) else {}
    attempts = said.get(HANDOFF_ATTEMPTS)
    return said.get(HANDOFF_OWED) is True, attempts if isinstance(attempts, int) else 0


def mark_owed(db: Session, transition: AlertTransition) -> None:
    """Write that the incident's first handoff failed: owed, tried once."""
    patch_annotations(db, transition.rule, transition.starts_at, {HANDOFF_OWED: True, HANDOFF_ATTEMPTS: 1})


def record_done(db: Session, transition: AlertTransition, task_id: Optional[int], room_id: Optional[str]) -> None:
    """Write that the incident's handoff worked: no longer owed, with the board task's and the room's ids."""
    links = {key: value for key, value in ((TASK_ID, task_id), (ROOM_ID, room_id)) if value is not None}
    patch_annotations(db, transition.rule, transition.starts_at, {HANDOFF_OWED: False, **links})


def retry_due(db: Session, row: DashboardFeedValue, feed: Feed, outcome: FeedOutcome,
              now: datetime) -> Optional[AlertTransition]:
    """A ``retry`` transition when the row's alert fires, this run still breaches, and its handoff is owed with tries
    left; the try is counted now. None otherwise. Asked after a good run that changed no state."""
    rule = ThresholdRule.from_feed(row.workspace_id, row.dashboard_id, feed)
    if rule is None or row.alert_status != ALERT_STATUS_FIRING or row.alert_active_fired_at is None:
        return None
    observed = extract_observed_value(outcome.data, op=rule.op)
    if int(row.alert_clean_ticks or 0) != 0 or not breaches(rule, observed):
        return None
    starts_at = incident_start(row.alert_active_fired_at)
    owed, attempts = handoff_state(db, rule, starts_at)
    if not owed or attempts >= HANDOFF_MAX_ATTEMPTS:
        return None
    patch_annotations(db, rule, starts_at, {HANDOFF_ATTEMPTS: attempts + 1})
    return AlertTransition(kind=KIND_RETRY, rule=rule, observed=observed, starts_at=starts_at, at=now)


__all__ = [
    "HANDOFF_ATTEMPTS", "HANDOFF_MAX_ATTEMPTS", "HANDOFF_OWED", "KIND_RETRY", "ROOM_ID", "TASK_ID",
    "handoff_state", "incident_start", "mark_owed", "patch_annotations", "record_done", "retry_due",
]
