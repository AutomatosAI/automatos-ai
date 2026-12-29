"""PRD-324 Wave 3 (US-301): unified ``WorkflowEvent`` envelope and durable Postgres outbox drainer.

Adapters (Composio V3, native Connectors, workspace-scoped Alerts) enqueue normalized
``WorkflowEvent`` rows into ``workflow_event_outbox`` whenever any active workflow definition in
the workspace subscribes via ``starts: {by: event | alert}`` OR declares a matching
``wait_for_signal`` step (independent of whether a waiter row currently exists, enabling
early-arrival buffering).

Drainers use ``SELECT ... FOR UPDATE SKIP LOCKED`` with exponential backoff and ``dead_letter``
after ``MAX_ATTEMPTS``. ``NULL``-workspace alerts NEVER enter the outbox.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session

from core import editions
from core.models.workflow_definitions import WorkflowDefinition, WorkflowStart
from core.models.workflow_events import (
    OUTBOX_DEAD_LETTER,
    OUTBOX_PENDING,
    OUTBOX_PROCESSED,
    WAITER_WAITING,
    WorkflowEventOutbox,
    WorkflowSignalWaiter,
)
from services.workflow_engine import by_itself, due, repeat, signals, store
from services.workflow_engine.format import rules, starting
from services.workflow_engine.format.errors import MissingFact
from services.workflow_engine.format.values import look_up
from services.workflow_engine.start import Because, CannotStart, Starter, start
from services.workflow_engine.webhook_profiles import scrub_secrets_only

logger = logging.getLogger(__name__)

SOURCE_COMPOSIO = "composio"
SOURCE_CONNECTOR = "connector"
SOURCE_ALERT = "alert"
SOURCE_WEBHOOK_SIGNAL = "webhook_signal"

MAX_ATTEMPTS = 5
PROCESSED_RETENTION = timedelta(days=7)
_BACKOFF_BASE_SECONDS = 15
_BACKOFF_MAX_SECONDS = 3600


@dataclass(frozen=True)
class WorkflowEvent:
    workspace_id: UUID
    source: str
    event_type: str
    delivery_id: str
    connection_key: Optional[str] = None
    correlation_key: Optional[str] = None
    severity: Optional[str] = None
    payload: Mapping[str, Any] = field(default_factory=dict)
    received_at: Optional[datetime] = None


def _source_allowed(source: str) -> bool:
    caps = editions.current()
    if source == SOURCE_ALERT:
        return bool(caps.allows_internal_alert_triggers)
    return bool(caps.allows_autonomous_webhook_triggers)


def _matches_event_start(starts: Mapping[str, Any], source: str, event_type: str, connection_key: Optional[str]) -> bool:
    if starts.get("by") != starting.EVENT:
        return False
    if str(starts.get("event") or "").strip().lower() != event_type.strip().lower():
        return False
    conn = str(starts.get("connection") or "").strip().lower()
    if connection_key and conn and conn != connection_key.strip().lower():
        return False
    return True


def _matches_alert_start(starts: Mapping[str, Any], severity: Optional[str], payload: Mapping[str, Any]) -> bool:
    if starts.get("by") != starting.ALERT:
        return False
    allowed_sev = {str(s).lower() for s in (starts.get("severity") or ())}
    if severity and allowed_sev and severity.lower() not in allowed_sev:
        return False
    allowed_names = starts.get("alertname")
    if allowed_names:
        alertname = str((payload.get("labels") or {}).get("alertname") or payload.get("alertname") or "")
        return alertname in allowed_names
    return True


def has_matching_subscriber(
    db: Session,
    workspace_id: UUID,
    source: str,
    event_type: str,
    *,
    connection_key: Optional[str] = None,
) -> bool:
    """True if any active workflow subscribes via live ``starts``, existing waiter, or runnable ``wait_for_signal``."""
    if not _source_allowed(source):
        return False
    wanted_sort = starting.ALERT if source == SOURCE_ALERT else starting.EVENT
    active_starts = (
        db.query(WorkflowStart)
        .filter(
            WorkflowStart.workspace_id == workspace_id,
            WorkflowStart.sort == wanted_sort,
            WorkflowStart.turned_off_at.is_(None),
        )
        .all()
    )
    for row in active_starts:
        if source == SOURCE_ALERT:
            return True
        defn = db.get(WorkflowDefinition, row.definition_id)
        if defn is None or defn.archived_at is not None:
            continue
        _runs, starts = by_itself.starts_of(db, defn)
        if _matches_event_start(starts, source, event_type, connection_key):
            return True
    if source == SOURCE_ALERT:
        return False
    return _has_signal_subscriber(db, workspace_id, event_type, source=source)


def enqueue_event(
    db: Session,
    event: WorkflowEvent,
    *,
    check_subscriber: bool = True,
) -> Optional[UUID]:
    """Idempotently insert one ``WorkflowEvent`` into ``workflow_event_outbox``. Returns row UUID or ``None``."""
    if event.workspace_id is None or not _source_allowed(event.source):
        return None
    if check_subscriber and not has_matching_subscriber(
        db, event.workspace_id, event.source, event.event_type, connection_key=event.connection_key,
    ):
        return None
    import json

    row_id = uuid4()
    ts = event.received_at or datetime.now(timezone.utc)
    safe_payload = scrub_secrets_only(dict(event.payload)) if isinstance(event.payload, Mapping) else {}
    inserted = db.execute(
        text(
            "INSERT INTO workflow_event_outbox "
            "(id, workspace_id, source, connection_key, event_type, delivery_id, correlation_key, severity, payload, received_at, status, next_attempt_at) "
            "VALUES (:id, :ws, :src, :conn, :ev, :did, :ck, :sev, CAST(:payload AS jsonb), :ts, :status, :ts) "
            "ON CONFLICT (workspace_id, source, delivery_id) DO NOTHING RETURNING id"
        ),
        {
            "id": str(row_id),
            "ws": str(event.workspace_id),
            "src": event.source[:32],
            "conn": event.connection_key[:128] if event.connection_key else None,
            "ev": event.event_type[:255],
            "did": event.delivery_id[:255],
            "ck": event.correlation_key[:200] if event.correlation_key else None,
            "sev": event.severity[:32] if event.severity else None,
            "payload": json.dumps(safe_payload, default=str),
            "ts": ts,
            "status": OUTBOX_PENDING,
        },
    ).scalar()
    return UUID(str(inserted)) if inserted is not None else None


def _map_facts(body: Mapping[str, Any], starts: Mapping[str, Any], event_obj: Mapping[str, Any], root: str) -> Dict[str, Any]:
    from services.workflow_engine.format.values import fill

    ctx = {root: event_obj}
    mapped: Dict[str, Any] = {}
    for name, template in (starts.get("with") or {}).items():
        mapped[name] = fill(template, ctx)
    return mapped


def _try_start_one(db: Session, ws_start_id: UUID, row: WorkflowEventOutbox, root: str, now: datetime) -> bool:
    ws_start = (
        db.query(WorkflowStart)
        .filter(WorkflowStart.id == ws_start_id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if ws_start is None or ws_start.turned_off_at is not None:
        return False
    payload = row.payload if isinstance(row.payload, Mapping) else {}
    defn = db.get(WorkflowDefinition, ws_start.definition_id)
    if defn is None or defn.archived_at is not None:
        return False
    runs, starts = by_itself.starts_of(db, defn)
    if runs is None or by_itself.what_stops_it(db, ws_start, starts) is not None:
        return False
    matches = (
        _matches_alert_start(starts, row.severity, payload)
        if row.source == SOURCE_ALERT
        else _matches_event_start(starts, row.source, row.event_type, row.connection_key)
    )
    if not matches or not due.room(db, ws_start, now, []):
        return False
    start_key = f"{row.source}:{row.delivery_id}"
    try:
        if "filter" in starts and not rules.holds(starts["filter"], lambda path: look_up(path, {root: payload})):
            return False
        facts = _map_facts(store.body_of(runs), starts, payload, root)
        with db.begin_nested():
            start(
                db, row.workspace_id, defn.id, facts,
                Starter(ws_start.turned_on_by, str(ws_start.turned_on_by)),
                because=Because(ws_start.id, start_key, {"source": row.source, "event_type": row.event_type}),
            )
        return True
    except (CannotStart, MissingFact) as problem:
        logger.info("[event-bridge] skipped start for def=%s event=%s: %s", defn.id, row.event_type, problem)
        return False
    except Exception as exc:  # noqa: BLE001 — unique start_key collision is benign dedup
        if "uq_workflow_runs_start_key" not in str(exc) and "duplicate key" not in str(exc).lower():
            raise
        return False


def _start_matching_workflows(db: Session, row: WorkflowEventOutbox, now: datetime) -> int:
    wanted_sort = starting.ALERT if row.source == SOURCE_ALERT else starting.EVENT
    root = "alert" if row.source == SOURCE_ALERT else "event"
    active_ids = [
        ws_id for (ws_id,) in db.query(WorkflowStart.id)
        .filter(
            WorkflowStart.workspace_id == row.workspace_id,
            WorkflowStart.sort == wanted_sort,
            WorkflowStart.turned_off_at.is_(None),
        )
        .all()
    ]
    return sum(1 for ws_id in active_ids if _try_start_one(db, ws_id, row, root, now))


def _claim_outbox_batch(db: Session, limit: int, now: datetime) -> List[WorkflowEventOutbox]:
    rows = (
        db.query(WorkflowEventOutbox)
        .filter(
            WorkflowEventOutbox.status == OUTBOX_PENDING,
            WorkflowEventOutbox.next_attempt_at <= now,
        )
        .order_by(WorkflowEventOutbox.next_attempt_at.asc(), WorkflowEventOutbox.received_at.asc())
        .limit(limit)
        .with_for_update(skip_locked=True)
        .all()
    )
    return rows


def _has_signal_subscriber(db: Session, workspace_id: UUID, event_type: str, *, source: Optional[str] = None) -> bool:
    """True when workspace has an active waiting waiter OR a runnable definition with ``wait_for_signal`` (incl. repeat)."""
    q = db.query(WorkflowSignalWaiter.id).filter(
        WorkflowSignalWaiter.workspace_id == workspace_id,
        WorkflowSignalWaiter.event_type == event_type,
        WorkflowSignalWaiter.status == WAITER_WAITING,
    )
    if source:
        q = q.filter(WorkflowSignalWaiter.source == source)
    if q.first() is not None:
        return True
    ev_lower = event_type.strip().lower()
    defs = (
        db.query(WorkflowDefinition)
        .filter(WorkflowDefinition.workspace_id == workspace_id, WorkflowDefinition.archived_at.is_(None))
        .all()
    )
    for defn in defs:
        runs = store.may_run(db, defn)
        if runs is None:
            continue
        for step in repeat.iter_all_steps(store.body_of(runs)):
            sig = step.get("wait_for_signal")
            if not isinstance(sig, Mapping):
                continue
            if str(sig.get("event") or "").strip().lower() == ev_lower and (not source or sig.get("source") == source):
                return True
    return False


def _process_one_outbox(db: Session, row: WorkflowEventOutbox, now: datetime) -> Optional[Any]:
    if not _source_allowed(row.source):
        row.status = OUTBOX_DEAD_LETTER
        row.last_error = f"Source '{row.source}' is disabled on this edition."
        db.commit()
        return None
    moved = None
    try:
        if row.correlation_key and row.source != SOURCE_ALERT and _has_signal_subscriber(
            db, row.workspace_id, row.event_type, source=row.source,
        ):
            sig_payload = row.payload if isinstance(row.payload, Mapping) else {}
            dedup_src = f"sig:{row.source}"[:32]
            sig_res = signals.dispatch_signal(
                db,
                workspace_id=row.workspace_id,
                event_type=row.event_type,
                correlation_key=row.correlation_key,
                payload=sig_payload,
                source=row.source,
                delivery_id=row.delivery_id,
                on_buffer_full="drop",
                dedup_receipt=(dedup_src, row.event_type, row.delivery_id),
                now=now,
            )
            moved = sig_res.get("moved")
            row = db.get(WorkflowEventOutbox, row.id)
            if row is None:
                return moved
        _start_matching_workflows(db, row, now)
        row.status = OUTBOX_PROCESSED
        row.processed_at = now
        row.expires_at = now + PROCESSED_RETENTION
        row.last_error = None
        db.commit()
        return moved
    except Exception as exc:  # noqa: BLE001 — exponential backoff + dead_letter poison-pill protection
        db.rollback()
        row = db.get(WorkflowEventOutbox, row.id)
        if row is None:
            return moved
        row.attempts = int(row.attempts or 0) + 1
        row.last_error = str(exc)[:500]
        if row.attempts >= MAX_ATTEMPTS:
            row.status = OUTBOX_DEAD_LETTER
        else:
            delay = min(_BACKOFF_MAX_SECONDS, _BACKOFF_BASE_SECONDS * (2 ** (row.attempts - 1)))
            row.next_attempt_at = now + timedelta(seconds=delay)
        db.commit()
        return moved


def drain_outbox(db: Session, *, limit: int = 20, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Claim and process up to ``limit`` pending outbox rows via ``SKIP LOCKED``."""
    ts = now or datetime.now(timezone.utc)
    claimed_ids: List[UUID] = []
    batch = _claim_outbox_batch(db, limit, ts)
    for row in batch:
        row.next_attempt_at = ts + timedelta(seconds=60)  # lease so sibling drainers skip
        claimed_ids.append(row.id)
    db.commit()
    processed = 0
    dead_letter = 0
    moved_list: List[Any] = []
    for row_id in claimed_ids:
        row = db.get(WorkflowEventOutbox, row_id)
        if row is None or row.status != OUTBOX_PENDING:
            continue
        moved = _process_one_outbox(db, row, ts)
        if moved is not None:
            moved_list.append(moved)
        refreshed = db.get(WorkflowEventOutbox, row_id)
        if refreshed is not None and refreshed.status == OUTBOX_PROCESSED:
            processed += 1
        elif refreshed is not None and refreshed.status == OUTBOX_DEAD_LETTER:
            dead_letter += 1
    return {"claimed": len(claimed_ids), "processed": processed, "dead_letter": dead_letter, "moved": moved_list}


def purge_processed_outbox(db: Session, *, now: Optional[datetime] = None) -> int:
    """Delete processed outbox rows past ``expires_at``."""
    ts = now or datetime.now(timezone.utc)
    deleted = (
        db.query(WorkflowEventOutbox)
        .filter(WorkflowEventOutbox.status == OUTBOX_PROCESSED, WorkflowEventOutbox.expires_at < ts)
        .delete(synchronize_session=False)
    )
    return int(deleted or 0)
