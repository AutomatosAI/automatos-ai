"""PRD-324 Wave 2: webhook delivery audit receipts, dead-letter replay, and dry-run test pings.

Invariants:
- ``rejected_auth`` (401) receipts NEVER persist request bodies, signature headers, ``delivery_key``, or ``payload_sha256``.
- ``payload_preview`` is scrubbed with both ``secret_scrubber`` and per-workflow ``redact_fields``.
- ``replay_payload_encrypted`` stores only ``secret_scrubber``-scrubbed payloads for authenticated
  ``rejected_payload`` / ``failed_start`` calls, Fernet-encrypted with a hard TTL (7d on Local/SaaS,
  0d / disabled by default on Enterprise per PRD-324 §9 Q1).
- Replay executes strictly under ``WorkflowStart.turned_on_by``, refuses when ``by_itself.what_stops_it()``
  is non-``None``, and is strictly scoped to ``(workspace_id, definition_id, delivery_id)``.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core import editions
from core.credentials.encryption import get_encryption_service
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowStart, WorkflowWebhookDelivery
from core.workspaces.audit import AuditService
from services.workflow_engine import by_itself, due, store, views, webhook_profiles
from services.workflow_engine.checks import checks_to_read
from services.workflow_engine.format import kinds, starting
from services.workflow_engine.format.errors import MissingFact, WrongType

OUTCOME_ACCEPTED = "accepted"
OUTCOME_DUPLICATE = "duplicate"
OUTCOME_REJECTED_AUTH = "rejected_auth"
OUTCOME_REJECTED_PAYLOAD = "rejected_payload"
OUTCOME_RATE_LIMITED = "rate_limited"
OUTCOME_FORBIDDEN_EDITION = "forbidden_edition"
OUTCOME_FAILED_START = "failed_start"
OUTCOME_CONFLICT = "conflict"

DEDUP_OUTCOMES: Tuple[str, ...] = (OUTCOME_ACCEPTED, OUTCOME_REJECTED_PAYLOAD)
REPLAYABLE_OUTCOMES: Tuple[str, ...] = (OUTCOME_REJECTED_PAYLOAD, OUTCOME_FAILED_START)
DEDUP_WINDOW = timedelta(days=7)
AUDIT_RETENTION_DAYS = 30
MAX_LIST_LIMIT = 100
DEFAULT_LIST_LIMIT = 50


class NoDelivery(LookupError):
    """No webhook delivery with that id belongs to this workspace and workflow."""


class CannotReplay(ValueError):
    """The delivery cannot be replayed right now."""


def replay_retention_days() -> int:
    """7 days (configurable) on Local/SaaS; 0 (disabled) on Enterprise by default (PRD-324 §9 Q1)."""
    if not editions.current().allows_autonomous_webhook_triggers:
        return 0
    return max(0, int(config.WORKFLOW_WEBHOOK_REPLAY_DAYS))


def record_delivery(
    db: Session,
    *,
    workspace_id: UUID,
    definition_id: UUID,
    start_id: Optional[UUID],
    signature_profile: str,
    outcome: str,
    http_status: int,
    delivery_key: Optional[str] = None,
    payload_sha256: Optional[str] = None,
    run_id: Optional[UUID] = None,
    error: Optional[str] = None,
    parsed_body: Optional[Mapping[str, Any]] = None,
    redact_fields: Sequence[str] = (),
    now: Optional[datetime] = None,
) -> WorkflowWebhookDelivery:
    """Persist one delivery audit receipt. Strips all body/header data on ``rejected_auth``."""
    now = now or datetime.now(timezone.utc)
    is_auth_reject = outcome == OUTCOME_REJECTED_AUTH
    retention_days = replay_retention_days()
    preview = None if is_auth_reject else webhook_profiles.preview_payload(parsed_body, redact_fields)
    replay_blob = _encrypt_replay(parsed_body, outcome, retention_days) if not is_auth_reject else None
    expires_days = retention_days if replay_blob is not None else AUDIT_RETENTION_DAYS
    row = WorkflowWebhookDelivery(
        workspace_id=workspace_id,
        definition_id=definition_id,
        start_id=start_id,
        received_at=now,
        signature_profile=signature_profile,
        delivery_key=None if is_auth_reject else delivery_key,
        payload_sha256=None if is_auth_reject else payload_sha256,
        outcome=outcome,
        http_status=http_status,
        run_id=run_id,
        error=error[:1000] if error else None,
        payload_preview=preview,
        replay_payload_encrypted=replay_blob,
        expires_at=now + timedelta(days=max(1, expires_days)),
    )
    db.add(row)
    db.flush()
    return row


def _encrypt_replay(parsed_body: Optional[Mapping[str, Any]], outcome: str, retention_days: int) -> Optional[str]:
    if outcome not in REPLAYABLE_OUTCOMES or retention_days <= 0 or not isinstance(parsed_body, Mapping):
        return None
    scrubbed = webhook_profiles.scrub_secrets_only(parsed_body)
    serialized = json.dumps(scrubbed, separators=(",", ":"), default=str)
    return get_encryption_service().encrypt(serialized)


def already_seen_body(
    db: Session,
    workspace_id: UUID,
    start_id: UUID,
    payload_sha256: str,
    now: datetime,
) -> Optional[WorkflowWebhookDelivery]:
    """Return a prior ``accepted`` or ``rejected_payload`` delivery for the same signed body within 7 days."""
    return (
        db.query(WorkflowWebhookDelivery)
        .filter(
            WorkflowWebhookDelivery.workspace_id == workspace_id,
            WorkflowWebhookDelivery.start_id == start_id,
            WorkflowWebhookDelivery.payload_sha256 == payload_sha256,
            WorkflowWebhookDelivery.outcome.in_(DEDUP_OUTCOMES),
            WorkflowWebhookDelivery.received_at >= now - DEDUP_WINDOW,
        )
        .order_by(WorkflowWebhookDelivery.received_at.desc())
        .first()
    )


def find_by_delivery_key(
    db: Session,
    workspace_id: UUID,
    start_id: UUID,
    delivery_key: str,
    now: Optional[datetime] = None,
) -> Optional[WorkflowWebhookDelivery]:
    """Return the latest accepted/rejected delivery matching ``(workspace_id, start_id, delivery_key)`` (unbounded)."""
    del now  # aligned with unbounded WorkflowRun.start_key dedup so >7d body mismatches still 409
    return (
        db.query(WorkflowWebhookDelivery)
        .filter(
            WorkflowWebhookDelivery.workspace_id == workspace_id,
            WorkflowWebhookDelivery.start_id == start_id,
            WorkflowWebhookDelivery.delivery_key == delivery_key,
            WorkflowWebhookDelivery.payload_sha256.isnot(None),
            WorkflowWebhookDelivery.outcome.in_(DEDUP_OUTCOMES),
        )
        .order_by(WorkflowWebhookDelivery.received_at.desc())
        .first()
    )


def _serialize_delivery(row: WorkflowWebhookDelivery, now: datetime) -> Dict[str, Any]:
    can_replay = (
        row.outcome in REPLAYABLE_OUTCOMES
        and row.replay_payload_encrypted is not None
        and row.expires_at > now
    )
    return {
        "id": str(row.id),
        "received_at": row.received_at.isoformat() if row.received_at else None,
        "signature_profile": row.signature_profile,
        "delivery_key": row.delivery_key,
        "outcome": row.outcome,
        "http_status": row.http_status,
        "run_id": str(row.run_id) if row.run_id else None,
        "error": row.error,
        "payload_preview": row.payload_preview,
        "can_replay": can_replay,
        "replayed_at": row.replayed_at.isoformat() if row.replayed_at else None,
    }


def list_deliveries(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
    *,
    limit: int = DEFAULT_LIST_LIMIT,
    outcome: Optional[str] = None,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """List redacted delivery receipts strictly scoped to ``(workspace_id, definition_id)``."""
    store.definition(db, workspace_id, definition_id)
    now = now or datetime.now(timezone.utc)
    bounded = max(1, min(int(limit), MAX_LIST_LIMIT))
    query = db.query(WorkflowWebhookDelivery).filter(
        WorkflowWebhookDelivery.workspace_id == workspace_id,
        WorkflowWebhookDelivery.definition_id == definition_id,
    )
    if outcome:
        query = query.filter(WorkflowWebhookDelivery.outcome == outcome)
    rows = query.order_by(WorkflowWebhookDelivery.received_at.desc(), WorkflowWebhookDelivery.id.desc()).limit(bounded).all()
    return [_serialize_delivery(row, now) for row in rows]


def _deep_merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(base)
    for k, v in overrides.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_replayable_delivery(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
    delivery_id: UUID,
    now: datetime,
) -> WorkflowWebhookDelivery:
    delivery = (
        db.query(WorkflowWebhookDelivery)
        .filter(
            WorkflowWebhookDelivery.id == delivery_id,
            WorkflowWebhookDelivery.workspace_id == workspace_id,
            WorkflowWebhookDelivery.definition_id == definition_id,
        )
        .with_for_update()
        .first()
    )
    if delivery is None:
        raise NoDelivery("No webhook delivery with that id was found here.")
    if delivery.outcome not in REPLAYABLE_OUTCOMES or not delivery.replay_payload_encrypted:
        raise CannotReplay("This delivery has no stored replay payload.")
    if delivery.expires_at <= now:
        raise CannotReplay("This delivery's replay payload has expired.")
    return delivery


def _load_active_webhook_start(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
) -> Tuple[WorkflowDefinition, WorkflowStart, Any, Mapping[str, Any]]:
    start_row = by_itself.on(db, definition_id, lock=True)
    if start_row is None or start_row.workspace_id != workspace_id or start_row.sort != starting.WEBHOOK:
        raise CannotReplay("This workflow's webhook trigger is not turned on.")
    found = db.get(WorkflowDefinition, definition_id)
    version, starts = by_itself.starts_of(db, found)
    if starts.get("by") != starting.WEBHOOK:
        raise CannotReplay("This workflow is no longer triggered by a webhook.")
    if (why := by_itself.what_stops_it(db, start_row, starts)) is not None:
        raise CannotReplay(why)
    return found, start_row, version, starts


def replay_delivery(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
    delivery_id: UUID,
    *,
    actor_id: int,
    override_fields: Optional[Mapping[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Tuple[WorkflowRun, WorkflowWebhookDelivery]:
    """Replay a stored failed delivery under ``WorkflowStart.turned_on_by``."""
    now = now or datetime.now(timezone.utc)
    delivery = _load_replayable_delivery(db, workspace_id, definition_id, delivery_id, now)
    found, start_row, version, starts = _load_active_webhook_start(db, workspace_id, definition_id)
    payload = json.loads(get_encryption_service().decrypt(delivery.replay_payload_encrypted))
    if override_fields:
        payload = _deep_merge(payload, override_fields)
    body = store.body_of(version)
    redact_fields = tuple(starts.get("redact_fields") or ())
    replay_key = f"replay:{delivery.id}:{uuid.uuid4().hex[:12]}"
    run = due.begin(
        db, start_row, starts, {"body": payload}, replay_key,
        {"call": delivery.delivery_key or str(delivery.id), "replayed_delivery": str(delivery.id)},
        facts_schema=body.get("facts"), redact_fields=redact_fields,
    )
    delivery.replayed_at = now
    delivery.run_id = run.id
    AuditService(db).add(
        workspace_id, actor_id, "workflow_webhook:delivery_replayed",
        resource_type="workflow", resource_id=definition_id, resource_name=found.title,
        details={"delivery_id": str(delivery.id), "run_id": str(run.id), "start_id": str(start_row.id)},
    )
    db.flush()
    return run, delivery


def test_webhook(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
    *,
    payload: Mapping[str, Any],
    headers: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Dry-run fact mapping + ``transform`` + ``when:`` simulation with zero side effects."""
    del headers  # reserved for header-aware profiles; dry-run never enforces HMAC or mutates state
    found = store.definition(db, workspace_id, definition_id)
    version = store.may_run(db, found) or store.version(db, found)
    body = store.body_of(version)
    starts = body["starts"]
    facts_schema = body.get("facts", {})
    redact_fields = tuple(starts.get("redact_fields") or ())
    try:
        raw_facts = webhook_profiles.fill_with_redaction(
            starts.get("with", {}), {"body": dict(payload)}, facts_schema, redact_fields,
        )
        if any(name not in raw_facts for name in facts_schema):
            raise MissingFact("Payload is missing a required fact.")
        mapped = {name: kinds.fit(val, facts_schema[name], f"fact {name}") for name, val in raw_facts.items() if name in facts_schema}
    except (MissingFact, WrongType):
        return {"ok": False, "mapped_facts": {}, "ran": [], "skipped": [], "transformed": {}, "error": "Payload is missing a required fact or has the wrong type."}
    except (ValueError, TypeError):
        return {"ok": False, "mapped_facts": {}, "ran": [], "skipped": [], "transformed": {}, "error": "Invalid payload for workflow fact mapping."}
    checks = checks_to_read(db, workspace_id)
    sim = views.path(body, checks, mapped)
    return {
        "ok": True,
        "mapped_facts": mapped,
        "ran": sim["ran"],
        "skipped": sim["skipped"],
        "transformed": sim["transformed"],
        "error": None,
    }


def purge_expired_deliveries(db: Session, now: Optional[datetime] = None) -> int:
    """Delete webhook delivery rows past their ``expires_at`` TTL."""
    now = now or datetime.now(timezone.utc)
    deleted = db.query(WorkflowWebhookDelivery).filter(WorkflowWebhookDelivery.expires_at <= now).delete(synchronize_session=False)
    db.flush()
    return int(deleted or 0)
