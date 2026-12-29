"""PRD-324 Wave 3 (US-302): race-free, deadlock-free mid-flow ``wait_for_signal`` and signed signal endpoints.

Concurrency invariants (EXP-064):
- Both ``enter_wait_for_signal()`` and ``dispatch_signal()`` acquire
  ``pg_advisory_xact_lock(hashtextextended(workspace_id || ':' || event_type || ':' || correlation_key, 0))``.
- Zero AB-BA deadlock lock order: ``dispatch_signal()`` transitions ``waiting -> claimed`` and commits
  under the advisory lock WITHOUT ever locking ``WorkflowRun``. It then wakes ``WorkflowRun`` in a
  separate transaction transitioning ``claimed -> delivered`` (respecting ``PAUSED`` runs).
- ``sweep_claimed_waiters()`` recovers crashed/lost wakes older than 30 seconds.
- ``correlation_key`` fails closed on non-string, empty, ``>200``-char, or ASCII control-char values.
- ``workflow_signal_buffer`` caps active unexpired rows at 500 per workspace (``429`` on direct HTTP;
  drop + audit warning inside the async outbox drainer).
- Stopping, cancelling, failing, or finishing a run deletes its waiting ``workflow_signal_waiters`` rows.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID, uuid4

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from core import editions
from core.credentials.encryption import get_encryption_service
from core.models.workflow_definitions import OPEN_STATES, PAUSED, RUNNING
from core.models.workflow_events import (
    WAITER_CLAIMED,
    WAITER_DELIVERED,
    WAITER_WAITING,
    WorkflowSignalBuffer,
    WorkflowSignalEndpoint,
    WorkflowSignalWaiter,
)
from core.workspaces.audit import AuditService
from services.workflow_engine import webhook_profiles
from services.workflow_engine.format import kinds
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.format.spec import Step
from services.workflow_engine.format.values import look_up, seconds
from services.workflow_engine.moving import Moving, StepFailed

logger = logging.getLogger(__name__)

SIGNAL_SOURCES = ("composio", "connector", "webhook_signal")
MAX_CORRELATION_KEY = 200
BUFFER_CAP_PER_WORKSPACE = 500
DEFAULT_BUFFER_TTL = timedelta(minutes=15)
CLAIMED_SWEEP_AGE = timedelta(seconds=30)
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_ENDPOINT_PATH_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")


class BufferFull(RuntimeError):
    """Workspace signal buffer hit the 500-row active cap."""


class SignalNotSigned(ValueError):
    """Inbound signed signal callback failed authentication (uniform 401)."""


class SignalForbiddenInEdition(PermissionError):
    """External signal callbacks are forbidden on this edition."""


class InvalidSignalInput(ValueError):
    """Invalid signal endpoint configuration or correlation key."""


def validate_correlation_key(value: Any) -> str:
    """Fail closed on empty, non-string, oversized (``>200``), or control-char correlation keys."""
    if not isinstance(value, str):
        raise ValueError("correlation_key must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("correlation_key must not be empty.")
    if len(cleaned) > MAX_CORRELATION_KEY:
        raise ValueError(f"correlation_key must be at most {MAX_CORRELATION_KEY} characters.")
    if _CTRL_RE.search(cleaned):
        raise ValueError("correlation_key must not contain ASCII control characters.")
    return cleaned


def _acquire_signal_lock(db: Session, workspace_id: UUID, event_type: str, correlation_key: str) -> None:
    lock_key = f"{workspace_id}:{event_type}:{correlation_key}"
    db.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": lock_key})


def _build_gives(step: Step, payload: Mapping[str, Any], *, timed_out: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {"timed_out": timed_out}
    for name, spec in (step.get("gives") or {}).items():
        if name == "timed_out":
            continue
        is_wrapped = isinstance(spec, Mapping) and "kind" in spec
        wanted = spec["kind"] if is_wrapped else spec
        has_default = is_wrapped and "default" in spec
        if timed_out:
            out[name] = spec["default"] if has_default else _fallback_raise(name)
            continue
        if name in payload:
            try:
                out[name] = kinds.fit(payload[name], wanted, name)
            except WrongType as problem:
                if has_default:
                    out[name] = spec["default"]
                else:
                    raise StepFailed(f"Signal field '{name}' failed validation: {problem}") from problem
        elif has_default:
            out[name] = spec["default"]
        else:
            raise StepFailed(f"Signal payload is missing required field '{name}'.")
    if step.get("may_fail"):
        return {"failed": False, "error": ""}
    return out


def _fallback_raise(name: str) -> Any:
    raise StepFailed(f"Signal timed out and field '{name}' has no default.")


def _complete_from_waiter(moving: Moving, step: Step, waiter: WorkflowSignalWaiter) -> None:
    payload = waiter.payload if isinstance(waiter.payload, Mapping) else {}
    gave = _build_gives(step, payload, timed_out=False)
    moving.done(step["id"], gave, signal_event=waiter.event_type)


def _handle_timeout(moving: Moving, step: Step, waiter: WorkflowSignalWaiter, sig: Mapping[str, Any]) -> None:
    moving.db.delete(waiter)
    if sig.get("on_timeout", "fail") == "continue":
        gave = _build_gives(step, {}, timed_out=True)
        moving.done(step["id"], gave, signal_timed_out=True)
        return
    raise StepFailed(f"Timed out waiting for signal '{sig['event']}' ({waiter.correlation_key}).")


def _consume_buffer(moving: Moving, step: Step, source: str, event_type: str, key: str) -> bool:
    buf = (
        moving.db.query(WorkflowSignalBuffer)
        .filter(
            WorkflowSignalBuffer.workspace_id == moving.run.workspace_id,
            WorkflowSignalBuffer.source == source,
            WorkflowSignalBuffer.event_type == event_type,
            WorkflowSignalBuffer.correlation_key == key,
            WorkflowSignalBuffer.consumed_at.is_(None),
            WorkflowSignalBuffer.expires_at > moving.now,
        )
        .order_by(WorkflowSignalBuffer.received_at.asc(), WorkflowSignalBuffer.id.asc())
        .with_for_update()
        .first()
    )
    if buf is None:
        return False
    buf.consumed_at = moving.now
    buf.consumed_by_run_id = moving.run.id
    payload = buf.payload if isinstance(buf.payload, Mapping) else {}
    gave = _build_gives(step, payload, timed_out=False)
    moving.done(step["id"], gave, signal_event=event_type, signal_buffered=True)
    return True


def enter_wait_for_signal(moving: Moving, step: Step) -> None:
    """Register or resolve a ``wait_for_signal`` step inside ``advance()`` (already holds ``WorkflowRun`` lock)."""
    sig = step["wait_for_signal"]
    source, event_type = str(sig["source"]), str(sig["event"])
    if source in SIGNAL_SOURCES and not editions.current().allows_autonomous_webhook_triggers:
        raise StepFailed("External signal waits are disabled on this edition.")
    raw_key = moving.filled(sig["correlation_key"], step["id"])
    try:
        key = validate_correlation_key(raw_key)
    except ValueError as problem:
        raise StepFailed(str(problem)) from problem
    _acquire_signal_lock(moving.db, moving.run.workspace_id, event_type, key)
    waiter = (
        moving.db.query(WorkflowSignalWaiter)
        .filter(WorkflowSignalWaiter.run_id == moving.run.id, WorkflowSignalWaiter.step_id == step["id"])
        .with_for_update()
        .first()
    )
    if waiter is not None:
        if waiter.status == WAITER_DELIVERED:
            _complete_from_waiter(moving, step, waiter)
            return
        if waiter.status == WAITER_CLAIMED:
            waiter.status = WAITER_DELIVERED
            waiter.delivered_at = moving.now
            _complete_from_waiter(moving, step, waiter)
            return
        if moving.now >= waiter.expires_at:
            _handle_timeout(moving, step, waiter, sig)
            return
        moving.waits(step["id"], f"Waiting for signal {event_type}", look=waiter.expires_at)
        return
    if _consume_buffer(moving, step, source, event_type, key):
        return
    expires = moving.now + timedelta(seconds=seconds(sig["timeout"]))
    moving.db.add(WorkflowSignalWaiter(
        workspace_id=moving.run.workspace_id,
        run_id=moving.run.id,
        step_id=step["id"],
        source=source,
        event_type=event_type,
        correlation_key=key,
        status=WAITER_WAITING,
        expires_at=expires,
    ))
    moving.db.flush()
    moving.waits(step["id"], f"Waiting for signal {event_type}", look=expires)


def _insert_dedup_tx(db: Session, workspace_id: UUID, receipt: Tuple[str, str, str], now: datetime) -> bool:
    """Insert replay dedup receipt inside the active transaction (rolls back on BufferFull/error)."""
    source_key, event_type, dedup_key = receipt
    inserted = db.execute(
        text(
            "INSERT INTO workflow_event_outbox "
            "(id, workspace_id, source, event_type, delivery_id, payload, received_at, status, processed_at, next_attempt_at, expires_at) "
            "VALUES (:id, :ws, :src, :ev, :did, '{}'::jsonb, :ts, 'processed', :ts, :ts, :exp) "
            "ON CONFLICT (workspace_id, source, delivery_id) DO NOTHING RETURNING id"
        ),
        {
            "id": str(uuid4()),
            "ws": str(workspace_id),
            "src": source_key[:32],
            "ev": event_type[:255],
            "did": dedup_key[:255],
            "ts": now,
            "exp": now + timedelta(days=7),
        },
    ).scalar()
    return inserted is not None


def _write_manual_audit(db: Session, workspace_id: UUID, audit: Optional[Mapping[str, Any]], matched: bool, buffered: bool) -> None:
    if not audit:
        return
    AuditService(db).add(
        workspace_id, audit.get("actor_id"), "workflow_signal:sent_manual",
        resource_type="workflow_signal", resource_name=str(audit.get("event_type") or ""),
        details={"event_type": audit.get("event_type"), "matched": matched, "buffered": buffered},
    )


def _find_and_claim_waiter(
    db: Session,
    *,
    workspace_id: UUID,
    source: str,
    event_type: str,
    key: str,
    payload: Mapping[str, Any],
    now: datetime,
    audit: Optional[Mapping[str, Any]] = None,
) -> Optional[WorkflowSignalWaiter]:
    waiter = (
        db.query(WorkflowSignalWaiter)
        .filter(
            WorkflowSignalWaiter.workspace_id == workspace_id,
            WorkflowSignalWaiter.source == source,
            WorkflowSignalWaiter.event_type == event_type,
            WorkflowSignalWaiter.correlation_key == key,
            WorkflowSignalWaiter.status == WAITER_WAITING,
            WorkflowSignalWaiter.expires_at > now,
        )
        .order_by(WorkflowSignalWaiter.created_at.asc(), WorkflowSignalWaiter.id.asc())
        .with_for_update()
        .first()
    )
    if waiter is None:
        return None
    waiter.status = WAITER_CLAIMED
    waiter.claimed_at = now
    waiter.payload = dict(payload)
    _write_manual_audit(db, workspace_id, audit, True, False)
    db.commit()
    return waiter


def _buffer_signal(
    db: Session,
    *,
    workspace_id: UUID,
    source: str,
    event_type: str,
    key: str,
    delivery_id: Optional[str],
    payload: Mapping[str, Any],
    on_buffer_full: str,
    buffer_ttl: timedelta,
    now: datetime,
    audit: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, bool]:
    active_count = (
        db.query(func.count(WorkflowSignalBuffer.id))
        .filter(
            WorkflowSignalBuffer.workspace_id == workspace_id,
            WorkflowSignalBuffer.consumed_at.is_(None),
            WorkflowSignalBuffer.expires_at > now,
        )
        .scalar()
        or 0
    )
    if active_count >= BUFFER_CAP_PER_WORKSPACE:
        if on_buffer_full == "raise":
            db.rollback()
            raise BufferFull(f"Signal buffer cap ({BUFFER_CAP_PER_WORKSPACE}) reached for workspace.")
        AuditService(db).add(
            workspace_id, None, "workflow_signal:buffer_dropped",
            resource_type="workflow_signal", resource_name=event_type,
            details={"event_type": event_type, "correlation_key": key, "cap": BUFFER_CAP_PER_WORKSPACE},
        )
        _write_manual_audit(db, workspace_id, audit, False, False)
        db.commit()
        return False, True
    db.add(WorkflowSignalBuffer(
        workspace_id=workspace_id, source=source, event_type=event_type, correlation_key=key,
        delivery_id=delivery_id, payload=dict(payload), received_at=now, expires_at=now + buffer_ttl,
    ))
    _write_manual_audit(db, workspace_id, audit, False, True)
    db.commit()
    return True, False


def _claim_or_buffer(
    db: Session,
    *,
    workspace_id: UUID,
    event_type: str,
    key: str,
    source: str,
    payload: Mapping[str, Any],
    delivery_id: Optional[str],
    on_buffer_full: str,
    buffer_ttl: timedelta,
    now: datetime,
    dedup_receipt: Optional[Tuple[str, str, str]] = None,
    audit: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[UUID], Optional[UUID], Optional[str], bool, bool, bool]:
    """Transaction 1: acquire advisory lock, check dedup atomically, claim OR buffer + audit, commit."""
    _acquire_signal_lock(db, workspace_id, event_type, key)
    if dedup_receipt is not None and not _insert_dedup_tx(db, workspace_id, dedup_receipt, now):
        db.rollback()
        return None, None, None, False, False, True
    waiter = _find_and_claim_waiter(
        db, workspace_id=workspace_id, source=source, event_type=event_type, key=key,
        payload=payload, now=now, audit=audit,
    )
    if waiter is not None:
        return waiter.id, waiter.run_id, waiter.step_id, False, False, False
    buffered, dropped = _buffer_signal(
        db, workspace_id=workspace_id, source=source, event_type=event_type, key=key,
        delivery_id=delivery_id, payload=payload, on_buffer_full=on_buffer_full,
        buffer_ttl=buffer_ttl, now=now, audit=audit,
    )
    return None, None, None, buffered, dropped, False


def _wake_claimed_waiter(db: Session, waiter_id: UUID, now: datetime) -> Any:
    """Transaction 2: lock ``WorkflowRun`` AFTER Transaction 1 committed (zero AB-BA deadlock). Returns ``Moved`` or ``None``."""
    from services.workflow_engine import move

    waiter = db.query(WorkflowSignalWaiter).filter(WorkflowSignalWaiter.id == waiter_id).first()
    if waiter is None or waiter.status != WAITER_CLAIMED:
        db.rollback()
        return None
    moving = move.hold(db, waiter.run_id, now=now, skip_locked=True)
    if moving is None:
        db.rollback()
        return None
    if moving.run.state not in OPEN_STATES:
        db.delete(waiter)
        db.commit()
        return None
    if moving.run.state == PAUSED:
        db.rollback()
        return None
    waiter = db.query(WorkflowSignalWaiter).filter(WorkflowSignalWaiter.id == waiter_id).with_for_update().first()
    if waiter is None or waiter.status != WAITER_CLAIMED:
        db.rollback()
        return None
    if moving.run.state == RUNNING and move._follow_the_mission(moving):
        step = moving.step(waiter.step_id)
        try:
            _complete_from_waiter(moving, step, waiter)
        except StepFailed as problem:
            moving.fails(waiter.step_id, str(problem))
        waiter.status = WAITER_DELIVERED
        waiter.delivered_at = now
        moving.db.flush()
        move._steps(moving)
        return move._save(moving)
    db.rollback()
    return None


def dispatch_signal(
    db: Session,
    *,
    workspace_id: UUID,
    event_type: str,
    correlation_key: Any,
    payload: Optional[Mapping[str, Any]] = None,
    source: str = "webhook_signal",
    delivery_id: Optional[str] = None,
    on_buffer_full: str = "raise",
    buffer_ttl: timedelta = DEFAULT_BUFFER_TTL,
    dedup_receipt: Optional[Tuple[str, str, str]] = None,
    audit: Optional[Mapping[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Claim oldest matching waiter OR buffer signal atomically with dedup/audit, then wake run."""
    ts = now or datetime.now(timezone.utc)
    key = validate_correlation_key(correlation_key)
    safe_payload = dict(webhook_profiles.scrub_secrets_only(payload or {})) if isinstance(payload, Mapping) else {}
    waiter_id, run_id, step_id, buffered, dropped, duplicate = _claim_or_buffer(
        db, workspace_id=workspace_id, event_type=event_type, key=key, source=source,
        payload=safe_payload, delivery_id=delivery_id, on_buffer_full=on_buffer_full,
        buffer_ttl=buffer_ttl, dedup_receipt=dedup_receipt, audit=audit, now=ts,
    )
    moved = _wake_claimed_waiter(db, waiter_id, ts) if waiter_id is not None else None
    out: Dict[str, Any] = {
        "matched": waiter_id is not None,
        "buffered": buffered,
        "dropped": dropped,
        "run_id": str(run_id) if run_id else None,
        "step_id": step_id,
    }
    if duplicate:
        out["duplicate"] = True
    if moved is not None:
        out["moved"] = moved
    return out


def sweep_claimed_waiters(db: Session, *, now: Optional[datetime] = None, limit: int = 50) -> List[Any]:
    """Idempotently re-wake ``claimed`` waiters older than 30s whose ``WorkflowRun`` is still active.

    Returns the list of non-empty ``Moved`` objects so callers (e.g. ``WorkflowClock``) dispatch
    their claims and notices identically to normal run advancement.
    """
    ts = now or datetime.now(timezone.utc)
    cutoff = ts - CLAIMED_SWEEP_AGE
    rows = (
        db.query(WorkflowSignalWaiter.id)
        .filter(WorkflowSignalWaiter.status == WAITER_CLAIMED, WorkflowSignalWaiter.claimed_at < cutoff)
        .order_by(WorkflowSignalWaiter.claimed_at.asc())
        .limit(limit)
        .all()
    )
    db.commit()
    moved_list: List[Any] = []
    for (waiter_id,) in rows:
        moved = _wake_claimed_waiter(db, waiter_id, ts)
        if moved is not None:
            moved_list.append(moved)
    return moved_list


def cleanup_waiters_for_run(db: Session, run_id: UUID) -> int:
    """Delete waiting and claimed waiters for a stopped/finished/failed run so dead runs never steal signals."""
    deleted = (
        db.query(WorkflowSignalWaiter)
        .filter(WorkflowSignalWaiter.run_id == run_id, WorkflowSignalWaiter.status.in_((WAITER_WAITING, WAITER_CLAIMED)))
        .delete(synchronize_session="fetch")
    )
    return int(deleted or 0)


def create_endpoint(
    db: Session,
    workspace_id: UUID,
    *,
    event_type: str,
    created_by: int,
    signature_profile: Optional[str] = None,
    secret: Optional[str] = None,
    correlation_key_path: Optional[str] = None,
    correlation_key_header: Optional[str] = None,
) -> Tuple[WorkflowSignalEndpoint, Optional[str]]:
    """Provision a signed inbound signal callback endpoint. Never echoes customer-supplied secrets."""
    if not editions.current().allows_autonomous_webhook_triggers:
        raise SignalForbiddenInEdition("External signal endpoints are forbidden on this edition.")
    ev = (event_type or "").strip()
    if not ev or len(ev) > 255:
        raise InvalidSignalInput("event_type must be a non-empty string up to 255 characters.")
    profile = signature_profile or webhook_profiles.STANDARD_WEBHOOKS
    if profile not in webhook_profiles.ALL_PROFILES:
        raise InvalidSignalInput(f"Unknown signature_profile: {profile!r}.")
    if correlation_key_path and not _ENDPOINT_PATH_RE.fullmatch(correlation_key_path):
        raise InvalidSignalInput("correlation_key_path must be a valid dotted path.")
    if secret is not None:
        webhook_profiles.validate_secret(profile, secret)
        to_store, shown_once = secret, None
    else:
        generated = webhook_profiles.generate_secret(profile)
        if generated is None:
            raise InvalidSignalInput(f"Supply a signing secret for {profile}.")
        to_store, shown_once = generated, generated
    row = WorkflowSignalEndpoint(
        id=uuid4(),
        workspace_id=workspace_id,
        event_type=ev,
        signature_profile=profile,
        secret_encrypted=get_encryption_service().encrypt(to_store),
        correlation_key_path=correlation_key_path,
        correlation_key_header=correlation_key_header.lower().strip() if correlation_key_header else None,
        created_by=created_by,
    )
    db.add(row)
    db.flush()
    AuditService(db).add(
        workspace_id, created_by, "workflow_signal_endpoint:created",
        resource_type="workflow_signal_endpoint", resource_id=row.id, resource_name=ev,
        details={"event_type": ev, "signature_profile": profile},
    )
    return row, shown_once


def list_waiters(
    db: Session,
    workspace_id: UUID,
    *,
    run_id: Optional[UUID] = None,
    event_type: Optional[str] = None,
    status: Optional[str] = None,
) -> List[Dict[str, Any]]:
    query = db.query(WorkflowSignalWaiter).filter(WorkflowSignalWaiter.workspace_id == workspace_id)
    if run_id is not None:
        query = query.filter(WorkflowSignalWaiter.run_id == run_id)
    if event_type is not None:
        query = query.filter(WorkflowSignalWaiter.event_type == event_type)
    if status is not None:
        query = query.filter(WorkflowSignalWaiter.status == status)
    rows = query.order_by(WorkflowSignalWaiter.created_at.desc()).limit(200).all()
    return [
        {
            "id": str(r.id),
            "run_id": str(r.run_id),
            "step_id": r.step_id,
            "source": r.source,
            "event_type": r.event_type,
            "correlation_key": r.correlation_key,
            "status": r.status,
            "expires_at": r.expires_at.isoformat() if r.expires_at else "",
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
        for r in rows
    ]


def _extract_correlation_key(endpoint: WorkflowSignalEndpoint, headers: Mapping[str, str], payload: Mapping[str, Any]) -> Any:
    if endpoint.correlation_key_header:
        val = headers.get(endpoint.correlation_key_header.lower())
        if val:
            return val
    if endpoint.correlation_key_path:
        try:
            return look_up(endpoint.correlation_key_path, payload)
        except Exception:  # noqa: BLE001 — handled as invalid key
            return None
    return payload.get("correlation_key")


def _verify_and_parse_callback(
    db: Session,
    endpoint_id: UUID,
    raw_body: bytes,
    norm_headers: Mapping[str, str],
    ts: datetime,
) -> Tuple[WorkflowSignalEndpoint, Mapping[str, Any], Any]:
    endpoint = (
        db.query(WorkflowSignalEndpoint)
        .filter(WorkflowSignalEndpoint.id == endpoint_id, WorkflowSignalEndpoint.disabled_at.is_(None))
        .first()
    )
    if endpoint is None or not endpoint.secret_encrypted:
        raise SignalNotSigned("This call is not signed for anything here.")
    try:
        secret = get_encryption_service().decrypt(endpoint.secret_encrypted)
    except Exception as problem:
        raise SignalNotSigned("This call is not signed for anything here.") from problem
    verified = webhook_profiles.verify(endpoint.signature_profile, secret, norm_headers, raw_body, now=ts)
    if not verified.ok:
        raise SignalNotSigned("This call is not signed for anything here.")
    if not editions.current().allows_autonomous_webhook_triggers:
        raise SignalForbiddenInEdition("External signal callbacks are forbidden on this edition.")
    try:
        import json
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception as problem:
        raise InvalidSignalInput("Request body must be valid JSON.") from problem
    if not isinstance(payload, Mapping):
        raise InvalidSignalInput("Request body must be a JSON object.")
    return endpoint, payload, verified


def receive_endpoint_signal(
    db: Session,
    endpoint_id: UUID,
    raw_body: bytes,
    headers: Mapping[str, str],
    *,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Authenticate signed inbound signal callback, deduplicate replays, and dispatch via ``dispatch_signal``."""
    ts = now or datetime.now(timezone.utc)
    norm_headers = webhook_profiles.normalize_headers(headers)
    endpoint, payload, verified = _verify_and_parse_callback(db, endpoint_id, raw_body, norm_headers, ts)
    key = validate_correlation_key(_extract_correlation_key(endpoint, norm_headers, payload))
    ws_id, ev_type, delivery = endpoint.workspace_id, endpoint.event_type, verified.delivery_key
    dedup_key = (verified.dedup_key or verified.payload_sha256)[:255]
    source_key = f"ep:{endpoint.id.hex}"[:32]
    db.commit()  # release read tx before advisory-lock tx (dedup commits atomically with claim/buffer)
    return dispatch_signal(
        db, workspace_id=ws_id, event_type=ev_type, correlation_key=key, payload=payload,
        source="webhook_signal", delivery_id=delivery, on_buffer_full="raise",
        dedup_receipt=(source_key, ev_type, dedup_key), now=ts,
    )
