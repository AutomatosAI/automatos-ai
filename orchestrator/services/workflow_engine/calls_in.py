"""PRD-320 US-403 & PRD-324 Wave 2: a signed call from another system starts a run.

Verification runs lock-free against the active secret (and unexpired grace-window ``previous_secret_encrypted``)
before any ``FOR UPDATE`` row lock is taken. Post-auth, per-workspace rate limiting (``WORKFLOW_CALLS_WORKSPACE_RPM``)
runs before acquiring ``FOR UPDATE`` to recheck ``turned_off_at IS NULL`` and that the matched secret digest is still
valid (TOCTOU guard), then inserts the ``WorkflowRun`` idempotently.

For ``shopify_hmac`` and ``github_hmac``, replay deduplication is bound to the authenticated body digest
(``SHA-256(raw_body)``) plus a 7-day check on ``workflow_webhook_deliveries``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.widgets.rate_limit import RateLimitStore
from config import config
from core.credentials.encryption import get_encryption_service
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowStart
from services.workflow_engine import by_itself, due, store, webhook_deliveries, webhook_profiles
from services.workflow_engine.format import starting
from services.workflow_engine.start import CannotStart

OLDEST_SECONDS = webhook_profiles.OLDEST_SECONDS
MAX_ID = webhook_profiles.MAX_ID
VERSION = "v1"
RATE_WINDOW_SECONDS = 60
RATE_PREFIX = "workflow_calls_ws"
RATE_LABEL = "workflow calls workspace rate limiter"

# Module-level so tests can inject a fake Redis (RateLimitStore's redis_factory seam).
_rate_store = RateLimitStore()


class NotSigned(PermissionError):
    """Nobody here is waiting for this call, or its signature is wrong, or it is too old."""


class ForbiddenInEdition(PermissionError):
    """The call was signed, but this edition forbids autonomous webhook triggers (403)."""


class TooManyCalls(RuntimeError):
    """The workspace exceeded its post-auth webhook rate limit (429)."""

    def __init__(self, message: str, retry_after: int = RATE_WINDOW_SECONDS) -> None:
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))


class NotNow(RuntimeError):
    """It was signed, and starts nothing now. Sending it again later can."""


class NotAccepted(ValueError):
    """It was signed, and cannot start a run as it is."""


class DeliveryConflict(ValueError):
    """The same ``delivery_key`` was reused with a different ``payload_sha256`` (409 Conflict)."""


@dataclass(frozen=True)
class Call:
    id: str
    timestamp: str
    signatures: str
    body: bytes
    headers: Optional[Mapping[str, str]] = None


RateChecker = Callable[[UUID], Tuple[bool, int]]


def _default_rate_check(workspace_id: UUID) -> Tuple[bool, int]:
    limit = max(1, int(config.WORKFLOW_CALLS_WORKSPACE_RPM))
    allowed, _lim, _rem, reset = _rate_store.check(f"{RATE_PREFIX}:{workspace_id}", limit, RATE_WINDOW_SECONDS, label=RATE_LABEL)
    return allowed, int(reset)


def _headers_of(call: Call) -> Dict[str, str]:
    base = {str(k).lower(): str(v) for k, v in (call.headers or {}).items()}
    if call.id and "webhook-id" not in base:
        base["webhook-id"] = call.id
    if call.timestamp and "webhook-timestamp" not in base:
        base["webhook-timestamp"] = call.timestamp
    if call.signatures and "webhook-signature" not in base:
        base["webhook-signature"] = call.signatures
    return base


def _decrypt_secrets(row: WorkflowStart, now: datetime) -> Tuple[Optional[str], Optional[str]]:
    enc = get_encryption_service()
    active = enc.decrypt(row.secret_encrypted) if row.secret_encrypted else None
    previous: Optional[str] = None
    if row.previous_secret_encrypted and row.previous_secret_expires_at is not None and row.previous_secret_expires_at > now:
        previous = enc.decrypt(row.previous_secret_encrypted)
    return active, previous


def _digest_still_valid(row: Optional[WorkflowStart], profile: str, matched_digest: str, now: datetime) -> bool:
    if row is None or row.turned_off_at is not None or not row.secret_encrypted:
        return False
    if (row.signature_profile or webhook_profiles.STANDARD_WEBHOOKS) != profile:
        return False
    active, previous = _decrypt_secrets(row, now)
    if active and webhook_profiles.secret_digest(active) == matched_digest:
        return True
    return bool(previous and webhook_profiles.secret_digest(previous) == matched_digest)


def _record(
    db: Session,
    row: WorkflowStart,
    profile: str,
    outcome: str,
    status: int,
    now: datetime,
    *,
    delivery_key: Optional[str] = None,
    payload_sha: Optional[str] = None,
    run_id: Optional[UUID] = None,
    error: Optional[str] = None,
    payload: Optional[Mapping[str, Any]] = None,
    redact_fields: Tuple[str, ...] = (),
) -> None:
    webhook_deliveries.record_delivery(
        db, workspace_id=row.workspace_id, definition_id=row.definition_id, start_id=row.id,
        signature_profile=profile, outcome=outcome, http_status=status,
        delivery_key=delivery_key, payload_sha256=payload_sha, run_id=run_id, error=error,
        parsed_body=payload, redact_fields=redact_fields, now=now,
    )


def _reject_auth(db: Session, row: WorkflowStart, profile: str, now: datetime) -> None:
    _record(db, row, profile, webhook_deliveries.OUTCOME_REJECTED_AUTH, 401, now, error="Signature verification failed.")
    db.commit()
    raise NotSigned("This call is not signed for anything here.")


def _body(call: Call) -> Dict[str, Any]:
    try:
        said = json.loads(call.body or b"{}")
    except ValueError as problem:
        raise NotAccepted("The body has to be JSON.") from problem
    if not isinstance(said, dict):
        raise NotAccepted("The body has to be a JSON object.")
    return said


def _resolve_dedup_key(profile: str, result: webhook_profiles.VerificationResult, payload: Mapping[str, Any]) -> Tuple[str, Optional[str]]:
    if profile == webhook_profiles.STRIPE_V1:
        event_id = payload.get("id")
        if not isinstance(event_id, str) or not (0 < len(event_id) <= MAX_ID):
            raise NotAccepted("Stripe webhook payload must include a string id (1..200 characters).")
        return f"webhook:{webhook_profiles.STRIPE_V1}:{event_id}", event_id
    return result.dedup_key or f"webhook:{profile}:{result.payload_sha256}", result.delivery_key


def _check_delivery_key_conflict(
    db: Session, row: WorkflowStart, profile: str, delivery_key: Optional[str],
    payload_sha: str, payload: Mapping[str, Any], redact_fields: Tuple[str, ...], now: datetime,
) -> None:
    if not delivery_key:
        return
    prior = webhook_deliveries.find_by_delivery_key(db, row.workspace_id, row.id, delivery_key, now)
    if prior is None or not prior.payload_sha256 or prior.payload_sha256 == payload_sha:
        return
    _record(
        db, row, profile, webhook_deliveries.OUTCOME_CONFLICT, 409, now,
        delivery_key=delivery_key, payload_sha=payload_sha,
        error="Delivery key was reused with a different payload SHA-256.",
        payload=payload, redact_fields=redact_fields,
    )
    db.commit()
    raise DeliveryConflict("Delivery key was already seen with a different payload.")


def _check_existing(
    db: Session, row: WorkflowStart, profile: str, key: str, delivery_key: Optional[str],
    payload_sha: str, payload: Mapping[str, Any], redact_fields: Tuple[str, ...], now: datetime,
) -> Optional[WorkflowRun]:
    _check_delivery_key_conflict(db, row, profile, delivery_key, payload_sha, payload, redact_fields, now)
    if (before := due.with_key(db, row.definition_id, key)) is not None:
        _record(db, row, profile, webhook_deliveries.OUTCOME_DUPLICATE, 200, now,
                delivery_key=delivery_key, payload_sha=payload_sha, run_id=before.id,
                payload=payload, redact_fields=redact_fields)
        return before
    if profile not in webhook_profiles.BODY_DEDUP_PROFILES:
        return None
    prior = webhook_deliveries.already_seen_body(db, row.workspace_id, row.id, payload_sha, now)
    if prior is not None and prior.outcome == webhook_deliveries.OUTCOME_REJECTED_PAYLOAD:
        raise NotAccepted("It could not start a run. The workflow's page says why.")
    if prior is not None and prior.run_id is not None and (prior_run := db.get(WorkflowRun, prior.run_id)) is not None:
        _record(db, row, profile, webhook_deliveries.OUTCOME_DUPLICATE, 200, now,
                delivery_key=delivery_key, payload_sha=payload_sha, run_id=prior_run.id,
                payload=payload, redact_fields=redact_fields)
        return prior_run
    return None


def _start_and_record(
    db: Session, row: WorkflowStart, found: WorkflowDefinition, starts: Mapping[str, Any],
    profile: str, key: str, delivery_key: Optional[str], payload_sha: str,
    payload: Dict[str, Any], redact_fields: Tuple[str, ...], now: datetime,
) -> Tuple[WorkflowRun, bool]:
    problems: List[str] = []
    may_run = store.may_run(db, found)
    body_schema = store.body_of(may_run).get("facts") if may_run else None
    try:
        with db.begin_nested():
            run = _start(db, row, starts, payload, key, now, problems, facts_schema=body_schema, redact_fields=redact_fields)
    except IntegrityError:
        existing = due.with_key(db, row.definition_id, key)
        if existing is None:
            raise
        _record(db, row, profile, webhook_deliveries.OUTCOME_DUPLICATE, 200, now,
                delivery_key=delivery_key, payload_sha=payload_sha, run_id=existing.id,
                payload=payload, redact_fields=redact_fields)
        return existing, False
    except CannotStart as problem:
        due.say(db, row, found, [str(problem)], [], now)
        _record(db, row, profile, webhook_deliveries.OUTCOME_REJECTED_PAYLOAD, 422, now,
                delivery_key=delivery_key, payload_sha=payload_sha, error=str(problem),
                payload=payload, redact_fields=redact_fields)
        db.commit()
        raise NotAccepted("It could not start a run. The workflow's page says why.") from problem
    if run is None:
        due.say(db, row, found, problems, [], now)
        _record(db, row, profile, webhook_deliveries.OUTCOME_FAILED_START, 503, now,
                delivery_key=delivery_key, payload_sha=payload_sha, error=problems[0],
                payload=payload, redact_fields=redact_fields)
        db.commit()
        raise NotNow(problems[0])
    due.say(db, row, found, [], [run.id], now)
    _record(db, row, profile, webhook_deliveries.OUTCOME_ACCEPTED, 202, now,
            delivery_key=delivery_key, payload_sha=payload_sha, run_id=run.id,
            payload=payload, redact_fields=redact_fields)
    return run, True


def _authenticate_lock_free(
    db: Session, start_id: UUID, call: Call, now: datetime,
) -> Tuple[WorkflowStart, str, webhook_profiles.VerificationResult, str]:
    row = (
        db.query(WorkflowStart)
        .filter(WorkflowStart.id == start_id, WorkflowStart.sort == starting.WEBHOOK, WorkflowStart.turned_off_at.is_(None))
        .first()
    )
    if row is None or not row.secret_encrypted:
        raise NotSigned("This call is not signed for anything here.")
    profile = row.signature_profile or webhook_profiles.STANDARD_WEBHOOKS
    active_secret, prev_secret = _decrypt_secrets(row, now)
    result, matched_digest = webhook_profiles.verify_any_secret(
        profile, active_secret or "", prev_secret, row.previous_secret_expires_at, _headers_of(call), call.body, now,
    )
    if not result.ok or matched_digest is None:
        _reject_auth(db, row, profile, now)
    return row, profile, result, matched_digest  # type: ignore[return-value]


def _check_edition_and_rate(
    db: Session, row: WorkflowStart, profile: str, result: webhook_profiles.VerificationResult,
    now: datetime, rate_checker: Optional[RateChecker],
) -> None:
    if by_itself.forbidden(row.sort):
        _record(db, row, profile, webhook_deliveries.OUTCOME_FORBIDDEN_EDITION, 403, now,
                delivery_key=result.delivery_key, payload_sha=result.payload_sha256, error=by_itself.NOT_IN_THIS_EDITION)
        db.commit()
        raise ForbiddenInEdition(by_itself.NOT_IN_THIS_EDITION)
    allowed, reset_seconds = (rate_checker or _default_rate_check)(row.workspace_id)
    if not allowed:
        _record(db, row, profile, webhook_deliveries.OUTCOME_RATE_LIMITED, 429, now,
                delivery_key=result.delivery_key, payload_sha=result.payload_sha256, error="Workspace webhook rate limit exceeded.")
        db.commit()
        raise TooManyCalls("Too many webhook calls for this workspace. Try again shortly.", retry_after=reset_seconds)


def receive(
    db: Session,
    start_id: UUID,
    call: Call,
    now: Optional[datetime] = None,
    *,
    rate_checker: Optional[RateChecker] = None,
) -> Tuple[WorkflowRun, bool]:
    """The run, and whether this call started it. Verifies signature lock-free before any ``FOR UPDATE``."""
    now = now or datetime.now(timezone.utc)
    row, profile, result, matched_digest = _authenticate_lock_free(db, start_id, call, now)
    _check_edition_and_rate(db, row, profile, result, now, rate_checker)
    locked = (
        db.query(WorkflowStart)
        .filter(WorkflowStart.id == start_id, WorkflowStart.sort == starting.WEBHOOK)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if not _digest_still_valid(locked, profile, matched_digest, now):
        _reject_auth(db, row, profile, now)
    assert locked is not None
    found = db.get(WorkflowDefinition, locked.definition_id)
    starts = by_itself.starts_of(db, found)[1]
    redact_fields = tuple(starts.get("redact_fields") or ())
    payload: Optional[Dict[str, Any]] = None
    try:
        payload = _body(call)
        key, delivery_key = _resolve_dedup_key(profile, result, payload)
    except NotAccepted as problem:
        _record(db, locked, profile, webhook_deliveries.OUTCOME_REJECTED_PAYLOAD, 422, now,
                delivery_key=result.delivery_key, payload_sha=result.payload_sha256, error=str(problem),
                payload=payload, redact_fields=redact_fields)
        db.commit()
        raise
    existing = _check_existing(db, locked, profile, key, delivery_key, result.payload_sha256, payload, redact_fields, now)
    if existing is not None:
        return existing, False
    return _start_and_record(
        db, locked, found, starts, profile, key, delivery_key, result.payload_sha256, payload, redact_fields, now,
    )


def _start(
    db: Session, row: WorkflowStart, starts: Mapping[str, Any], body: Dict[str, Any], key: str,
    now: datetime, problems: List[str], *, facts_schema: Optional[Mapping[str, Any]] = None,
    redact_fields: Tuple[str, ...] = (),
) -> Optional[WorkflowRun]:
    if (why := due.stops(db, row, starts)) is not None:
        problems.append(why)
        return None
    if not due.room(db, row, now, problems):
        return None
    return due.begin(
        db, row, starts, {"body": body}, key, {"call": key.partition(":")[2]},
        facts_schema=facts_schema, redact_fields=redact_fields,
    )


def is_signed(secret: str, call: Call, now: datetime) -> bool:
    return webhook_profiles.verify(webhook_profiles.STANDARD_WEBHOOKS, secret, _headers_of(call), call.body, now).ok


def sign(secret: str, call_id: str, timestamp: str, body: bytes) -> str:
    return webhook_profiles.sign_standard(secret, call_id, timestamp, body)
