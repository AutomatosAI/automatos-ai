"""
Automatos Alert Ingest — FastAPI Router

Receives AlertManager webhook payloads, deduplicates by fingerprint,
and stores in the infrastructure_alerts table.

Usage:
    from automatos_alerts import create_alerts_router
    app.include_router(create_alerts_router(get_db), prefix="/api")
"""

import hashlib
import hmac
import json
import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel

from config import config
from core.auth.super_admin import require_super_admin

logger = logging.getLogger(__name__)

BEARER_PREFIX = "Bearer "
TOKEN_NOT_CONFIGURED = "Alert ingest token not configured"


# ─────────────────────────────────────────────
# Pydantic Models
# ─────────────────────────────────────────────
class AlertLabel(BaseModel):
    alertname: str
    severity: Optional[str] = "unknown"
    service: Optional[str] = None
    instance: Optional[str] = None
    job: Optional[str] = None


class AlertAnnotation(BaseModel):
    summary: Optional[str] = None
    description: Optional[str] = None
    runbook_url: Optional[str] = None


class Alert(BaseModel):
    status: str  # "firing" or "resolved"
    labels: dict
    annotations: dict = {}
    startsAt: Optional[str] = None
    endsAt: Optional[str] = None
    generatorURL: Optional[str] = None
    fingerprint: Optional[str] = None


class AlertManagerPayload(BaseModel):
    version: Optional[str] = None
    groupKey: Optional[str] = None
    truncatedAlerts: Optional[int] = 0
    status: str  # "firing" or "resolved"
    receiver: Optional[str] = None
    groupLabels: dict = {}
    commonLabels: dict = {}
    commonAnnotations: dict = {}
    externalURL: Optional[str] = None
    alerts: list[Alert]


# ─────────────────────────────────────────────
# SQL for infrastructure_alerts table
# ─────────────────────────────────────────────
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS infrastructure_alerts (
    id SERIAL PRIMARY KEY,
    workspace_id UUID NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    fingerprint VARCHAR(64) NOT NULL,
    alertname VARCHAR(255) NOT NULL,
    severity VARCHAR(32) NOT NULL DEFAULT 'unknown',
    status VARCHAR(32) NOT NULL DEFAULT 'firing',
    service VARCHAR(255),
    instance VARCHAR(255),
    labels JSONB NOT NULL DEFAULT '{}',
    annotations JSONB NOT NULL DEFAULT '{}',
    starts_at TIMESTAMPTZ,
    ends_at TIMESTAMPTZ,
    generator_url TEXT,
    receiver VARCHAR(255),
    raw_payload JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ,
    UNIQUE(fingerprint, starts_at)
);

CREATE INDEX IF NOT EXISTS idx_infra_alerts_fingerprint ON infrastructure_alerts(fingerprint);
CREATE INDEX IF NOT EXISTS idx_infra_alerts_status ON infrastructure_alerts(status);
CREATE INDEX IF NOT EXISTS idx_infra_alerts_severity ON infrastructure_alerts(severity);
CREATE INDEX IF NOT EXISTS idx_infra_alerts_alertname ON infrastructure_alerts(alertname);
CREATE INDEX IF NOT EXISTS idx_infra_alerts_created ON infrastructure_alerts(created_at DESC);
ALTER TABLE infrastructure_alerts ADD COLUMN IF NOT EXISTS workspace_id UUID NULL REFERENCES workspaces(id) ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS idx_infra_alerts_workspace_status_created
    ON infrastructure_alerts(workspace_id, status, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS uq_infra_alerts_workspace_fp_starts
    ON infrastructure_alerts(workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_infra_alerts_global_fp_starts
    ON infrastructure_alerts(fingerprint, starts_at) WHERE workspace_id IS NULL;
"""

# ─────────────────────────────────────────────
# Upsert query (dedup by fingerprint + starts_at, partial index for NULL workspace_id)
# ─────────────────────────────────────────────
UPSERT_SQL = """
INSERT INTO infrastructure_alerts
    (fingerprint, alertname, severity, status, service, instance,
     labels, annotations, starts_at, ends_at, generator_url, receiver, raw_payload)
VALUES
    (:fingerprint, :alertname, :severity, :status, :service, :instance,
     :labels, :annotations, :starts_at, :ends_at, :generator_url, :receiver, :raw_payload)
ON CONFLICT (fingerprint, starts_at) WHERE workspace_id IS NULL DO UPDATE SET
    status = EXCLUDED.status,
    ends_at = EXCLUDED.ends_at,
    annotations = EXCLUDED.annotations,
    raw_payload = EXCLUDED.raw_payload,
    updated_at = NOW(),
    resolved_at = CASE
        WHEN EXCLUDED.status = 'resolved' THEN NOW()
        ELSE infrastructure_alerts.resolved_at
    END
WHERE infrastructure_alerts.workspace_id IS NULL
RETURNING id;
"""


def _compute_fingerprint(labels: dict) -> str:
    """Stable fingerprint from sorted label pairs."""
    canonical = json.dumps(labels, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _parse_timestamp(ts: Optional[str]) -> Optional[datetime]:
    if not ts or ts == "0001-01-01T00:00:00Z":
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def _upsert_alert(db, alert: "Alert", receiver: Optional[str]) -> None:
    """One AlertManager alert into ``infrastructure_alerts``, keyed by its fingerprint."""
    fingerprint = alert.fingerprint or _compute_fingerprint(alert.labels)
    alertname = alert.labels.get("alertname", "unknown")
    severity = alert.labels.get("severity", "unknown")
    service = alert.labels.get("service", alert.labels.get("job", None))
    instance = alert.labels.get("instance", None)

    from sqlalchemy import text
    db.execute(
        text(UPSERT_SQL),
        {
            "fingerprint": fingerprint,
            "alertname": alertname,
            "severity": severity,
            "status": alert.status,
            "service": service,
            "instance": instance,
            "labels": json.dumps(alert.labels),
            "annotations": json.dumps(alert.annotations),
            "starts_at": _parse_timestamp(alert.startsAt),
            "ends_at": _parse_timestamp(alert.endsAt),
            "generator_url": alert.generatorURL,
            "receiver": receiver,
            "raw_payload": json.dumps(alert.model_dump()),
        },
    )


WORKSPACE_UPSERT_SQL = """
INSERT INTO infrastructure_alerts
    (workspace_id, fingerprint, alertname, severity, status, service, instance,
     labels, annotations, starts_at, ends_at, generator_url, receiver, raw_payload,
     resolved_at)
VALUES
    (:workspace_id, :fingerprint, :alertname, :severity, :status, :service, :instance,
     CAST(:labels AS jsonb), CAST(:annotations AS jsonb), :starts_at, :ends_at,
     :generator_url, :receiver, CAST(:raw_payload AS jsonb),
     CASE WHEN :status = 'resolved' THEN NOW() ELSE NULL END)
ON CONFLICT (workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL DO UPDATE SET
    status = EXCLUDED.status,
    ends_at = EXCLUDED.ends_at,
    annotations = COALESCE(infrastructure_alerts.annotations, CAST('{}' AS jsonb)) || EXCLUDED.annotations,
    raw_payload = EXCLUDED.raw_payload,
    updated_at = NOW(),
    resolved_at = CASE
        WHEN EXCLUDED.status = 'resolved' THEN NOW()
        ELSE infrastructure_alerts.resolved_at
    END
WHERE infrastructure_alerts.workspace_id IS NULL
RETURNING id;
"""


def _workspace_alert_params(
    *,
    workspace_id,
    fingerprint: str,
    alertname: str,
    severity: str,
    status: str,
    starts_utc: datetime,
    ends_utc: Optional[datetime],
    service: Optional[str],
    instance: Optional[str],
    labels: Optional[dict],
    annotations: Optional[dict],
    generator_url: Optional[str],
    receiver: Optional[str],
    raw_payload: Optional[dict],
) -> dict:
    return {
        "workspace_id": str(workspace_id),
        "fingerprint": str(fingerprint)[:64],
        "alertname": str(alertname)[:255],
        "severity": str(severity or "warning")[:32],
        "status": str(status)[:32],
        "service": str(service)[:255] if service else None,
        "instance": str(instance)[:255] if instance else None,
        "labels": json.dumps(labels or {}, default=str),
        "annotations": json.dumps(annotations or {}, default=str),
        "starts_at": starts_utc,
        "ends_at": ends_utc,
        "generator_url": generator_url,
        "receiver": receiver,
        "raw_payload": json.dumps(raw_payload or {}, default=str),
    }


_WORKSPACE_UPDATE_SQL = """
UPDATE infrastructure_alerts SET
    status = :status,
    ends_at = :ends_at,
    annotations = COALESCE(infrastructure_alerts.annotations, CAST('{}' AS jsonb)) || CAST(:annotations AS jsonb),
    raw_payload = CAST(:raw_payload AS jsonb),
    updated_at = NOW(),
    resolved_at = CASE
        WHEN :status = 'resolved' THEN NOW()
        ELSE infrastructure_alerts.resolved_at
    END
WHERE workspace_id = :workspace_id AND fingerprint = :fingerprint AND starts_at = :starts_at
RETURNING id;
"""


def _execute_workspace_upsert(db, params: dict) -> Optional[int]:
    """Update existing same-workspace row first so Stage 1's legacy UNIQUE(fingerprint, starts_at) never blocks resolve."""
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError

    row = db.execute(text(_WORKSPACE_UPDATE_SQL), params).fetchone()
    if row is not None:
        return int(row[0])
    try:
        with db.begin_nested():
            row = db.execute(text(WORKSPACE_UPSERT_SQL), params).fetchone()
        return int(row[0]) if row is not None else None
    except IntegrityError as exc:
        if "infrastructure_alerts_fingerprint_starts_at_key" in str(exc):
            return None
        raise


def upsert_workspace_alert(
    db,
    *,
    workspace_id,
    fingerprint: str,
    alertname: str,
    severity: str,
    status: str,
    starts_at: datetime,
    ends_at: Optional[datetime] = None,
    service: Optional[str] = None,
    instance: Optional[str] = None,
    labels: Optional[dict] = None,
    annotations: Optional[dict] = None,
    generator_url: Optional[str] = None,
    receiver: Optional[str] = "dashboard-threshold",
    raw_payload: Optional[dict] = None,
) -> Optional[int]:
    """Internal workspace-scoped alert upsert (PRD-308 §5.4). Never uses HTTP loopback."""
    if workspace_id is None:
        raise ValueError("workspace_id is required for workspace-scoped alert upsert")
    if starts_at is None:
        raise ValueError("starts_at must be non-null to satisfy UNIQUE(workspace_id, fingerprint, starts_at)")

    from datetime import timezone as _tz

    starts_utc = starts_at if starts_at.tzinfo is not None else starts_at.replace(tzinfo=_tz.utc)
    ends_utc = ends_at if ends_at is None or ends_at.tzinfo is not None else ends_at.replace(tzinfo=_tz.utc)
    params = _workspace_alert_params(
        workspace_id=workspace_id, fingerprint=fingerprint, alertname=alertname, severity=severity,
        status=status, starts_utc=starts_utc, ends_utc=ends_utc, service=service, instance=instance,
        labels=labels, annotations=annotations, generator_url=generator_url, receiver=receiver,
        raw_payload=raw_payload,
    )
    alert_id = _execute_workspace_upsert(db, params)
    if alert_id is not None and str(status).lower() == "firing":
        _maybe_enqueue_workspace_alert_event(
            db, workspace_id=workspace_id, fingerprint=params["fingerprint"], alertname=params["alertname"],
            severity=params["severity"], starts_utc=starts_utc, labels=labels or {}, annotations=annotations or {},
        )
    return alert_id


def _normalize_alert_severity(raw: str) -> str:
    sev = (raw or "warning").strip().lower()
    return "warning" if sev == "warn" else sev


def _maybe_enqueue_workspace_alert_event(
    db,
    *,
    workspace_id,
    fingerprint: str,
    alertname: str,
    severity: str,
    starts_utc: datetime,
    labels: dict,
    annotations: dict,
) -> None:
    """PRD-324 W3: enqueue ONLY workspace-scoped alerts (never global NULL-workspace alerts)."""
    try:
        from uuid import UUID
        from services.workflow_engine.event_bridge import SOURCE_ALERT, WorkflowEvent, enqueue_event

        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        norm_sev = _normalize_alert_severity(severity)
        payload = {
            "fingerprint": fingerprint,
            "alertname": alertname,
            "severity": norm_sev,
            "labels": {**labels, "alertname": alertname, "severity": norm_sev},
            "annotations": dict(annotations),
        }
        with db.begin_nested():
            enqueue_event(db, WorkflowEvent(
                workspace_id=ws_uuid,
                source=SOURCE_ALERT,
                connection_key="alertmanager",
                event_type=f"alert.{alertname}",
                delivery_id=f"{fingerprint}:{starts_utc.isoformat()}",
                correlation_key=fingerprint,
                severity=norm_sev,
                payload=payload,
            ))
    except Exception:  # noqa: BLE001 — additive emitter must never break alert ingest
        logger.debug("[event-bridge] failed to enqueue workspace alert %s", fingerprint, exc_info=True)


def require_ingest_token(authorization: Optional[str]) -> None:
    """Accept an ingest only when ``ALERT_INGEST_TOKEN`` is configured and ``authorization`` is
    ``Bearer <token>`` (compared in constant time).

    The answers follow ``POST /api/github/webhook``: no token configured is 500; no
    ``Authorization`` header is 401 "Missing token"; any other value is 401 "Invalid token".
    """
    token = config.ALERT_INGEST_TOKEN or ""
    if not token:
        logger.error("ALERT_INGEST_TOKEN not configured — rejecting alert ingest")
        raise HTTPException(status_code=500, detail=TOKEN_NOT_CONFIGURED)
    if not authorization:
        logger.warning("Alert ingest rejected: no Authorization header")
        raise HTTPException(status_code=401, detail="Missing token")
    expected = f"{BEARER_PREFIX}{token}"
    if not hmac.compare_digest(authorization.encode(), expected.encode()):
        logger.warning("Alert ingest rejected: invalid token")
        raise HTTPException(status_code=401, detail="Invalid token")


def _ingest_alerts(payload: "AlertManagerPayload", db, authorization: Optional[str],
                   x_alert_source: Optional[str], x_alert_priority: Optional[str]) -> dict:
    """The ingest route's work (F105: a plain def, run in the threadpool): check the bearer
    token, upsert each alert, and count what was stored and what failed."""
    require_ingest_token(authorization)

    processed = 0
    errors = 0

    for alert in payload.alerts:
        try:
            # A savepoint each: a statement Postgres refuses would otherwise abort the whole
            # transaction, and the commit below would keep none of the alerts.
            with db.begin_nested():
                _upsert_alert(db, alert, payload.receiver)
            processed += 1
        except Exception:  # noqa: BLE001 — one bad alert is counted; the batch goes on
            logger.exception("Failed to process alert %s", alert.labels)
            errors += 1

    db.commit()

    logger.info(
        f"Alert ingest: {processed} processed, {errors} errors, "
        f"source={x_alert_source}, priority={x_alert_priority}"
    )

    return {
        "status": "ok",
        "processed": processed,
        "errors": errors,
    }


def create_alerts_router(get_db_dependency) -> APIRouter:
    """Create the alerts ingest router with the given DB dependency.

    Args:
        get_db_dependency: FastAPI dependency that yields a DB session
    """
    router = APIRouter(tags=["alerts"])

    @router.post("/alerts/ingest")
    def ingest_alerts(
        payload: AlertManagerPayload,
        request: Request,
        authorization: Optional[str] = Header(None),
        x_alert_source: Optional[str] = Header(None),
        x_alert_priority: Optional[str] = Header(None),
        db=Depends(get_db_dependency),
    ):
        return _ingest_alerts(payload, db, authorization, x_alert_source, x_alert_priority)

    @router.get("/alerts", dependencies=[Depends(require_super_admin)])
    def list_alerts(
        status: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 50,
        db=Depends(get_db_dependency),
    ):
        # PRD-172 F007: the alert read surface is the obs tier (PRD-143) —
        # super-admin only. The ALERT_INGEST_TOKEN bearer check stays on the
        # ingest POST above (AlertManager is machine-to-machine, no user session).
        from sqlalchemy import text
        conditions = []
        params = {"limit": limit}

        if status:
            conditions.append("status = :status")
            params["status"] = status
        if severity:
            conditions.append("severity = :severity")
            params["severity"] = severity

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = db.execute(
            text(f"""
                SELECT id, fingerprint, alertname, severity, status, service,
                       annotations, starts_at, resolved_at, created_at
                FROM infrastructure_alerts
                {where}
                ORDER BY created_at DESC
                LIMIT :limit
            """),
            params,
        ).fetchall()

        return [dict(row._mapping) for row in rows]

    return router
