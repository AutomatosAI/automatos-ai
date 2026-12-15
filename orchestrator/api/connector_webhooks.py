"""Durable exact-path inbound connector webhook receiver (PRD-295 Wave 2 · S2.4).

- Exact static path ``POST /api/connectors/webhook`` (WAF-compatible for >8 KB GitHub payloads;
  stream-capped to 1 MB via ``main.PATH_BODY_LIMITS``)
- Connection identified via ``X-Automatos-Connection`` header or ``connection_id`` query param
- Uniform 401 on unknown connection, missing secret, missing signature, or bad signature (no
  connection-ID enumeration)
- Supports Slack ``url_verification`` challenge after HMAC verification
- Zero Redis dependency: inserts ``connector_webhook_events`` (``UNIQUE(connection_id, delivery_id)``)
  and enqueues a durable PRD-276 ``connectors.process_webhook`` job in ONE Postgres transaction
  before returning ``202 Accepted``
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from core.credentials.encryption import get_encryption_service
from core.database.database import get_db
from core.models.credentials import Credential
from services.connector_poller import persist_and_enqueue_event

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/connectors", tags=["Connector Webhooks"])

CONNECTOR_WEBHOOK_ROUTE = "/api/connectors/webhook"
MAX_WEBHOOK_BYTES = 1_000_000  # 1 MB hard cap
SLACK_MAX_DRIFT_SECONDS = 300
INVALID_SIG_DETAIL = "Invalid webhook signature."


def verify_github_hmac(body: bytes, signature: Optional[str], secret: str) -> bool:
    if not signature or not signature.startswith("sha256=") or not secret:
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature.encode("utf-8"), expected.encode("utf-8"))


def verify_slack_v0_hmac(body: bytes, timestamp: Optional[str], signature: Optional[str], secret: str) -> bool:
    if not timestamp or not signature or not signature.startswith("v0=") or not secret:
        return False
    try:
        ts = int(timestamp)
    except ValueError:
        return False
    if abs(int(time.time()) - ts) > SLACK_MAX_DRIFT_SECONDS:
        return False
    basestring = f"v0:{ts}:".encode("utf-8") + body
    expected = "v0=" + hmac.new(secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature.encode("utf-8"), expected.encode("utf-8"))


def _resolve_connection_id(header_id: Optional[str], query_id: Optional[int]) -> int:
    if query_id is not None and query_id > 0:
        return int(query_id)
    if header_id and header_id.strip().isdigit():
        return int(header_id.strip())
    raise HTTPException(
        status_code=400,
        detail="Missing connection identifier: pass X-Automatos-Connection header or connection_id query param.",
    )


def _verify_connection_and_signature(
    db: Session,
    conn_id: int,
    body: bytes,
    *,
    hub_sig: Optional[str],
    slack_sig: Optional[str],
    slack_ts: Optional[str],
) -> Tuple[Credential, str]:
    cred = db.query(Credential).filter(Credential.id == conn_id, Credential.is_active.is_(True)).first()
    if cred is None:
        logger.warning("[connector-webhook] rejected unknown/inactive connection_id=%s", conn_id)
        raise HTTPException(status_code=401, detail=INVALID_SIG_DETAIL)
    from core.credentials.resolver import resolve_credential_row_sync
    fields = resolve_credential_row_sync(db, cred, service_name="connector_webhook")
    secret = str(fields.get("webhook_secret") or "").strip()
    if not secret:
        logger.warning("[connector-webhook] rejected connection_id=%s without webhook_secret", conn_id)
        raise HTTPException(status_code=401, detail=INVALID_SIG_DETAIL)
    if hub_sig and verify_github_hmac(body, hub_sig, secret):
        return cred, "github"
    if slack_sig and verify_slack_v0_hmac(body, slack_ts, slack_sig, secret):
        return cred, "slack"
    logger.warning("[connector-webhook] invalid or missing HMAC for connection_id=%s", conn_id)
    raise HTTPException(status_code=401, detail=INVALID_SIG_DETAIL)


def _parse_json_payload(body: bytes) -> Dict[str, Any]:
    try:
        payload = json.loads(body.decode("utf-8")) if body else {}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Webhook body must be valid JSON.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Webhook JSON body must be an object.")
    return payload


def _event_identity(
    body: bytes,
    payload: Dict[str, Any],
    *,
    x_github_event: Optional[str],
    x_github_delivery: Optional[str],
    x_automatos_delivery_id: Optional[str],
) -> Tuple[str, str]:
    delivery_id = (
        x_github_delivery
        or x_automatos_delivery_id
        or str(payload.get("event_id") or "")
        or hashlib.sha256(body).hexdigest()
    ).strip()
    event_type = (
        x_github_event
        or str((payload.get("event") or {}).get("type") if isinstance(payload.get("event"), dict) else "")
        or str(payload.get("type") or "unknown")
    ).strip()
    return delivery_id, event_type


@router.post("/webhook", status_code=202)
async def receive_connector_webhook(
    request: Request,
    connection_id: Optional[int] = Query(default=None, ge=1),
    x_automatos_connection: Optional[str] = Header(default=None),
    x_hub_signature_256: Optional[str] = Header(default=None),
    x_github_event: Optional[str] = Header(default=None),
    x_github_delivery: Optional[str] = Header(default=None),
    x_slack_signature: Optional[str] = Header(default=None),
    x_slack_request_timestamp: Optional[str] = Header(default=None),
    x_automatos_delivery_id: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> Any:
    """Verify per-connection HMAC, persist event + enqueue PRD-276 job atomically, return 202."""
    conn_id = _resolve_connection_id(x_automatos_connection, connection_id)
    body = await request.body()
    if len(body) > MAX_WEBHOOK_BYTES:
        raise HTTPException(status_code=413, detail="Webhook payload exceeds 1 MB cap.")
    cred, provider = _verify_connection_and_signature(
        db, conn_id, body,
        hub_sig=x_hub_signature_256, slack_sig=x_slack_signature, slack_ts=x_slack_request_timestamp,
    )
    payload = _parse_json_payload(body)
    if provider == "slack" and payload.get("type") == "url_verification" and payload.get("challenge"):
        return JSONResponse({"challenge": str(payload["challenge"])}, status_code=200)
    delivery_id, event_type = _event_identity(
        body, payload,
        x_github_event=x_github_event, x_github_delivery=x_github_delivery,
        x_automatos_delivery_id=x_automatos_delivery_id,
    )
    inserted, event_id = persist_and_enqueue_event(
        db,
        workspace_id=cred.workspace_id,
        connection_id=cred.id,
        delivery_id=delivery_id,
        provider=provider,
        event_type=event_type,
        payload=payload,
    )
    return {"accepted": True, "duplicate": not inserted, "event_id": event_id, "delivery_id": delivery_id}


__all__ = ["CONNECTOR_WEBHOOK_ROUTE", "MAX_WEBHOOK_BYTES", "router", "verify_github_hmac", "verify_slack_v0_hmac"]
