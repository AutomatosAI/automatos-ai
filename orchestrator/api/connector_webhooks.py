"""Durable exact-path inbound connector webhook receiver (PRD-295 Wave 2 · S2.4).

- Exact static path ``POST /api/connectors/webhook`` (WAF-compatible for >8 KB GitHub payloads;
  avoids per-UUID dynamic paths that strict Enterprise WAF rules reject)
- Connection identified via ``X-Automatos-Connection`` header or ``connection_id`` query param
- Per-connection HMAC-SHA256 (``X-Hub-Signature-256``) or Slack v0 (``X-Slack-Signature`` +
  ``X-Slack-Request-Timestamp``) verification using constant-time ``hmac.compare_digest``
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
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from sqlalchemy.orm import Session

from core.credentials.encryption import get_encryption_service
from core.database.database import get_db
from core.models.credentials import Credential
from services.connector_poller import persist_and_enqueue_event

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/connectors", tags=["Connector Webhooks"])

MAX_WEBHOOK_BYTES = 1_000_000  # 1 MB hard cap
SLACK_MAX_DRIFT_SECONDS = 300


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


def _verify_signature(
    body: bytes,
    secret: str,
    *,
    hub_sig: Optional[str],
    slack_sig: Optional[str],
    slack_ts: Optional[str],
) -> str:
    if hub_sig:
        if not verify_github_hmac(body, hub_sig, secret):
            raise HTTPException(status_code=401, detail="Invalid webhook HMAC signature.")
        return "github"
    if slack_sig:
        if not verify_slack_v0_hmac(body, slack_ts, slack_sig, secret):
            raise HTTPException(status_code=401, detail="Invalid Slack v0 webhook signature.")
        return "slack"
    raise HTTPException(status_code=401, detail="Missing webhook signature header.")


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
) -> Dict[str, Any]:
    """Verify per-connection HMAC, persist event + enqueue PRD-276 job atomically, return 202."""
    conn_id = _resolve_connection_id(x_automatos_connection, connection_id)
    body = await request.body()
    if len(body) > MAX_WEBHOOK_BYTES:
        raise HTTPException(status_code=413, detail="Webhook payload exceeds 1 MB cap.")

    cred = db.query(Credential).filter(Credential.id == conn_id, Credential.is_active.is_(True)).first()
    if cred is None:
        raise HTTPException(status_code=404, detail="Webhook connection not found.")

    fields = get_encryption_service().decrypt_dict(cred.encrypted_data)
    secret = str(fields.get("webhook_secret") or "").strip()
    if not secret:
        raise HTTPException(status_code=401, detail="Webhook secret is not configured on this connection.")

    provider = _verify_signature(
        body,
        secret,
        hub_sig=x_hub_signature_256,
        slack_sig=x_slack_signature,
        slack_ts=x_slack_request_timestamp,
    )
    try:
        payload = json.loads(body.decode("utf-8")) if body else {}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Webhook body must be valid JSON.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Webhook JSON body must be an object.")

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

    inserted, event_id = persist_and_enqueue_event(
        db,
        workspace_id=cred.workspace_id,
        connection_id=cred.id,
        delivery_id=delivery_id,
        provider=provider,
        event_type=event_type,
        payload=payload,
    )
    return {
        "accepted": True,
        "duplicate": not inserted,
        "event_id": event_id,
        "delivery_id": delivery_id,
    }


__all__ = ["router", "verify_github_hmac", "verify_slack_v0_hmac"]
