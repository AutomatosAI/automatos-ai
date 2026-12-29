"""Who sent a webhook: the signature checks every inbound address shares.

Moved out of ``api/webhooks.py`` (PRD-314) so the workspace address and the shared Slack app's address
(``api/slack_events.py``) run the same Slack check. Each check answers nothing or raises a 401.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import time
from typing import Optional

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from channels.slack_app.tokens import is_shared_app
from core.models.workspaces import Workspace

logger = logging.getLogger(__name__)


async def _verify_webhook_signature(
    request: Request,
    secret: Optional[str],
) -> None:
    """
    Verify HMAC-SHA256 signature on an incoming webhook request.

    Checks headers: X-Hub-Signature-256 (GitHub), X-Composio-Signature,
    X-Webhook-Signature.

    When a secret is configured, a valid signature is mandatory: a missing
    header, a mismatch, or a verification error all reject with 401 (P2-13).
    If no secret is configured, verification is skipped (URL-as-secret
    pattern still applies).
    """
    if not secret:
        return

    # Look for signature in common headers
    sig_header = (
        request.headers.get("x-hub-signature-256")
        or request.headers.get("x-composio-signature")
        or request.headers.get("x-webhook-signature")
    )
    if not sig_header:
        logger.warning("[webhook] Rejected: secret configured but no signature header present")
        raise HTTPException(status_code=401, detail="Missing webhook signature")

    raw_body = await request.body()

    # Strip optional "sha256=" prefix (GitHub format)
    expected_sig = sig_header.removeprefix("sha256=")

    computed = hmac.new(
        secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(computed.encode("utf-8"), expected_sig.encode("utf-8")):
        logger.warning("[webhook] HMAC signature mismatch")
        raise HTTPException(status_code=401, detail="Invalid webhook signature")


# Slack's documented v0 replay window: reject requests whose signing
# timestamp is further than 5 minutes from now.
_SLACK_TS_SKEW_SECONDS = 60 * 5


def _resolve_slack_signing_secret(db: Session, workspace: Workspace) -> Optional[str]:
    """The signing secret collected for this workspace's Slack channel, if any.

    Prefers an active ``channel_connections`` row; falls back to any Slack row
    that carries a secret. Returns ``None`` when Slack was never configured
    with a signing secret (verification is then skipped — URL-as-secret floor).
    A channel of the shared Slack app is never read here (PRD-314).
    """
    from core.models.channels import ChannelConnection

    rows = (
        db.query(ChannelConnection)
        .filter(
            ChannelConnection.workspace_id == workspace.id,
            ChannelConnection.platform == "slack",
        )
        .all()
    )
    fallback: Optional[str] = None
    for row in rows:
        if is_shared_app(row.config):
            continue  # its events are signed with the shared app's secret, at the shared app's address
        secret = (row.config or {}).get("signing_secret")
        if not secret:
            continue
        if row.status == "active":
            return str(secret)
        fallback = fallback or str(secret)
    return fallback


async def _verify_slack_signature(request: Request, signing_secret: str) -> None:
    """Verify Slack's v0 signing scheme.

    Slack signs ``v0:{timestamp}:{raw_body}`` with the app's signing secret and
    sends ``X-Slack-Signature: v0=<hex>`` + ``X-Slack-Request-Timestamp``.
    Mandatory once a signing secret is collected: bad timestamp, stale
    timestamp, or mismatch ⇒ 401 (P2-13).
    """
    sig_header = request.headers.get("x-slack-signature", "")
    ts = request.headers.get("x-slack-request-timestamp", "")
    raw_body = await request.body()

    try:
        ts_int = int(ts)
    except (TypeError, ValueError):
        logger.warning("[webhook] Slack signature rejected: bad timestamp header")
        raise HTTPException(status_code=401, detail="Invalid webhook signature") from None
    if abs(time.time() - ts_int) > _SLACK_TS_SKEW_SECONDS:
        logger.warning("[webhook] Slack signature rejected: stale timestamp")
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    base = f"v0:{ts}:".encode("utf-8") + raw_body
    computed = "v0=" + hmac.new(signing_secret.encode("utf-8"), base, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(computed.encode("utf-8"), sig_header.encode("utf-8")):
        logger.warning("[webhook] Slack signature mismatch")
        raise HTTPException(status_code=401, detail="Invalid webhook signature")
