"""Who sent a webhook: the signature checks every inbound address shares.

Moved out of ``api/webhooks.py`` (PRD-314) so the workspace address and the shared Slack app's address
(``api/slack_events.py``) run the same Slack check. Each check answers nothing or raises a 401.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
from typing import Any, Optional

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from api.widgets.rate_limit import RateLimitStore
from channels.slack_app.tokens import is_shared_app
from config import config
from core import editions
from core.database.database import SessionLocal
from core.llm import key_resolver
from core.models.workspaces import Workspace
from services.budgets.errors import SpendingStop
from services.budgets.gate import before_budgeted_call
from services.credits.gate import before_platform_call
from services.credits.routing import CreditsExhaustedError

logger = logging.getLogger(__name__)

_WEBHOOK_RATE_WINDOW_SECONDS = 60
_WEBHOOK_RATE_LABEL = "workspace webhook rate limiter"
_workspace_webhook_rate_store = RateLimitStore()

_SIGNATURE_HEADERS = (
    "x-automatos-signature-256",
    "x-webhook-signature-256",
    "x-hub-signature-256",
    "x-composio-signature",
    "x-webhook-signature",
)


def _extract_signature_header(request: Request) -> Optional[str]:
    for header in _SIGNATURE_HEADERS:
        val = request.headers.get(header)
        if val:
            return val
    return None


async def _verify_webhook_signature(
    request: Request,
    secret: Any,
    *,
    require_hmac: bool = False,
) -> None:
    """Verify HMAC-SHA256 signature on an incoming workspace webhook request.

    Supports ``X-Automatos-Signature-256``, ``X-Webhook-Signature-256``,
    ``X-Hub-Signature-256``, ``X-Composio-Signature``, and ``X-Webhook-Signature``.

    When ``require_hmac`` is True (``config.WORKSPACE_WEBHOOK_REQUIRE_HMAC``) or a
    signing secret is configured, a valid signature is mandatory: missing secret,
    non-string secret, missing header, or mismatch all fail closed with HTTP 401.
    """
    if secret is None or secret == "":
        if require_hmac:
            logger.warning("[webhook] Rejected: HMAC enforcement enabled but no webhook secret configured")
            raise HTTPException(status_code=401, detail="Webhook HMAC signature required")
        return
    if not isinstance(secret, str):
        logger.warning("[webhook] Rejected: webhook secret configuration is not a string")
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    sig_header = _extract_signature_header(request)
    if not sig_header:
        logger.warning("[webhook] Rejected: HMAC signature required but no signature header present")
        raise HTTPException(status_code=401, detail="Missing webhook signature")

    raw_body = await request.body()
    expected_sig = sig_header.strip().removeprefix("sha256=")
    computed = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()

    if not hmac.compare_digest(computed.encode("utf-8"), expected_sig.encode("utf-8")):
        logger.warning("[webhook] HMAC signature mismatch")
        raise HTTPException(status_code=401, detail="Invalid webhook signature")


async def enforce_workspace_webhook_rate_limit(workspace_id: Any) -> None:
    """Enforce per-workspace rate limiting on workspace webhook ingress (429 on excess)."""
    limit = max(1, int(getattr(config, "WORKSPACE_WEBHOOK_RATE_LIMIT_PER_MINUTE", 60) or 60))
    allowed, _lim, _rem, reset = await asyncio.to_thread(
        _workspace_webhook_rate_store.check,
        f"ws_webhook:{workspace_id}",
        limit,
        _WEBHOOK_RATE_WINDOW_SECONDS,
        label=_WEBHOOK_RATE_LABEL,
    )
    if not allowed:
        logger.warning("[webhook] Workspace %s exceeded webhook rate limit (%d/min)", workspace_id, limit)
        raise HTTPException(
            status_code=429,
            detail="Workspace webhook rate limit exceeded",
            headers={"Retry-After": str(max(1, int(reset)))},
        )


def _workspace_has_active_byok(workspace_id: Any) -> bool:
    if not key_resolver.own_keys_readable():
        return False
    from core.models.core import UserApiKey

    db = SessionLocal()
    try:
        row = (
            db.query(UserApiKey.id)
            .filter(UserApiKey.workspace_id == workspace_id, UserApiKey.is_active.is_(True))
            .first()
        )
        return row is not None and isinstance(getattr(row, "id", row), int)
    finally:
        db.close()


def check_workspace_budget(workspace_id: Any) -> None:
    """Enforce workspace spending-limit and credit-balance gates for webhook ingress (402/503)."""
    try:
        before_budgeted_call(None, workspace_id)
    except SpendingStop as stop:
        status_code = int(getattr(stop, "status_code", 402) or 402)
        detail = (
            "Workspace budget check temporarily unavailable"
            if status_code >= 500
            else "Workspace spending limit reached"
        )
        logger.info("[webhook] Workspace %s blocked by budget gate (%d): %s", workspace_id, status_code, stop)
        raise HTTPException(status_code=status_code, detail=detail) from None
    if not editions.current().billing:
        return
    if _workspace_has_active_byok(workspace_id):
        return
    try:
        before_platform_call(workspace_id=workspace_id, is_byok=False, purpose="workspace_webhook")
    except CreditsExhaustedError as exc:
        logger.info("[webhook] Workspace %s blocked by credit balance: %s", workspace_id, exc)
        raise HTTPException(status_code=402, detail="Workspace credits exhausted") from None


def _resolve_slack_secret_isolated(db: Session, workspace_id: Any) -> Optional[str]:
    if not isinstance(db, Session):
        return _resolve_slack_signing_secret(db, workspace_id)
    fresh_db = SessionLocal()
    try:
        return _resolve_slack_signing_secret(fresh_db, workspace_id)
    finally:
        fresh_db.close()


async def enforce_workspace_webhook_ingress(
    db: Session,
    workspace: Workspace,
    request: Request,
) -> None:
    """Run ingress signature verification (Slack v0 or HMAC-SHA256) and per-workspace rate limiting."""
    ws_id = workspace.id
    ws_settings = dict(workspace.settings or {})
    if isinstance(db, Session):
        db.rollback()
    slack_secret = (
        await run_in_threadpool(_resolve_slack_secret_isolated, db, ws_id)
        if request.headers.get("x-slack-signature")
        else None
    )
    if slack_secret:
        await _verify_slack_signature(request, slack_secret)
    else:
        webhook_secret = ws_settings.get("webhook_secret") or config.WEBHOOK_SECRET
        require_hmac = bool(getattr(config, "WORKSPACE_WEBHOOK_REQUIRE_HMAC", False))
        await _verify_webhook_signature(request, webhook_secret, require_hmac=require_hmac)
    await enforce_workspace_webhook_rate_limit(ws_id)


async def enforce_workspace_webhook_budget(workspace_id: Any, db: Optional[Session] = None) -> None:
    """Run workspace budget/credit gate off the event loop, releasing any active request connection first."""
    if isinstance(db, Session):
        db.rollback()
    await run_in_threadpool(check_workspace_budget, workspace_id)


async def enforce_workspace_webhook_guards(
    db: Session,
    workspace: Workspace,
    request: Request,
) -> None:
    """Run signature verification, per-workspace rate limiting, and budget/credit parity checks."""
    ws_id = workspace.id
    await enforce_workspace_webhook_ingress(db, workspace, request)
    await enforce_workspace_webhook_budget(ws_id, db=db)


# Slack's documented v0 replay window: reject requests whose signing
# timestamp is further than 5 minutes from now.
_SLACK_TS_SKEW_SECONDS = 60 * 5


def _resolve_slack_signing_secret(db: Session, workspace: Any) -> Optional[str]:
    """The signing secret collected for this workspace's Slack channel, if any.

    Prefers an active ``channel_connections`` row; falls back to any Slack row
    that carries a secret. Returns ``None`` when Slack was never configured
    with a signing secret (verification is then skipped — URL-as-secret floor).
    A channel of the shared Slack app is never read here (PRD-314).
    """
    from core.models.channels import ChannelConnection

    workspace_id = getattr(workspace, "id", workspace)
    rows = (
        db.query(ChannelConnection)
        .filter(
            ChannelConnection.workspace_id == workspace_id,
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
