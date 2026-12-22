"""GitHub Webhook Signature Helpers & Retired Legacy Stub (PRD-295 S2.4).

``verify_github_signature`` and ``require_github_signature`` remain available for
``api/codegraph.py`` (code-graph push webhook). The legacy global-secret ``POST /api/github/webhook``
stub has been retired in favor of the durable per-connection ``POST /api/connectors/webhook``
receiver (``api/connector_webhooks.py``).
"""

import hashlib
import hmac
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException

from config import config

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/github", tags=["github"])

RETIRED_MESSAGE = (
    "POST /api/github/webhook has been retired. Configure your GitHub App or repository webhook "
    "to deliver to POST /api/connectors/webhook with X-Automatos-Connection."
)


def verify_github_signature(payload: bytes, signature: str, secret: str) -> bool:
    """Verify GitHub ``X-Hub-Signature-256`` HMAC-SHA256 webhook signature."""
    if not signature or not signature.startswith("sha256="):
        return False
    expected_signature = "sha256=" + hmac.new(
        secret.encode("utf-8"),
        payload,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(signature.encode("utf-8"), expected_signature.encode("utf-8"))


def require_github_signature(body: bytes, signature: Optional[str]) -> None:
    """Accept a GitHub delivery only when ``GITHUB_WEBHOOK_SECRET`` is configured and valid."""
    webhook_secret = config.GITHUB_WEBHOOK_SECRET or ""
    if not webhook_secret:
        logger.error("GITHUB_WEBHOOK_SECRET not configured — rejecting webhook")
        raise HTTPException(status_code=500, detail="Webhook secret not configured")
    if not signature:
        logger.warning("Missing GitHub webhook signature header")
        raise HTTPException(status_code=401, detail="Missing signature")
    if not verify_github_signature(body, signature, webhook_secret):
        logger.warning("Invalid GitHub webhook signature")
        raise HTTPException(status_code=401, detail="Invalid signature")


@router.post("/webhook")
async def github_webhook():
    """Retired legacy stub — replaced by durable ``POST /api/connectors/webhook`` (PRD-295 S2.4)."""
    raise HTTPException(status_code=410, detail=RETIRED_MESSAGE)


@router.get("/health")
async def github_integration_health():
    """Liveness of the GitHub integration's routes."""
    return {"status": "healthy"}
