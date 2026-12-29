"""The signature check on ``POST /api/composio/webhook``.

A delivery is accepted only when ``COMPOSIO_WEBHOOK_SECRET`` is configured and the delivery is
signed with it, in either of Composio's two forms:

* V3: ``webhook-signature: v1,<base64>``, the HMAC-SHA256 of ``"{webhook-id}.{webhook-timestamp}."``
  and the body, under the base64-decoded secret;
* the earlier form: ``x-composio-signature``, the HMAC-SHA256 hex digest of the body under the secret.

The answers follow ``POST /api/github/webhook`` (``api.github_webhooks.require_github_signature``):
no secret configured is 500 "Webhook secret not configured"; no signature, a signature that does not
match, or one that cannot be checked is 401.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import logging
import re
import time
from typing import Optional

from fastapi import HTTPException, Request

from config import config

logger = logging.getLogger(__name__)

V3_SIGNATURE_HEADER = "webhook-signature"
V3_ID_HEADER = "webhook-id"
V3_TIMESTAMP_HEADER = "webhook-timestamp"
V3_VERSION_SEPARATOR = ","
V3_MAX_TIMESTAMP_SKEW_SECONDS = 300
_V3_TIMESTAMP_RE = re.compile(r"[0-9]{1,12}")
SECRET_NOT_CONFIGURED = "Webhook secret not configured"
INVALID_SIGNATURE = "Invalid webhook signature"
MISSING_SIGNATURE = "Missing webhook signature"


def _v3_timestamp_is_fresh(timestamp: str) -> bool:
    """True when ``timestamp`` is ASCII unix seconds within ``±300 s`` of now."""
    if not _V3_TIMESTAMP_RE.fullmatch(timestamp):
        return False
    return abs(time.time() - int(timestamp)) <= V3_MAX_TIMESTAMP_SKEW_SECONDS


def _v3_signature_matches(request: Request, body: bytes, secret: str, sent: str) -> bool:
    """True when ``sent`` (``v1,<base64>``) is the V3 signature of this delivery under ``secret``.
    Stale/malformed timestamps and non-base64 secrets fail closed with 401."""
    timestamp = request.headers.get(V3_TIMESTAMP_HEADER, "")
    if not _v3_timestamp_is_fresh(timestamp):
        logger.warning("Composio V3 webhook rejected: missing, malformed, or stale timestamp")
        raise HTTPException(status_code=401, detail="Stale webhook timestamp")
    signed_content = (
        f"{request.headers.get(V3_ID_HEADER, '')}.{timestamp}.".encode()
        + body
    )
    try:
        key = base64.b64decode(secret)
    except (binascii.Error, ValueError) as exc:
        logger.exception("V3 signature verification error — rejecting")
        raise HTTPException(status_code=401, detail=INVALID_SIGNATURE) from exc
    expected = base64.b64encode(hmac.new(key, signed_content, hashlib.sha256).digest())
    value = sent.split(V3_VERSION_SEPARATOR, 1)[-1]
    return hmac.compare_digest(value.encode("utf-8"), expected)


def _plain_signature_matches(body: bytes, secret: str, sent: str) -> bool:
    """True when ``sent`` is the body's HMAC-SHA256 hex digest under ``secret``."""
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(sent.encode(), expected.encode())


def require_composio_signature(request: Request, body: bytes, plain_signature: Optional[str]) -> None:
    """Return when the delivery is signed with the configured secret; raise ``HTTPException`` when not."""
    secret = config.COMPOSIO_WEBHOOK_SECRET or ""
    if not secret:
        logger.error("COMPOSIO_WEBHOOK_SECRET not configured — rejecting webhook")
        raise HTTPException(status_code=500, detail=SECRET_NOT_CONFIGURED)
    v3_signature = request.headers.get(V3_SIGNATURE_HEADER)
    if v3_signature:
        matches = _v3_signature_matches(request, body, secret, v3_signature)
    elif plain_signature:
        matches = _plain_signature_matches(body, secret, plain_signature)
    else:
        logger.warning("Webhook rejected: no signature header present")
        raise HTTPException(status_code=401, detail=MISSING_SIGNATURE)
    if not matches:
        logger.warning("Composio webhook signature mismatch — rejecting")
        raise HTTPException(status_code=401, detail=INVALID_SIGNATURE)
