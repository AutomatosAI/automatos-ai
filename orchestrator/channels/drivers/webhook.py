"""Generic outbound webhook driver.

For when a merchant wants callbacks delivered to a Zapier / n8n / their
own HTTPS endpoint instead of a chat platform. There's nothing to
verify (no platform API), so ``verify`` just checks the URL looks like
a URL. ``send`` POSTs JSON.

Inbound webhooks are NOT this driver's responsibility — incoming chat
traffic goes through ``/api/webhooks/ws/{workspace_id}`` which is
platform-aware.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Mapping, Optional

import httpx

from core.security.web_access import operator_destination_async, pinned_request_parts
from modules.policy import ai_disclosure as disclosure

from . import register_driver
from .base import (
    ChannelDriver,
    ConnectivityMode,
    DriverNotConfigured,
    SendResult,
    VerifyResult,
)

logger = logging.getLogger(__name__)

_HTTP_TIMEOUT = 15.0
DELIVERY_HEADER = "X-Automatos-Delivery"  # the same on every retry of one delivery


def _payload(text: str, ai_disclosure: Optional[str]) -> dict[str, Any]:
    """The JSON body: the text, the Art. 50(2) mark, and the notice when due."""
    body: dict[str, Any] = {"text": text, "message": text, disclosure.AI_GENERATED_FIELD: True}
    if ai_disclosure:
        return {**body, disclosure.AI_DISCLOSURE_FIELD: ai_disclosure}
    return body


async def post_webhook(url: str, payload: dict[str, Any], *, delivery_id: Optional[str] = None) -> SendResult:
    """POST ``payload`` as JSON to ``url``: the driver's HTTP call, timeout and failure mapping.

    A network failure answers ``ok=False``, retryable, with an ``error`` that quotes
    the exception (whose text can quote the URL); HTTP 400 and above answers
    ``ok=False`` with ``webhook returned HTTP <status>``, retryable from 500.
    ``WebhookDriver.send`` posts through it; so does the moderation post
    (``services/content_reports/moderation.py``), which is not a channel message
    and so never goes through ``channels.sender.send_to_channel`` (PRD-264 EUAI-03).
    A ``delivery_id`` goes out as ``X-Automatos-Delivery``, so the receiver can drop a retry it has seen.

    The URL is whatever a workspace admin saved, and this runs from the server's own
    network position, so it goes through the outbound guard
    (``web_access.operator_destination_async``): where several people share the
    server, an address in a private, loopback, link-local or metadata range, or on
    ``WEB_ACCESS_DENY``, is refused before any request (``ok=False``, never retried,
    ``error`` = the guard's reason), and the POST goes to the address that was
    checked. A redirect is never followed: a hop could land in a blocked range.
    """
    started = time.monotonic()
    target = await operator_destination_async(url, purpose="callback")
    if not target.ok:
        logger.warning("[webhook] destination refused by the outbound guard (reason in the result)")
        return SendResult(ok=False, latency_ms=int((time.monotonic() - started) * 1000),
                          error=target.reason, retryable=False)
    headers = {"Content-Type": "application/json", **({DELIVERY_HEADER: delivery_id} if delivery_id else {})}
    request = pinned_request_parts(url, target, headers)
    try:
        # httpx follows no redirect by default: never turn it on here.
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            resp = await client.post(
                request["url"],
                json=payload,
                headers=request["headers"],
                extensions=request["extensions"],
            )
    except Exception as exc:  # noqa: BLE001
        return SendResult(
            ok=False, latency_ms=int((time.monotonic() - started) * 1000),
            error=f"network error: {exc}", retryable=True,
        )

    latency_ms = int((time.monotonic() - started) * 1000)
    if resp.status_code < 400:
        return SendResult(ok=True, latency_ms=latency_ms)
    return SendResult(
        ok=False, latency_ms=latency_ms,
        error=f"webhook returned HTTP {resp.status_code}",
        retryable=resp.status_code >= 500,
    )


class WebhookDriver(ChannelDriver):
    display_name = "Webhook URL"
    # PRD-264 EUAI-03: the receiver is a system, so the AI notice travels as
    # payload fields (ai_generated, ai_disclosure), not as a text prefix.
    AI_NOTICE_IN_PAYLOAD = True
    ACCEPTS_DELIVERY_ID = True  # PRD-276 W1b: the receiver can drop a retry it has seen
    # Webhook here is a misnomer for "outbound HTTP POST" — we keep the
    # mode label so the UI treats it like the other webhook channels
    # (no polling to start).
    supported_modes = (ConnectivityMode.WEBHOOK,)
    required_config = (
        ("webhook_url", "Webhook URL", "https://hooks.example.com/your-endpoint"),
    )

    async def verify(self, *, workspace_id: str, config: Mapping[str, Any]) -> VerifyResult:
        url = str(config.get("webhook_url") or "").strip()
        if not url:
            return VerifyResult(ok=False, error="webhook_url is required")
        if not (url.startswith("https://") or url.startswith("http://")):
            return VerifyResult(ok=False, error="webhook_url must start with http(s)://")
        return VerifyResult(ok=True, identity=url)

    async def send(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
        target: Optional[str],
        text: str,
        ai_disclosure: Optional[str] = None,
        delivery_id: Optional[str] = None,
    ) -> SendResult:
        """POST ``text`` as JSON, marked ``ai_generated: true``; the AI notice,
        when the channel sender says one is due, rides as ``ai_disclosure``, and
        the delivery's id, when there is one, as ``X-Automatos-Delivery``."""
        url = str(target or config.get("webhook_url") or "").strip()
        if not url:
            raise DriverNotConfigured("Webhook driver requires webhook_url in config or target")
        return await post_webhook(url, _payload(text, ai_disclosure), delivery_id=delivery_id)

    async def install_webhook(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
        webhook_url: str,
    ) -> VerifyResult:
        # Inbound from a generic webhook isn't part of this driver.
        return VerifyResult(ok=True, identity=webhook_url)

    async def uninstall_webhook(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
    ) -> bool:
        return True


register_driver("webhook", WebhookDriver)
