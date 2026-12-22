"""Slack channel driver.

Webhook-only: Slack apps run in Events API mode (Slack POSTs to us when
a message is sent in a channel the bot is in). Outbound replies use the
``chat.postMessage`` Web API with the bot's OAuth token.

Slack doesn't have a setWebhook equivalent — the events URL is
configured app-side in the Slack admin. ``install_webhook`` therefore
just returns the URL the merchant must paste; the driver doesn't push
it to Slack.

A channel connected with "Add to Slack" (PRD-314) uses the shared app:
its token is stored encrypted and read through
``channels.slack_app.tokens``, its events arrive at the shared app's one
address, and disconnecting it revokes the token at Slack.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Mapping, Optional

import httpx

from channels.slack_app.oauth import revoke
from channels.slack_app.tokens import is_shared_app, missing_token_error, slack_bot_token

from . import register_driver
from .base import (
    ChannelDriver,
    ConnectivityMode,
    DriverNotConfigured,
    SendResult,
    VerifyResult,
)

logger = logging.getLogger(__name__)

_API_BASE = "https://slack.com/api"
_HTTP_TIMEOUT = 15.0
# Slack's error codes for "not just now"; every other code means the same message would be refused again.
_TRANSIENT_ERRORS = frozenset({
    "ratelimited", "rate_limited", "internal_error", "fatal_error", "service_unavailable", "request_timeout",
})


class SlackDriver(ChannelDriver):
    display_name = "Slack"
    supported_modes = (ConnectivityMode.WEBHOOK,)
    required_config = (
        ("bot_token", "Bot Token", "xoxb-..."),
        ("signing_secret", "Signing Secret", "From OAuth & Permissions"),
    )
    optional_config = (
        ("default_channel", "Default Channel", "#sales-leads or C0123ABCDEF"),
    )
    ACCEPTS_THREAD = True
    account_keys = ("team", "user")  # auth.test's workspace name, else the bot user
    # Slack posts events to the address pasted in the Slack app's settings; no API changes it.
    receives_at_workspace_address = True
    address_change_step = "Copy its new address from Channels into your Slack app's Event Subscriptions."

    async def verify(self, *, workspace_id: str, config: Mapping[str, Any]) -> VerifyResult:
        token = slack_bot_token(config)
        if not token:
            return VerifyResult(ok=False, error=missing_token_error(config))

        try:
            async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
                resp = await client.post(
                    f"{_API_BASE}/auth.test",
                    headers={"Authorization": f"Bearer {token}"},
                )
        except Exception as exc:  # noqa: BLE001
            return VerifyResult(ok=False, error=f"network error: {exc}")

        if resp.status_code != 200:
            return VerifyResult(ok=False, error=f"HTTP {resp.status_code}")
        data = resp.json() or {}
        if not data.get("ok"):
            return VerifyResult(ok=False, error=data.get("error", "unknown slack error"))

        return VerifyResult(
            ok=True,
            identity=data.get("team") or data.get("user"),
            metadata={
                "team_id": data.get("team_id"),
                "team": data.get("team"),
                "user": data.get("user"),
                "user_id": data.get("user_id"),
                "bot_id": data.get("bot_id"),
            },
        )

    async def send(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
        target: Optional[str],
        text: str,
        thread_ts: Optional[str] = None,
    ) -> SendResult:
        """Post ``text`` to ``target``, in the thread ``thread_ts`` names when the sender gives one."""
        token = slack_bot_token(config)
        if not token and is_shared_app(config):
            return SendResult(ok=False, latency_ms=0, error=missing_token_error(config), retryable=False)
        if not token:
            raise DriverNotConfigured("Slack driver requires bot_token in config")

        channel = (target or "").strip() or str(config.get("default_channel") or "").strip()
        if not channel:
            return SendResult(
                ok=False, latency_ms=0,
                error="slack send requires a channel id or name (no default configured)",
                retryable=False,
            )

        message = {"channel": channel, "text": text, **({"thread_ts": thread_ts} if thread_ts else {})}
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
                resp = await client.post(
                    f"{_API_BASE}/chat.postMessage",
                    headers={"Authorization": f"Bearer {token}"},
                    json=message,
                )
        except Exception as exc:  # noqa: BLE001
            return SendResult(
                ok=False, latency_ms=int((time.monotonic() - started) * 1000),
                error=f"network error: {exc}", retryable=True,
            )

        latency_ms = int((time.monotonic() - started) * 1000)
        data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        if resp.status_code == 200 and data.get("ok"):
            return SendResult(ok=True, latency_ms=latency_ms)

        err = data.get("error") or f"HTTP {resp.status_code}"
        # ``channel_not_found``, ``not_in_channel``, ``invalid_auth`` are permanent.
        retryable = resp.status_code == 429 or resp.status_code >= 500 or err in _TRANSIENT_ERRORS
        return SendResult(ok=False, latency_ms=latency_ms, error=f"slack: {err}", retryable=retryable)

    async def install_webhook(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
        webhook_url: str,
    ) -> VerifyResult:
        # Slack apps configure the events URL in their app manifest /
        # admin UI; there's no API to push it from here. The dashboard
        # surfaces the URL we want them to paste, and we re-verify on
        # Test by checking events come in.
        return VerifyResult(ok=True, identity=webhook_url)

    async def uninstall_webhook(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
    ) -> bool:
        """A pasted channel: nothing to undo, its events URL is set in its own Slack app. A shared-app
        channel (PRD-314 §4.5): revoke its token; False when Slack did not confirm it."""
        if not is_shared_app(config):
            return True
        return await revoke(slack_bot_token(config))


register_driver("slack", SlackDriver)
