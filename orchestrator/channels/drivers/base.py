"""Channel driver interface.

A ``ChannelDriver`` encapsulates everything needed to talk to a single
messaging platform: credential verification, message send, and (for
platforms that support it) webhook install / polling start. Higher-up
layers (``api.channels``, ``api.webhooks``, ``channels.sender``,
``services.destinations.dispatcher``) call methods on the driver and
never touch a platform's HTTP API directly.

Modes
-----
A driver declares the connectivity modes it supports:

- ``ConnectivityMode.WEBHOOK`` — platform POSTs inbound to our
  ``/api/webhooks/ws/{workspace_id}``; outbound replies go via HTTP.
  We register the webhook via ``install_webhook`` at Connect time.
- ``ConnectivityMode.POLLING`` — we run a long-poll loop against the
  platform (currently Telegram's ``getUpdates``, optionally Discord's
  gateway). Requires the platform SDK as an optional runtime dep.

Most platforms are webhook-only. Telegram supports both. Discord is
gateway-only. The driver tells the dashboard what's available so the
UI can render the right form.
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Optional


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class UnknownPlatform(LookupError):
    """Raised when no driver is registered for a requested platform."""


class DriverNotConfigured(RuntimeError):
    """Raised when a driver method is called on a row that's missing
    credentials the driver needs (e.g. Telegram driver with no
    ``bot_token``). Surfaces as a 400-ish error to API callers."""


# ---------------------------------------------------------------------------
# Mode + result types
# ---------------------------------------------------------------------------

class ConnectivityMode(str, enum.Enum):
    WEBHOOK = "webhook"
    POLLING = "polling"


@dataclass(frozen=True)
class VerifyResult:
    """Returned by ``ChannelDriver.verify``.

    Mirrors the JSON the dashboard's Test button consumes. ``identity``
    is a free-form display string (bot username, Slack team name, etc.)
    surfaced to the user on success.
    """
    ok: bool
    identity: Optional[str] = None
    error: Optional[str] = None
    # Free-form metadata stashed onto the row's ``metadata`` JSONB —
    # e.g. {"bot_id": 123, "team_id": "T0…"} captured during verify so
    # subsequent operations don't re-hit the platform API.
    metadata: Optional[Mapping[str, Any]] = None


@dataclass(frozen=True)
class SendResult:
    """Returned by ``ChannelDriver.send``."""
    ok: bool
    latency_ms: int
    error: Optional[str] = None
    # True if the failure mode is worth retrying (transient network /
    # 5xx) — False for permanent failures (invalid token, missing
    # chat_id, etc.). Mirrors ``DispatchResult.retryable``.
    retryable: bool = True
    # PRD-225: the platform's id for the sent message and the target it went to.
    # Drivers that can report them (Telegram) populate these so a reply can be
    # correlated back to a pending question. Optional — other drivers leave None.
    message_id: Optional[str] = None
    target: Optional[str] = None


# ---------------------------------------------------------------------------
# Abstract driver
# ---------------------------------------------------------------------------

class ChannelDriver(ABC):
    """Per-platform abstraction. Stateless — every method takes the
    workspace + config it needs. The driver never touches the DB."""

    #: Display name the dashboard shows (e.g. "Telegram", "Slack").
    display_name: str = ""

    #: Connectivity modes this driver supports, in preferred order.
    supported_modes: tuple[ConnectivityMode, ...] = ()

    #: Required config keys the connect form must collect, in order.
    #: Each entry is ``(key, label, placeholder)``. The dashboard
    #: renders them as inputs; backend validates presence at Connect.
    required_config: tuple[tuple[str, str, str], ...] = ()

    #: Optional config keys (no validation, shown after the required
    #: block). Same tuple shape.
    optional_config: tuple[tuple[str, str, str], ...] = ()

    #: PRD-264 EUAI-03: where the channel sender puts the AI notice. False (a
    #: person reads the message): the notice is the text's first paragraph.
    #: True (the receiver is a system): ``send`` takes an ``ai_disclosure``
    #: keyword and puts it in the payload, with ``ai_generated: true``.
    AI_NOTICE_IN_PAYLOAD: bool = False
    # PRD-276 W1b: a driver whose receiver can dedupe takes a ``delivery_id`` in ``send``, the same
    # on every retry of one delivery (the generic webhook sends it as ``X-Automatos-Delivery``).
    ACCEPTS_DELIVERY_ID: bool = False

    #: PRD-314: ``send`` takes a ``thread_ts``, the message to answer under.
    ACCEPTS_THREAD: bool = False

    #: PRD-293 US-209: the keys of the verify metadata stored on the row that name the account the
    #: channel is connected as, in order of preference. Empty: the platform names no account.
    account_keys: tuple[str, ...] = ()

    #: PRD-293 US-409: in webhook mode the platform delivers inbound messages to the workspace's webhook
    #: address, so replacing that address concerns the channel. False: nothing arrives there.
    receives_at_workspace_address: bool = False

    #: PRD-293 US-409: what a person does when the workspace's address is replaced and the driver cannot
    #: give the platform the new one itself. One sentence.
    address_change_step: str = "Reconnect it in Channels."

    @classmethod
    def account_of(cls, metadata: Mapping[str, Any]) -> Optional[str]:
        """The account the channel is connected as ("Connected as ..."), from the metadata its last
        passing verify stored on the row; None when that metadata names none. Reads no platform."""
        for key in cls.account_keys:
            value = metadata.get(key)
            if value:
                return str(value)
        return None

    # ------------------------------------------------------------------
    # Required lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    async def verify(self, *, workspace_id: str, config: Mapping[str, Any]) -> VerifyResult:
        """Hit the platform's identity endpoint and confirm the
        credentials in ``config`` work. Pure read — no side effects."""

    @abstractmethod
    async def send(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
        target: Optional[str],
        text: str,
    ) -> SendResult:
        """Deliver ``text`` to ``target`` (chat id, channel id, phone,
        URL, …) — whatever the platform's primitive is. When ``target``
        is None, drivers MAY use a sensible workspace default if one is
        known (e.g. Telegram's ``telegram_default_chat_id``)."""

    # ------------------------------------------------------------------
    # Webhook-mode (default = unsupported)
    # ------------------------------------------------------------------

    async def install_webhook(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
        webhook_url: str,
    ) -> VerifyResult:
        """Register ``webhook_url`` with the platform so inbound
        messages POST to us. Implemented only by drivers that declare
        ``ConnectivityMode.WEBHOOK`` in ``supported_modes``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support webhook mode"
        )

    async def uninstall_webhook(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
    ) -> bool:
        """Remove the webhook registration. Idempotent."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support webhook mode"
        )

    async def get_webhook_info(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
    ) -> Optional[str]:
        """Return the currently-registered webhook URL on the platform,
        or None if no webhook is set. Used by status reconciliation."""
        return None

    async def reregister_webhook(
        self,
        *,
        workspace_id: str,
        config: Mapping[str, Any],
        webhook_url: str,
    ) -> VerifyResult:
        """Give the platform the workspace's new webhook address after the old one was replaced
        (PRD-293 US-409), with only what the channel's row holds. The default is "cannot": a driver
        implements it only where its connect path already registers the address through the
        platform's API, and makes no other call."""
        raise NotImplementedError(
            f"{type(self).__name__} cannot register a webhook address again"
        )

    @classmethod
    def can_reregister_webhook(cls) -> bool:
        """Whether this driver implements ``reregister_webhook``."""
        return cls.reregister_webhook is not ChannelDriver.reregister_webhook

    # ------------------------------------------------------------------
    # Polling-mode (default = unsupported)
    # ------------------------------------------------------------------

    async def start_polling(
        self,
        *,
        connection_id: str,
        workspace_id: str,
        config: Mapping[str, Any],
    ) -> bool:
        raise NotImplementedError(
            f"{type(self).__name__} does not support polling mode"
        )

    async def stop_polling(
        self,
        *,
        connection_id: str,
    ) -> bool:
        raise NotImplementedError(
            f"{type(self).__name__} does not support polling mode"
        )

    def is_polling_running(self, *, connection_id: str) -> bool:
        return False

    # ------------------------------------------------------------------
    # Helpers — concrete drivers may override
    # ------------------------------------------------------------------

    def default_mode(self) -> ConnectivityMode:
        """The mode the dashboard pre-selects when this platform is
        chosen. Defaults to the first entry in ``supported_modes``."""
        if not self.supported_modes:
            raise RuntimeError(
                f"{type(self).__name__} declares no supported_modes — "
                f"override default_mode() or set supported_modes."
            )
        return self.supported_modes[0]

    def supports(self, mode: ConnectivityMode) -> bool:
        return mode in self.supported_modes
