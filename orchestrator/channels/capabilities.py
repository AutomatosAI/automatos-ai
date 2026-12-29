"""IDEA-070 Wave 2 — Single source of truth for channel platform capabilities.

Pure module (no DB, no config, no HTTP client imports) so both pure catalogue modules
(``core.services.notification_catalogue``) and runtime routers/dispatchers can read
from one authoritative definition without circular imports.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

DEFAULT_CHANNEL_DOMAIN = "email_and_messaging"
DEFAULT_CHANNEL_CAPABILITIES: Tuple[str, ...] = ("channel", "notifications")
# Strict ASCII digit patterns (never \d, which accepts Unicode digits).
_E164_RE = re.compile(r"^\+[1-9][0-9]{6,14}$")
_DISCORD_CHANNEL_ID_RE = re.compile(r"^[0-9]{1,25}$")


@dataclass(frozen=True)
class ChannelCapability:
    """Declarative capability metadata for one messaging/notification channel platform."""

    platform: str
    label: str
    domain_category: str = DEFAULT_CHANNEL_DOMAIN
    capabilities: Tuple[str, ...] = DEFAULT_CHANNEL_CAPABILITIES
    default_target_keys: Tuple[str, ...] = ()
    supports_notifications: bool = True
    requires_e164_target: bool = False
    requires_discord_channel_id: bool = False


CHANNEL_CAPABILITIES: Mapping[str, ChannelCapability] = {
    "telegram": ChannelCapability(
        platform="telegram",
        label="Telegram",
        default_target_keys=("default_chat_id", "default_target"),
    ),
    "slack": ChannelCapability(
        platform="slack",
        label="Slack",
        default_target_keys=("default_channel", "default_target"),
    ),
    "discord": ChannelCapability(
        platform="discord",
        label="Discord",
        default_target_keys=("default_channel_id", "default_target"),
        requires_discord_channel_id=True,
    ),
    "whatsapp": ChannelCapability(
        platform="whatsapp",
        label="WhatsApp",
        default_target_keys=("default_recipient", "default_target"),
        requires_e164_target=True,
    ),
    "webhook": ChannelCapability(
        platform="webhook",
        label="Webhook",
        default_target_keys=("webhook_url", "default_target"),
    ),
}


def is_valid_e164(value: Any) -> bool:
    """Return True when ``value`` is a valid ASCII E.164 phone number (e.g. ``+14155551234``)."""
    return isinstance(value, str) and bool(_E164_RE.fullmatch(value.strip()))


def is_valid_discord_channel_id(value: Any) -> bool:
    """Return True when ``value`` is a valid ASCII-digit Discord channel ID (1-25 digits)."""
    return isinstance(value, str) and bool(_DISCORD_CHANNEL_ID_RE.fullmatch(value.strip()))


def _target_valid(cap: ChannelCapability, value: str) -> bool:
    if cap.requires_e164_target:
        return is_valid_e164(value)
    if cap.requires_discord_channel_id:
        return is_valid_discord_channel_id(value)
    return True


def get_channel_capability(platform: Optional[str]) -> Optional[ChannelCapability]:
    """Return capability metadata for ``platform`` (case-insensitive), or None if unknown."""
    if not platform or not isinstance(platform, str):
        return None
    return CHANNEL_CAPABILITIES.get(platform.strip().lower())


def notification_platforms() -> frozenset[str]:
    """All channel platforms that support outbound notifications."""
    return frozenset(
        name for name, cap in CHANNEL_CAPABILITIES.items()
        if cap.supports_notifications
    )


def has_default_target(
    platform: Optional[str],
    config: Optional[Mapping[str, Any]],
    metadata: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True when ``config`` (or ``metadata``) provides a valid default target."""
    cap = get_channel_capability(platform)
    if cap is None:
        return False
    cfg = config if isinstance(config, Mapping) else {}
    for key in cap.default_target_keys:
        val = cfg.get(key)
        if isinstance(val, str) and val.strip():
            return _target_valid(cap, val)
    meta = metadata if isinstance(metadata, Mapping) else {}
    for key in ("default_target", "default_chat_id"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return _target_valid(cap, val)
    return False


__all__ = [
    "CHANNEL_CAPABILITIES",
    "DEFAULT_CHANNEL_CAPABILITIES",
    "DEFAULT_CHANNEL_DOMAIN",
    "ChannelCapability",
    "get_channel_capability",
    "has_default_target",
    "is_valid_discord_channel_id",
    "is_valid_e164",
    "notification_platforms",
]
