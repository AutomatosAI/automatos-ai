"""The check a widget's callback destinations meet before they are stored (PRD-008-A.1).

Every writer of a ``callback`` block holding ``destinations`` runs it first: the Sites route
(``PATCH /api/sites/{site_id}/settings``, which answers the refusal 400) and the widget-config action
(``platform_update_widget_config``, on the Site and on the workspace's own settings alike). A refusal is one
``CallbackDestinationsRefused`` carrying the sentence the caller reads; nothing is written.

The shape checked is the dispatcher's::

    {"platform": "telegram"}                            # auto-resolves chat
    {"platform": "slack",   "channel_id":  "C01ABC..."}
    {"platform": "webhook", "webhook_url": "https://…"}

For Telegram / Slack / WhatsApp a ``ChannelConnection`` of that platform must exist in the workspace, the same
prerequisite the heartbeat "Report To" dropdown holds by listing only connected platforms. Its status is not
checked: an ``inactive`` channel is the normal state of a freshly connected Telegram bot before /start, and the
dispatcher answers a precise error when delivery fails.

A block that switches callbacks off and names only destinations that are stored already is not checked: nothing new
is stored, and a channel removed since must not keep callbacks on.
"""
from __future__ import annotations

from typing import Any, Mapping

from sqlalchemy.orm import Session

from core.models.channels import ChannelConnection
from services.destinations.base import CALLBACK_PLATFORMS

CALLBACK = "callback"
DESTINATIONS = "destinations"
WEBHOOK = "webhook"
ENABLED = "enabled"
WEB_SCHEMES = ("https://", "http://")


class CallbackDestinationsRefused(ValueError):
    """Callback destinations that are not stored; ``str(exc)`` is the sentence the caller reads."""


def _platform(idx: int, dest: Any) -> str:
    """The platform ``dest`` names, lower case; refused when ``dest`` is not an object or names none we send to."""
    if not isinstance(dest, dict):
        raise CallbackDestinationsRefused(f"callback.destinations[{idx}] must be an object")
    platform = str(dest.get("platform") or "").strip().lower()
    if not platform:
        raise CallbackDestinationsRefused(
            f"callback.destinations[{idx}].platform is required (one of {list(CALLBACK_PLATFORMS)})")
    if platform not in CALLBACK_PLATFORMS:
        raise CallbackDestinationsRefused(
            f"callback.destinations[{idx}].platform must be one of {list(CALLBACK_PLATFORMS)}; got {platform!r}")
    return platform


def _check_webhook(idx: int, dest: Mapping[str, Any]) -> None:
    """A webhook destination names an http(s) address."""
    url = str(dest.get("webhook_url") or "").strip()
    if not url:
        raise CallbackDestinationsRefused(f"callback.destinations[{idx}].webhook_url is required for webhook")
    if not url.startswith(WEB_SCHEMES):
        raise CallbackDestinationsRefused(f"callback.destinations[{idx}].webhook_url must start with http(s)://")


def _check_connection(db: Session, workspace_id: Any, platform: str) -> None:
    """The workspace has a channel connection of ``platform`` (any status; see the module)."""
    connection = (
        db.query(ChannelConnection.id)
        .filter(ChannelConnection.workspace_id == workspace_id, ChannelConnection.platform == platform)
        .first()
    )
    if connection is None:
        raise CallbackDestinationsRefused(
            f"No {platform} channel connection in this workspace — connect one under Settings → Channels first.")


def check_callback_destinations(destinations: Any, *, db: Session, workspace_id: Any) -> None:
    """Refuse ``destinations`` with ``CallbackDestinationsRefused`` unless each is one the dispatcher can send to
    for this workspace (see the module)."""
    if not isinstance(destinations, list):
        raise CallbackDestinationsRefused("callback.destinations must be a list")
    for idx, dest in enumerate(destinations):
        platform = _platform(idx, dest)
        if platform == WEBHOOK:
            _check_webhook(idx, dest)
        else:
            _check_connection(db, workspace_id, platform)


def _callback_block(settings: Any) -> Mapping[str, Any]:
    """The ``callback`` block of ``settings``; empty when it holds none."""
    block = settings.get(CALLBACK) if isinstance(settings, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def _only_switches_off(block: Mapping[str, Any], stored: Any) -> bool:
    """Whether ``block`` switches callbacks off and every destination it names is one the ``stored`` settings hold."""
    sent, held = block.get(DESTINATIONS), _callback_block(stored).get(DESTINATIONS)
    return (block.get(ENABLED) is False and isinstance(sent, list) and isinstance(held, list)
            and all(dest in held for dest in sent))


def check_callback_settings(settings: Any, *, stored: Any, db: Session, workspace_id: Any) -> None:
    """Run ``check_callback_destinations`` when ``settings`` sets a ``callback`` block holding ``destinations``
    (an empty or null value is an empty list), unless it only switches off what the ``stored`` settings hold."""
    block = _callback_block(settings)
    if DESTINATIONS in block and not _only_switches_off(block, stored):
        check_callback_destinations(block.get(DESTINATIONS) or [], db=db, workspace_id=workspace_id)


__all__ = ["CallbackDestinationsRefused", "check_callback_destinations", "check_callback_settings"]
