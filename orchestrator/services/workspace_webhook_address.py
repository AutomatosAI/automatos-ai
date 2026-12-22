"""PRD-293 US-409 (D22): replacing a workspace's webhook address.

The address ``/api/webhooks/ws/{webhook_key}`` is the secret: whoever holds it can post to the workspace.
Replacing it issues a new key, so the old address stops working at once (the inbound route looks the key
up on every request), and then gives each connected channel the new address where its driver can.

* ``preview``: what Replace will do, changing nothing. Each connected channel that receives at the
  address (webhook mode, a driver with ``receives_at_workspace_address``), whether its driver gives the
  platform the new address itself (``ChannelDriver.can_reregister_webhook``) and, when not, what the
  person does; a bot kept in the workspace's older integration settings, which receives there too.
* ``save_new_key``: the new key, issued as the first one is (``uuid4().hex``), saved with every channel
  row's stored address in one commit.
* ``reregister``: each channel, one by one, ``re_registered``, ``must_reconnect`` or ``failed``. A failure
  never undoes the replace; the server log carries its detail with both keys and every credential taken out.
* ``record``: one audit record (who, when, how many channels of each outcome); never an address or a key.

No key and no address is logged, put in an error or in an audit record by this module.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from channels.drivers import ChannelDriver, UnknownPlatform, get_driver
from channels.facts import ACTIVE, DEFAULT_MODE, clean_error
from channels.slack_app.tokens import is_shared_app
from config import config
from core.auth.principal import resolve_user_pk
from core.models.workspaces import Workspace
from core.monitoring.request_log_guard import REDACTED
from core.workspaces.audit import AuditService
from services.workspace_view import WORKSPACE_WEBHOOK_PATH

logger = logging.getLogger(__name__)

RE_REGISTERED = "re_registered"
MUST_RECONNECT = "must_reconnect"
FAILED = "failed"
OUTCOMES = (RE_REGISTERED, MUST_RECONNECT, FAILED)

RE_REGISTERED_NOTE = "{name} was given the new address."
FAILED_NOTE = "{name} could not be given the new address. Reconnect it in Channels."
OUTSIDE_NOTE = ("Anything else you gave the address to, such as a script or an outside service, "
                "stops reaching this workspace until you give it the new address.")
LEGACY_NOTE = "A {name} bot set up in the workspace's older integration settings: give {name} the new address."

AUDIT_ACTION = "workspace:webhook_address_replaced"
AUDIT_RESOURCE_TYPE = "workspace"
AUDIT_ACTOR_PERSON = "user"
AUDIT_ACTOR_SERVICE = "system"

# A bot kept in ``workspaces.settings.integrations`` (no channel row) that receives at the address, by the
# key that holds its token, and its platform's name.
LEGACY_INBOUND_TOKENS = (("telegram_bot_token", "Telegram"), ("slack_bot_token", "Slack"),
                         ("whatsapp_access_token", "WhatsApp"))
INTEGRATIONS_KEY = "integrations"

_RECEIVING_CHANNELS = text("""
    SELECT id, platform, config FROM channel_connections
    WHERE workspace_id = :ws AND status = :active AND COALESCE(mode, :webhook) = :webhook
    ORDER BY created_at ASC
""")
_READDRESS_CHANNELS = text("""
    UPDATE channel_connections SET webhook_url = :address, updated_at = NOW()
    WHERE workspace_id = :ws AND webhook_url IS NOT NULL
""")


class AddressNotSaved(RuntimeError):
    """The new key could not be saved; nothing was changed. Its message holds no key."""


@dataclass(frozen=True)
class ReceivingChannel:
    """A connected channel whose platform posts to the workspace's address."""

    id: str
    platform: str
    name: str
    config: Mapping[str, Any]
    driver: ChannelDriver


@dataclass(frozen=True)
class Readdress:
    """One replace: the workspace, the channels' new address, and both keys (taken out of every log line)."""

    workspace_id: str
    address: str
    keys: Tuple[str, ...]


def channel_webhook_address(webhook_key: str) -> str:
    """The inbound address a channel's platform is given: the public API host, the path, the key."""
    return f"https://{config.PUBLIC_API_HOST}{WORKSPACE_WEBHOOK_PATH}{webhook_key}"


def _config_of(value: Any) -> Mapping[str, Any]:
    """A row's config as a mapping: an older row may hold JSON text; anything else is empty."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _receiving(row: Any) -> Optional[ReceivingChannel]:
    try:
        driver = get_driver(row.platform)()
    except UnknownPlatform:
        return None
    config_of_row = _config_of(row.config)
    # PRD-314: the shared Slack app's events arrive at its own address, so this one's change is no concern.
    if not driver.receives_at_workspace_address or is_shared_app(config_of_row):
        return None
    name = driver.display_name or str(row.platform).title()
    return ReceivingChannel(str(row.id), row.platform, name, config_of_row, driver)


def receiving_channels(db: Session, workspace_id: Any) -> Tuple[ReceivingChannel, ...]:
    """The workspace's connected webhook-mode channels whose platform posts to its address, oldest first."""
    rows = db.execute(_RECEIVING_CHANNELS, {"ws": str(workspace_id), "active": ACTIVE, "webhook": DEFAULT_MODE})
    channels = (_receiving(row) for row in rows.fetchall())
    return tuple(channel for channel in channels if channel is not None)


def _legacy_bots(db: Session, workspace_id: Any, channels: Sequence[ReceivingChannel]) -> List[str]:
    """The platforms of bots kept in the older integration settings with no connected channel of their own."""
    workspace = db.get(Workspace, workspace_id)
    integrations = ((workspace.settings or {}) if workspace else {}).get(INTEGRATIONS_KEY) or {}
    connected = {channel.name for channel in channels}
    return [name for key, name in LEGACY_INBOUND_TOKENS if integrations.get(key) and name not in connected]


def _preview_entry(channel: ReceivingChannel) -> Dict[str, Any]:
    """A channel in the preview: whether its driver gives the platform the new address, else what to do."""
    re_registers = type(channel.driver).can_reregister_webhook()
    return {"id": channel.id, "platform": channel.platform, "name": channel.name, "re_registers": re_registers,
            "step": None if re_registers else channel.driver.address_change_step}


def preview(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """What Replace will do, without changing anything: ``channels``, ``elsewhere`` (each other holder of the
    address the workspace's own settings name) and ``outside`` (what Automatos cannot know of)."""
    channels = receiving_channels(db, workspace_id)
    return {
        "channels": [_preview_entry(channel) for channel in channels],
        "elsewhere": [LEGACY_NOTE.format(name=name) for name in _legacy_bots(db, workspace_id, channels)],
        "outside": OUTSIDE_NOTE,
    }


def save_new_key(db: Session, workspace_id: Any) -> Tuple[Optional[str], str]:
    """Issue and save a new key, and give every channel row of the workspace that stores an address the new
    one, in one commit. Answers the old key (None when there was none) and the new. Raises
    ``AddressNotSaved`` when the save fails, after rolling it back; the error's text never names a key."""
    workspace = db.get(Workspace, workspace_id)
    if workspace is None:
        raise LookupError("workspace not found")
    old_key, new_key = workspace.webhook_key, uuid4().hex
    try:
        workspace.webhook_key = new_key
        db.execute(_READDRESS_CHANNELS, {"address": channel_webhook_address(new_key), "ws": str(workspace_id)})
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("the webhook address of workspace %s could not be saved (%s)", workspace_id, type(exc).__name__)
        raise AddressNotSaved("the new webhook address could not be saved") from None
    return old_key, new_key


def _scrubbed(detail: Optional[str], channel: ReceivingChannel, readdress: Readdress) -> str:
    """``detail`` with the channel's credentials, every URL's path and both keys taken out."""
    cleaned = clean_error(detail, channel.config) or ""
    for key in readdress.keys:
        cleaned = cleaned.replace(key, REDACTED)
    return cleaned


def _outcome(channel: ReceivingChannel, outcome: str, note: str) -> Dict[str, str]:
    return {"id": channel.id, "platform": channel.platform, "name": channel.name, "outcome": outcome,
            "note": note.format(name=channel.name)}


def _failed(channel: ReceivingChannel, readdress: Readdress, detail: Optional[str]) -> Dict[str, str]:
    logger.warning("workspace %s: %s channel %s was not given the new webhook address: %s",
                   readdress.workspace_id, channel.platform, channel.id, _scrubbed(detail, channel, readdress))
    return _outcome(channel, FAILED, FAILED_NOTE)


async def _reregister_one(channel: ReceivingChannel, readdress: Readdress) -> Dict[str, str]:
    if not type(channel.driver).can_reregister_webhook():
        return _outcome(channel, MUST_RECONNECT, channel.driver.address_change_step)
    try:
        result = await channel.driver.reregister_webhook(
            workspace_id=readdress.workspace_id, config=channel.config, webhook_url=readdress.address,
        )
    # A failed channel is reported and the replace stands. Its detail is logged scrubbed, not as a
    # traceback, whose text could quote the address.
    except Exception as exc:  # noqa: BLE001
        return _failed(channel, readdress, f"{type(exc).__name__}: {exc}")
    if result.ok:
        return _outcome(channel, RE_REGISTERED, RE_REGISTERED_NOTE)
    return _failed(channel, readdress, result.error)


async def reregister(channels: Sequence[ReceivingChannel], readdress: Readdress) -> List[Dict[str, str]]:
    """Give each channel the new address, one by one; never raises."""
    return [await _reregister_one(channel, readdress) for channel in channels]


def _counts(outcomes: Sequence[Mapping[str, str]]) -> Dict[str, int]:
    return {name: sum(1 for item in outcomes if item["outcome"] == name) for name in OUTCOMES}


def record(db: Session, workspace_id: Any, user_pk: Optional[int], outcomes: Sequence[Mapping[str, str]]) -> None:
    """One audit record of the replace and one log line: who (``user_pk``, resolved before anything was
    saved), and how many channels of each outcome."""
    counts = _counts(outcomes)
    AuditService(db).log(
        workspace_id=str(workspace_id),
        user_id=user_pk,
        action=AUDIT_ACTION,
        resource_type=AUDIT_RESOURCE_TYPE,
        resource_id=str(workspace_id),
        details={**counts, "channels": [{"id": item["id"], "platform": item["platform"],
                                         "outcome": item["outcome"]} for item in outcomes]},
        actor_type=AUDIT_ACTOR_PERSON if user_pk is not None else AUDIT_ACTOR_SERVICE,
    )
    logger.info("workspace %s: webhook address replaced by user %s; channels %s", workspace_id, user_pk, counts)


def _reregister_all(run: Callable[..., Any], channels: Sequence[ReceivingChannel],
                    readdress: Readdress) -> List[Dict[str, str]]:
    """``reregister`` through ``run``; should ``run`` itself fail, every channel reads ``failed``."""
    try:
        return run(reregister, channels, readdress)
    # The key is saved: whatever went wrong, each channel is reported and the answer goes out. Logged by
    # the error's type only, whose text could quote the address.
    except Exception as exc:  # noqa: BLE001
        logger.error("workspace %s: the channels could not be given the new webhook address (%s)",
                     readdress.workspace_id, type(exc).__name__)
        return [_outcome(channel, FAILED, FAILED_NOTE) for channel in channels]


def _record_safely(db: Session, workspace_id: Any, user_pk: Optional[int],
                   outcomes: Sequence[Mapping[str, str]]) -> None:
    """``record``; a failed audit write is logged (its type only: no key, no address) and rolled back, and
    never stops the answer of a replace that is already saved."""
    try:
        record(db, workspace_id, user_pk, outcomes)
    except Exception as exc:  # noqa: BLE001
        logger.error("workspace %s: the webhook address was replaced; its audit record could not be written (%s)",
                     workspace_id, type(exc).__name__)
        db.rollback()


def replace(db: Session, ctx: Any, run: Callable[..., Any]) -> Tuple[str, List[Dict[str, str]]]:
    """Replace the workspace's address: resolve who is acting, save a new key, give each receiving channel
    the new address (``run`` runs the async ``reregister``: ``anyio.from_thread.run`` in a route), write the
    record. Answers the new key and each channel's outcome. Once the new key is saved nothing stops that
    answer: a channel step or an audit write that fails is logged and reported, never raised."""
    user_pk = resolve_user_pk(db, ctx)
    channels = receiving_channels(db, ctx.workspace_id)
    old_key, new_key = save_new_key(db, ctx.workspace_id)
    readdress = Readdress(str(ctx.workspace_id), channel_webhook_address(new_key),
                          tuple(key for key in (old_key, new_key) if key))
    outcomes = _reregister_all(run, channels, readdress)
    _record_safely(db, ctx.workspace_id, user_pk, outcomes)
    return new_key, outcomes


__all__ = [
    "AddressNotSaved", "FAILED", "MUST_RECONNECT", "RE_REGISTERED", "Readdress", "ReceivingChannel",
    "channel_webhook_address", "preview", "receiving_channels", "record", "reregister", "replace",
    "save_new_key",
]
