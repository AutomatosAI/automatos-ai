"""The one place a Slack channel's bot token is read (PRD-314 §4.2).

A Slack channel's ``config`` comes in two shapes:

* **Pasted:** ``bot_token`` and ``signing_secret``, as the form saves them.
* **Shared app** ("Add to Slack"): ``shared_slack_app: true`` and ``bot_token_encrypted``. It has no
  ``bot_token`` and no ``signing_secret``, so code that reads those keys directly finds nothing and fails
  closed. After Slack says the app was removed, ``bot_token_encrypted`` is gone too.

Everything that calls Slack for a channel asks :func:`slack_bot_token`. Everything else (the sender, the
notification dispatcher, the channel list) hands the config on as it is stored and never decrypts it.
"""
from __future__ import annotations

import logging
from typing import Any, FrozenSet, Mapping, Optional

from core.credentials.encryption import get_encryption_service

logger = logging.getLogger(__name__)

SHARED_APP_KEY = "shared_slack_app"
ENCRYPTED_TOKEN_KEY = "bot_token_encrypted"
#: Config keys only the "Add to Slack" flow writes: a person or an agent never sets them.
MANAGED_KEYS: FrozenSet[str] = frozenset({SHARED_APP_KEY, ENCRYPTED_TOKEN_KEY})
#: The config keys a person may change on a shared-app channel.
EDITABLE_KEYS: FrozenSet[str] = frozenset({"trigger_mode", "default_channel"})

DEFAULT_CHANNEL_KEY = "default_channel"  # config: the channel an admin chose for Automatos's own messages
DEFAULT_TARGET_KEY = "default_target"    # metadata: the person who installed the app, until an admin chooses

NOT_CONNECTED = "Slack is no longer connected. Use Add to Slack in Settings, Channels."
PASTED_TOKEN_MISSING = "bot_token is required"
MANAGED_KEY_REFUSED = "Slack connections made with Add to Slack cannot be set by hand. Use Add to Slack."


def is_shared_app(config: Any) -> bool:
    """Whether the channel was connected with the shared app ("Add to Slack")."""
    return isinstance(config, Mapping) and bool(config.get(SHARED_APP_KEY))


def sealed_config(token: str) -> dict:
    """The credential part of a shared-app channel's config: the token encrypted, never in the clear."""
    return {SHARED_APP_KEY: True, ENCRYPTED_TOKEN_KEY: get_encryption_service().encrypt(token)}


def own_messages_target(config: Mapping[str, Any], metadata: Any) -> Optional[str]:
    """Where a shared-app channel sends what no message asked for: the admin's channel, else the person who
    installed the app, else nowhere."""
    installer = metadata.get(DEFAULT_TARGET_KEY) if isinstance(metadata, Mapping) else None
    return str(config.get(DEFAULT_CHANNEL_KEY) or "").strip() or str(installer or "").strip() or None


def has_token(config: Any) -> bool:
    """Whether a shared-app channel still holds a token; decrypts nothing."""
    return is_shared_app(config) and bool(config.get(ENCRYPTED_TOKEN_KEY))


def waits_for_add_to_slack(config: Any) -> bool:
    """Whether the app was removed in Slack: a shared-app channel with no token, which only Add to Slack
    brings back."""
    return is_shared_app(config) and not has_token(config)


def slack_bot_token(config: Mapping[str, Any]) -> str:
    """The channel's bot token, ready to send to Slack; an empty string when there is none to use. A token
    that cannot be decrypted (the install's encryption key changed) is logged without its value."""
    if not is_shared_app(config):
        return str(config.get("bot_token") or "").strip()
    sealed = config.get(ENCRYPTED_TOKEN_KEY)
    if not sealed:
        return ""
    try:
        return get_encryption_service().decrypt(str(sealed)).strip()
    except Exception:  # noqa: BLE001 — logged; the caller reports the channel as not connected
        logger.exception("[slack-app] a stored Slack token could not be decrypted")
        return ""


def missing_token_error(config: Any) -> str:
    """What to say when :func:`slack_bot_token` answers nothing."""
    return NOT_CONNECTED if is_shared_app(config) else PASTED_TOKEN_MISSING


def refuse_managed_keys(config: Any) -> None:
    """``ValueError`` when a config written by hand names a key only "Add to Slack" writes."""
    if isinstance(config, Mapping) and MANAGED_KEYS & set(config):
        raise ValueError(MANAGED_KEY_REFUSED)


def edited_config(stored: Any, written: Mapping[str, Any]) -> dict:
    """The config an edit saves. A pasted channel takes ``written`` as it is. A shared-app channel keeps its
    token whatever the edit names, and takes only ``EDITABLE_KEYS``; any other key is a ``ValueError``."""
    refuse_managed_keys(written)
    if not is_shared_app(stored):
        return dict(written)
    if set(written) - EDITABLE_KEYS:
        raise ValueError(MANAGED_KEY_REFUSED)
    return {**stored, **written}


__all__ = [
    "DEFAULT_TARGET_KEY", "EDITABLE_KEYS", "ENCRYPTED_TOKEN_KEY", "MANAGED_KEYS", "MANAGED_KEY_REFUSED",
    "NOT_CONNECTED", "SHARED_APP_KEY", "edited_config", "has_token", "is_shared_app", "missing_token_error",
    "own_messages_target", "refuse_managed_keys", "sealed_config", "slack_bot_token", "waits_for_add_to_slack",
]
