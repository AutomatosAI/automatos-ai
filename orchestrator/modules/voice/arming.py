"""
PRD-207 S7 / PRD-258 US-003: one-click arming of Auto Live
===========================================================

The body of ``POST /api/voice/arm`` (the route keeps the admin gate). Paste
the Retell API key, click Arm: a first arm creates the custom-LLM agent in
the customer's Retell account; a re-arm keeps the agent and sends ONE PATCH
with the tuning AND the endpoints built from the current
``config.PUBLIC_API_HOST``, so an agent created against one host (prod, an
old tunnel) is moved to the current one. Moved out of ``api/voice_retell.py``
by PRD-258 US-003 (D6: that file never grows).

The local edition names a new agent 'Auto Live (local)', so it is never
confused with prod's agent in a shared Retell dashboard.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from config import config
from core import editions
from core.auth.principal import resolve_user_pk
from core.models.system_settings import SavedBy
from modules.voice import live_settings, retell_api

logger = logging.getLogger(__name__)

AGENT_NAME_SAAS = "Auto Live"
AGENT_NAME_LOCAL = "Auto Live (local)"
# The voice a first arm gives the agent when the card names none.
DEFAULT_AGENT_VOICE_ID = "retell-Cimo"
# A Retell API key mis-filed into a workspace's voice field starts with this.
_RETELL_KEY_PREFIX = "key_"

HTTP_BAD_REQUEST = 400
HTTP_SERVER_ERROR = 500
HTTP_BAD_GATEWAY = 502


class ArmRefused(Exception):
    """Arming refused, with the HTTP status and an admin-honest reason."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def agent_name() -> str:
    """The name a newly created agent gets: one of its own where it must never be mistaken
    for the hosted product's agent in a shared Retell dashboard (``live_agent_named_apart``)."""
    if editions.current().live_agent_named_apart:
        return AGENT_NAME_LOCAL
    return AGENT_NAME_SAAS


def _current_endpoints() -> Dict[str, Any]:
    """The agent endpoints for ``config.PUBLIC_API_HOST``.

    Raises ``ValueError`` (logged) when the host is not a bare host name.
    """
    try:
        return retell_api.build_agent_endpoints(str(config.PUBLIC_API_HOST))
    except ValueError as exc:
        logger.error("voice_live_arm_bad_public_host err=%s", exc)
        raise


async def _create_agent(api_key: str, voice_id: Optional[str]) -> str:
    """First arm: create the custom-LLM agent.

    A bad ``PUBLIC_API_HOST`` is a 500 (no agent is born pointing nowhere);
    Retell's refusal is a 502.
    """
    try:
        endpoints = _current_endpoints()
    except ValueError as exc:
        raise ArmRefused(HTTP_SERVER_ERROR, str(exc)) from exc
    try:
        return await retell_api.create_custom_llm_agent(
            api_key,
            agent_name=agent_name(),
            endpoints=endpoints,
            voice_id=(voice_id or "").strip() or DEFAULT_AGENT_VOICE_ID,
        )
    except retell_api.RetellApiError as exc:
        raise ArmRefused(HTTP_BAD_GATEWAY, str(exc)) from exc


async def _repoint_agent(api_key: str, agent_id: str, *, key_is_new: bool) -> None:
    """Re-arm: ONE PATCH carrying the tuning and the current endpoints.

    A bad ``PUBLIC_API_HOST`` sends the tuning alone (the agent keeps its
    endpoints). A PATCH failure with the stored key is logged and arming goes
    on: the agent works with its prior settings. With a new key it is a 502:
    the PATCH is the key's first use, so a key that fails it is not stored.
    """
    settings = retell_api.build_agent_tuning()
    try:
        settings = {**settings, **_current_endpoints()}
        logger.info("voice_live_arm_repoint agent=%s host=%s", agent_id, config.PUBLIC_API_HOST)
    except ValueError:
        logger.warning("voice_live_arm_repoint_skipped agent=%s: re-tuning only", agent_id)
    try:
        await retell_api.update_agent(api_key, agent_id, settings)
    except retell_api.RetellApiError as exc:
        logger.warning("voice_live_arm_tune_failed agent=%s err=%s", agent_id, exc)
        if key_is_new:
            raise ArmRefused(HTTP_BAD_GATEWAY, f"The new API key was not saved. {exc}") from exc


def webhook_secret_takes_new_key(webhook_secret: Optional[str], old_key: Optional[str]) -> bool:
    """Whether a new API key also becomes the webhook secret, for every place that saves the key.

    Retell signs webhooks with the API key unless a distinct secret is configured: an empty slot, or
    one holding the old API key, takes the new key; a distinct secret is never overwritten.
    """
    return (webhook_secret or "").strip() in ("", (old_key or "").strip())


def _store_credentials(
    db: Session, creds: live_settings.RetellCredentials, api_key: str, agent_id: str, saved_by: SavedBy
) -> None:
    """File key, signing key and agent id, and flip the master toggle on, each as ``saved_by``'s save."""
    live_settings.set_voice_setting(db, live_settings.KEY_RETELL_API_KEY, api_key, saved_by)
    if webhook_secret_takes_new_key(creds.webhook_secret, creds.api_key):
        live_settings.set_voice_setting(db, live_settings.KEY_RETELL_WEBHOOK_SECRET, api_key, saved_by)
    live_settings.set_voice_setting(db, live_settings.KEY_RETELL_AGENT_ID, agent_id, saved_by)
    live_settings.set_voice_setting(db, live_settings.KEY_LIVE_ENABLED, "true", saved_by)


def _sweep_misfiled_key(db: Session, workspace_id: Optional[uuid.UUID]) -> None:
    """Drop a Retell API key mis-filed into the workspace's voice field."""
    from core.models.workspaces import Workspace

    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if workspace is None:
        return
    settings = dict(workspace.settings or {})
    voice_live = dict(settings.get("voice_live") or {})
    stray = str(voice_live.get("retell_voice_id") or "")
    if not stray.lower().startswith(_RETELL_KEY_PREFIX):
        return
    voice_live.pop("retell_voice_id", None)
    settings["voice_live"] = voice_live
    workspace.settings = settings
    from sqlalchemy.orm.attributes import flag_modified

    flag_modified(workspace, "settings")
    logger.info("voice_live_arm swept a mis-filed API key out of workspace %s", workspace.id)


async def arm(
    db: Session,
    *,
    enabled: bool,
    api_key: Optional[str],
    voice_id: Optional[str],
    workspace_id: Optional[uuid.UUID],
    caller: Any,
) -> dict:
    """Arm (or disarm) Auto Live platform-wide; ``caller`` (the request context) is a platform admin.

    ``enabled=False`` flips the master toggle only (creds stay, instant kill
    preserved). Raises ``ArmRefused``, storing nothing, when there is no key or
    Retell refuses the first-arm agent creation or, with a new key, the re-arm's
    agent update. Every row written is the caller's save: it
    records when and the caller's ``users.id`` (PRD-293 §4.6).
    """
    actor = getattr(getattr(caller, "user", None), "id", "?")
    saved_by = SavedBy(resolve_user_pk(db, caller))
    if not enabled:
        live_settings.set_voice_setting(db, live_settings.KEY_LIVE_ENABLED, "false", saved_by)
        db.commit()
        logger.warning("voice_live_disarmed by=%s", actor)
        return {"armed": live_settings.retell_credentials().armed, "platform_enabled": False}

    creds = live_settings.retell_credentials()
    key = (api_key or creds.api_key or "").strip()
    if not key:
        raise ArmRefused(HTTP_BAD_REQUEST, "Paste your Retell API key to arm Auto Live")

    agent_id = creds.agent_id
    if agent_id:
        await _repoint_agent(key, agent_id, key_is_new=key != creds.api_key)
    else:
        agent_id = await _create_agent(key, voice_id)

    _store_credentials(db, creds, key, agent_id, saved_by)
    _sweep_misfiled_key(db, workspace_id)
    db.commit()
    logger.info("voice_live_armed agent=%s by=%s", agent_id, actor)
    return {"armed": True, "platform_enabled": True, "agent_id": agent_id}
