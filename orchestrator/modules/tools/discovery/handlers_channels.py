"""Channel handlers for PlatformActionExecutor (PRD-143 S10).

Auto's hands on the messaging-channel surface (``channel_connections`` +
``channels/drivers/`` + ``ChannelManager``) — the same DB/service layer the
``/api/channels`` router uses. Connect delegates to the router-extracted
``api.channels.connect_channel_for_workspace`` so the driver-mediated
verify/install flow has exactly one implementation. Start and stop write the
row; the worker that owns channel polling starts or stops the adapter
(``channels.polling``), never the worker running the tool. ``workspace_id``
always comes from the executor context, never the params.
"""

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from channels.facts import clean_error, credential_set_values
from channels.slack_app.tokens import NOT_CONNECTED, edited_config, waits_for_add_to_slack
from modules.tools.discovery.channels_key_view import channels_as_seen
from core.workspaces.audit_capture import changes_to

logger = logging.getLogger(__name__)

# Who the call is made for: the executor injects it from the server-built context and strips any value the
# model wrote (``platform_executor._DRIVER_AWARE_ACTIONS``). Absent when the call is made for nobody.
DRIVING_USER_PARAM = "_driving_user_id"

# What a failed call answers: the detail goes to the log, never to the caller.
CHANNELS_NOT_READ = "The channel connections could not be read. Try again in a moment."
CHANNEL_NOT_CONNECTED = "The channel could not be connected. Try again in a moment."
CHANNEL_NOT_CHANGED = "The channel connection could not be changed. Try again in a moment."


def _forget_readiness(workspace_id: UUID) -> None:
    """Drop the workspace's held readiness check once a change is committed: it reads the channel's status."""
    from services.readiness import service as readiness

    readiness.forget(workspace_id)


def _row_dict(r, effective_status: str) -> Dict[str, Any]:
    return {
        "id": str(r.id),
        "platform": r.platform,
        "status": effective_status,
        "mode": r.mode or "webhook",
        "last_verified": r.last_verified.isoformat() if r.last_verified else None,
        "last_error": clean_error(r.last_error, r.config),  # PRD-293 US-209: no credential in the text
        "default_agent_id": r.default_agent_id,
        "message_count": r.message_count or 0,
        "last_activity_at": r.last_activity_at.isoformat() if r.last_activity_at else None,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


def _today_counts(db: Session, workspace_id: UUID) -> Optional[Dict[str, int]]:
    """Today's message counts by source (``services.channel_stats``); None when they cannot be read (logged),
    so the channel list still answers and the gap reads as unknown, never as no messages. The read runs inside
    a savepoint: a statement that fails ends there, so the session still serves whatever uses it next and the
    turn's own unsaved work stays."""
    from services.channel_stats import messages_today_by_source

    try:
        with db.begin_nested():
            return messages_today_by_source(db, workspace_id)
    except Exception:  # noqa: BLE001 — logged; the counts read as unknown (None)
        logger.exception("[channels] today's message counts could not be read for workspace %s", workspace_id)
        return None


@channels_as_seen  # PRD-299: a server key reads no stored failure text (channels_key_view)
async def list_channels(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List the workspace's channel connections, reconciled against live adapter state, and today's
    message counts by source (``services.channel_stats``, as ``GET /api/channels/analytics`` gives them;
    None when they cannot be read).

    A channel's webhook address is not part of the answer: the Channels screen shows it to the
    workspace's owners and admins (``api.channels.list_channels``).
    """
    try:
        rows = db.execute(
            text("""
                SELECT id, platform, status, mode, last_verified, last_error, config,
                       metadata, default_agent_id, message_count, last_activity_at, created_at
                FROM channel_connections
                WHERE workspace_id = :ws_id
                ORDER BY created_at DESC
            """),
            {"ws_id": str(workspace_id)},
        ).fetchall()

        try:
            from channels.manager import get_channel_manager
            manager = get_channel_manager()
        except Exception:
            logger.exception("[channels] channel manager unavailable; listing the stored status")
            manager = None

        channels = []
        for r in rows:
            effective_status = r.status
            if manager is not None and manager.is_running(str(r.id)):
                effective_status = "active"
            channels.append(_row_dict(r, effective_status))

        today = _today_counts(db, workspace_id)
        return {"success": True, "channels": channels, "count": len(channels), "today_by_source": today}
    except Exception as exc:
        logger.error("[channels] list_channels failed: %s", exc, exc_info=True)
        return {"success": False, "error": CHANNELS_NOT_READ}


async def connect_channel(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Connect a messaging channel via the canonical router flow (verify + install)."""
    platform = params.get("platform")
    if not platform:
        return {"success": False, "error": "Missing required parameter: platform"}
    config = params.get("config") or {}

    try:
        from api.channels import connect_channel_for_workspace

        result = await connect_channel_for_workspace(
            db,
            workspace_id=str(workspace_id),
            platform=platform,
            config=config,
            default_agent_id=params.get("default_agent_id"),
            mode=params.get("mode"),
            set_by=params.get(DRIVING_USER_PARAM),
        )
        return {"success": True, **result}
    except ValueError as exc:
        return {"success": False, "error": str(exc)}
    except Exception as exc:
        logger.error("[channels] connect_channel failed: %s", exc, exc_info=True)
        return {"success": False, "error": CHANNEL_NOT_CONNECTED}


def _merged_config(stored: Dict[str, Any], written: Any) -> Dict[str, Any]:
    """``written`` laid over the ``stored`` config, as a new dict. ``ValueError`` for a config that is no
    object, a trust setting that does not exist, or a key a shared-app Slack channel does not take (PRD-314)."""
    if not isinstance(written, dict):
        raise ValueError("config must be an object")
    from services.ingress_gate import TRIGGER_MODES, normalize_trigger_mode, with_trigger_mode

    merged = {**stored, **edited_config(stored, written)}
    if "trigger_mode" not in written:
        return merged
    mode = normalize_trigger_mode(written["trigger_mode"])
    if mode is None:
        raise ValueError(f"trigger_mode must be one of {list(TRIGGER_MODES)}")
    return with_trigger_mode(merged, mode)


async def configure_channel(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Update a channel connection's config and/or default agent (mirrors PUT /api/channels/{id}).

    F147: the call's config is MERGED into the stored one. A key it does not name
    is kept: the PRD-225 ``trigger_mode`` trust gate and credentials such as a
    ``bot_token``. A ``trigger_mode`` it does name must be a valid mode.
    """
    channel_id = params.get("channel_id")
    if not channel_id:
        return {"success": False, "error": "Missing required parameter: channel_id"}

    try:
        row = db.execute(
            text("SELECT id, config FROM channel_connections WHERE id = :id AND workspace_id = :ws_id"),
            {"id": str(channel_id), "ws_id": str(workspace_id)},
        ).fetchone()
        if not row:
            return {"success": False, "error": "Channel connection not found"}

        import json as _json

        updates = []
        bind: Dict[str, Any] = {"id": str(channel_id)}
        if "config" in params and params["config"] is not None:
            stored = row.config if isinstance(row.config, dict) else {}
            try:
                merged = _merged_config(stored, params["config"])
            except ValueError as exc:
                return {"success": False, "error": str(exc)}
            updates.append("config = :config")
            bind["config"] = _json.dumps(merged)
            # PRD-293 US-210: who and when, for the person the call is made for, only when a credential changes.
            stamp = credential_set_values(stored, merged, params.get(DRIVING_USER_PARAM))
            updates.extend(f"{column} = :{column}" for column in stamp)
            bind.update(stamp)
        if "default_agent_id" in params:
            from core.security.workspace_scope import agent_in_workspace

            if params["default_agent_id"] is not None and not agent_in_workspace(
                    db, params["default_agent_id"], workspace_id):
                return {"success": False, "error": "default_agent_id is not an agent of this workspace"}  # F149
            updates.append("default_agent_id = :agent_id")
            bind["agent_id"] = params["default_agent_id"]

        if not updates:
            return {"success": False, "error": "Nothing to update — provide config and/or default_agent_id"}

        updates.append("updated_at = NOW()")
        assignments = ", ".join(updates)
        with changes_to(db, "channel_connections", id=str(channel_id)):
            db.execute(text(f"UPDATE channel_connections SET {assignments} WHERE id = :id"), bind)  # noqa: S608 — columns named above
        db.commit()
        _forget_readiness(workspace_id)
        return {"success": True, "status": "updated", "channel_id": str(channel_id)}
    except Exception as exc:
        db.rollback()
        logger.error("[channels] configure_channel failed: %s", exc, exc_info=True)
        return {"success": False, "error": CHANNEL_NOT_CHANGED}


async def start_channel(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Mark a channel connection active; the polling worker starts its adapter
    (mirrors POST /api/channels/{id}/start)."""
    channel_id = params.get("channel_id")
    if not channel_id:
        return {"success": False, "error": "Missing required parameter: channel_id"}

    try:
        row = db.execute(
            text("SELECT id, config FROM channel_connections WHERE id = :id AND workspace_id = :ws_id"),
            {"id": str(channel_id), "ws_id": str(workspace_id)},
        ).fetchone()
        if not row:
            return {"success": False, "error": "Channel connection not found"}
        if waits_for_add_to_slack(getattr(row, "config", None)):  # PRD-314
            return {"success": False, "error": NOT_CONNECTED}

        with changes_to(db, "channel_connections", id=str(channel_id)):
            db.execute(
                text("UPDATE channel_connections SET status = 'active', updated_at = NOW() WHERE id = :id"),
                {"id": str(channel_id)},
            )
        db.commit()
        _forget_readiness(workspace_id)
        from channels.polling import apply_polling_change

        await apply_polling_change(str(channel_id))
        return {"success": True, "status": "started", "channel_id": str(channel_id)}
    except Exception as exc:
        db.rollback()
        logger.error("[channels] start_channel failed: %s", exc, exc_info=True)
        return {"success": False, "error": CHANNEL_NOT_CHANGED}


async def stop_channel(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Mark a channel connection inactive; the polling worker stops its adapter
    (mirrors POST /api/channels/{id}/stop)."""
    channel_id = params.get("channel_id")
    if not channel_id:
        return {"success": False, "error": "Missing required parameter: channel_id"}

    try:
        row = db.execute(
            text("SELECT id FROM channel_connections WHERE id = :id AND workspace_id = :ws_id"),
            {"id": str(channel_id), "ws_id": str(workspace_id)},
        ).fetchone()
        if not row:
            return {"success": False, "error": "Channel connection not found"}

        with changes_to(db, "channel_connections", id=str(channel_id)):
            db.execute(
                text("UPDATE channel_connections SET status = 'inactive', updated_at = NOW() WHERE id = :id"),
                {"id": str(channel_id)},
            )
        db.commit()
        _forget_readiness(workspace_id)
        from channels.polling import apply_polling_change

        await apply_polling_change(str(channel_id))
        return {"success": True, "status": "stopped", "channel_id": str(channel_id)}
    except Exception as exc:
        db.rollback()
        logger.error("[channels] stop_channel failed: %s", exc, exc_info=True)
        return {"success": False, "error": CHANNEL_NOT_CHANGED}
