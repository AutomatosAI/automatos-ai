"""
Channel Management API (PRD-55 US-023, PRD-008-A.4)
====================================================

CRUD endpoints for managing channel connections. Per-platform behaviour
lives in ``channels/drivers/``; this module is platform-agnostic.

The driver tells us what config the merchant must paste, what modes it
supports (webhook / polling), and how to verify, send, install/uninstall
webhook, and start/stop polling.
"""

import json as _json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.database.database import get_db
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import may_see_webhook_address, require_workspace_permission
from core.models.secret_set import secret_set_values
from core.workspaces.audit_capture import changes_to

from channels.facts import (
    clean_error,
    connected_platforms,
    credential_set_values,
    list_channel_views,
    status_reader,
)
from channels.polling import apply_polling_change
from channels.slack_app.audit import disconnect_notice, record_disconnect
from channels.slack_app.oauth import is_configured as slack_app_configured
from channels.slack_app.tokens import (
    NOT_CONNECTED,
    edited_config,
    is_shared_app,
    refuse_managed_keys,
    waits_for_add_to_slack,
)
from channels.drivers import (
    ConnectivityMode,
    UnknownPlatform,
    VerifyResult,
    get_driver,
    list_platforms,
)
from services.readiness import service as readiness
from services.workspace_webhook_address import channel_webhook_address
from services.ingress_gate import (  # PRD-225 US-006: per-channel trust gate
    TRIGGER_MODES,
    normalize_trigger_mode,
    with_trigger_mode,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/channels", tags=["channels"])


# ---------------------------------------------------------------------------
# Driver-mediated helpers
# ---------------------------------------------------------------------------

def _webhook_url_for(db: Session, workspace_id) -> Optional[str]:
    """Build the inbound webhook URL the platform should POST to, on the
    public API host (``PUBLIC_API_HOST``). Uses
    ``workspaces.webhook_key`` (URL-as-secret) so the URL itself
    authenticates the inbound request. None if no key is provisioned —
    caller decides whether to fail or skip install."""
    row = db.execute(
        text("SELECT webhook_key FROM workspaces WHERE id = :ws"),
        {"ws": str(workspace_id)},
    ).fetchone()
    if not row or not row.webhook_key:
        return None
    return channel_webhook_address(row.webhook_key)


UNKNOWN_ERROR = "Unknown error"


def _verify_result_dict(result: VerifyResult, config: Dict[str, Any]) -> Dict[str, Any]:
    """Marshal a ``VerifyResult`` into the dict shape the dashboard
    /test handler consumes. An error's text carries none of the channel's
    credentials (``channels.facts.clean_error``)."""
    if result.ok:
        return {
            "status": "connected",
            "identity": result.identity,
            "bot_name": (result.metadata or {}).get("username"),
            "team": (result.metadata or {}).get("team"),
            "metadata": dict(result.metadata or {}),
        }
    return {"status": "error", "detail": clean_error(result.error, config) or UNKNOWN_ERROR}


def _merged_metadata(
    db: Session,
    channel_id: str,
    result: VerifyResult,
    extra_metadata: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """The row's stored metadata with the driver's and ``extra_metadata`` laid over it, as a new dict."""
    row = db.execute(
        text("SELECT metadata FROM channel_connections WHERE id = :id"),
        {"id": channel_id},
    ).fetchone()
    stored = row.metadata if row and isinstance(row.metadata, dict) else {}
    return {**stored, **dict(result.metadata or {}), **(extra_metadata or {})}


def _save_verify_outcome(
    db: Session,
    channel_id: str,
    result: VerifyResult,
    *,
    extra_metadata: Optional[Dict[str, Any]] = None,
    tested: bool = False,
) -> None:
    """Persist the outcome of a verify on the row: status,
    last_verified, last_error, and any metadata the driver returned; for a
    Test (``tested``), its outcome and time too (PRD-293 US-209).

    A connect decides the status. A Test never starts a stopped channel, and
    never stops a running bot because one check failed. It ends an error once
    the credentials work, and puts a connected webhook channel, which has no
    bot to stop, in error when they do not.
    Best-effort — never raises."""
    try:
        now = datetime.now(timezone.utc)
        new_status = "active" if result.ok else "error"
        new_error = None if result.ok else (result.error or "verify failed")
        merged_meta = _merged_metadata(db, channel_id, result, extra_metadata)

        with changes_to(db, "channel_connections", id=channel_id):
            db.execute(
                text(
                    """
                    UPDATE channel_connections
                    SET status = CASE
                            WHEN NOT :tested THEN :status
                            WHEN :ok AND status = 'error' THEN 'active'
                            WHEN NOT :ok AND status = 'active' AND mode <> 'polling' THEN 'error'
                            ELSE status
                        END,
                        last_verified = CASE WHEN :ok THEN :now ELSE last_verified END,
                        last_error = :err,
                        metadata = CAST(:meta AS JSON),
                        last_test_at = CASE WHEN :tested THEN :now ELSE last_test_at END,
                        last_test_ok = CASE WHEN :tested THEN :ok ELSE last_test_ok END,
                        updated_at = NOW()
                    WHERE id = :id
                    """
                ),
                {
                    "status": new_status,
                    "ok": result.ok,
                    "now": now,
                    "err": new_error,
                    "meta": _json.dumps(merged_meta),
                    "tested": tested,
                    "id": channel_id,
                },
            )
        db.commit()
    except Exception:
        logger.exception("Failed to persist verify outcome for channel %s", channel_id)
        db.rollback()


def _save_install_error(db: Session, channel_id: str, error: str) -> None:
    """Record why the platform did not take the webhook address. The credentials
    work, so the channel stays active and a person can set the address by hand."""
    with changes_to(db, "channel_connections", id=channel_id):
        db.execute(
            text("UPDATE channel_connections SET last_error = :err, updated_at = NOW() WHERE id = :id"),
            {"err": error, "id": channel_id},
        )
    db.commit()


def _mark_active(db: Session, channel_id: str) -> None:
    """Flip the row to ``status='active'``. Best-effort — never raises."""
    try:
        with changes_to(db, "channel_connections", id=channel_id):
            db.execute(
                text("UPDATE channel_connections SET status = 'active', updated_at = NOW() WHERE id = :id"),
                {"id": channel_id},
            )
        db.commit()
    except Exception:
        logger.exception("Failed to mark channel %s active", channel_id)
        db.rollback()


@router.get("")
def list_channels(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List all channel connections for the current workspace, each with its
    facts (PRD-293 US-209: ``channels.facts``): the account it is connected as,
    its state in words and its error's text with nothing secret in it, the last
    Test, what uses it, and when and by whom its credentials were set (US-210).

    The ``status`` column is reconciled against ``ChannelManager`` at
    read time: a row whose polling adapter is still running is reported
    as ``active``, on any worker (``is_running`` reads the running set
    the polling worker publishes). The DB is not written back: the polling
    worker converges the adapters to the rows, so writing a running
    adapter's state into its row would undo a stop saved on another worker
    before the polling worker had applied it. No platform is called. A plain
    ``def``: it awaits nothing, so FastAPI runs its database and Redis reads in
    the threadpool.
    """
    return list_channel_views(db, ctx.workspace_id, may_see_webhook_address(db, ctx))


@router.post("", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def create_channel(
    payload: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Create a new channel connection, recording who set its credentials and when (PRD-293 US-210)."""
    try:
        return await connect_channel_for_workspace(
            db,
            workspace_id=str(ctx.workspace_id),
            platform=payload.get("platform", ""),
            config=payload.get("config", {}),
            default_agent_id=payload.get("default_agent_id"),
            mode=payload.get("mode"),
            set_by=resolve_user_pk(db, ctx),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))


def _validate_connect_request(
    db: Session,
    workspace_id: str,
    platform: str,
    config: Dict[str, Any],
    default_agent_id: Optional[str],
) -> None:
    """Raise ``ValueError`` before anything is written: a platform with no
    driver, a field its driver requires left empty, or another workspace's
    default agent. The driver registry is the one list of platforms."""
    try:
        driver_cls = get_driver(platform)
    except UnknownPlatform:
        raise ValueError(f"Platform must be one of {list_platforms()}") from None

    refuse_managed_keys(config)  # PRD-314: only "Add to Slack" writes a shared-app channel
    missing = [key for key, _label, _placeholder in driver_cls.required_config if not config.get(key)]
    if missing:
        raise ValueError(f"Missing required config fields for {platform}: {missing}")
    # F149: a channel's default agent is one of its own workspace's.
    from core.security.workspace_scope import agent_in_workspace

    if default_agent_id not in (None, "") and not agent_in_workspace(db, default_agent_id, workspace_id):
        raise ValueError("default_agent_id is not an agent of this workspace")


def _insert_inactive_connection(
    db: Session,
    workspace_id: str,
    platform: str,
    config: Dict[str, Any],
    default_agent_id: Optional[str],
    set_by: Optional[int],
) -> UUID:
    """Save the new row as ``inactive``, with when and by whom its credentials were set (neither when no
    person is behind the connect); the driver's verify decides what it becomes."""
    conn_id = uuid4()
    with changes_to(db, "channel_connections", id=conn_id):
        db.execute(
            text("""
                INSERT INTO channel_connections
                    (id, workspace_id, platform, config, status, default_agent_id, set_at, set_by, created_at, updated_at)
                VALUES (:id, :ws_id, :platform, :config, 'inactive', :agent_id, :set_at, :set_by, NOW(), NOW())
            """),
            {
                "id": str(conn_id),
                "ws_id": str(workspace_id),
                "platform": platform,
                "config": _json.dumps(config),
                "agent_id": default_agent_id,
                **secret_set_values(set_by),
            },
        )
    db.commit()

    logger.info("Created channel connection %s (%s) for workspace %s", conn_id, platform, workspace_id)
    return conn_id


def _connect_mode(driver: Any, mode: Optional[str]) -> str:
    """The mode asked for, or the driver's preferred one when it does not support it."""
    requested_mode = str(mode or driver.default_mode().value).lower()
    if not driver.supports(ConnectivityMode(requested_mode) if requested_mode in {"webhook", "polling"} else driver.default_mode()):
        # Fall back to the driver's preferred mode rather than erroring.
        requested_mode = driver.default_mode().value
    return requested_mode


async def _install_connect_webhook(
    db: Session,
    driver: Any,
    conn_id: UUID,
    workspace_id: str,
    platform: str,
    config: Dict[str, Any],
) -> Tuple[Optional[str], Optional[VerifyResult]]:
    """Webhook mode: register the inbound URL with the platform and record the
    outcome on the row. Returns the URL and the install result (None, None
    when the workspace has no webhook key)."""
    install_result: Optional[VerifyResult] = None
    webhook_url = _webhook_url_for(db, workspace_id)
    if webhook_url:
        try:
            install_result = await driver.install_webhook(
                workspace_id=str(workspace_id),
                config=config,
                webhook_url=webhook_url,
            )
        except NotImplementedError:
            install_result = VerifyResult(ok=True, identity=webhook_url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("install_webhook failed for %s: %s", platform, exc)
            install_result = VerifyResult(ok=False, error=str(exc))
        if install_result and install_result.ok:
            with changes_to(db, "channel_connections", id=conn_id):
                db.execute(
                    text(
                        "UPDATE channel_connections SET webhook_url = :url, updated_at = NOW() "
                        "WHERE id = :id"
                    ),
                    {"url": webhook_url, "id": str(conn_id)},
                )
            db.commit()
        elif install_result:
            _save_install_error(
                db, str(conn_id), f"verify ok but webhook install failed: {install_result.error}",
            )
    return webhook_url, install_result


def _connected_reply(
    conn_id: UUID,
    platform: str,
    requested_mode: str,
    webhook_url: Optional[str],
    verify_result: VerifyResult,
    install_result: Optional[VerifyResult],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """What the connect flow answers once verify passed."""
    return {
        "id": str(conn_id),
        "platform": platform,
        "status": "active",
        "mode": requested_mode,
        "webhook_url": webhook_url,
        "test": _verify_result_dict(verify_result, config),
        "install": (
            _verify_result_dict(install_result, config)
            if install_result is not None else None
        ),
    }


async def connect_channel_for_workspace(
    db: Session,
    workspace_id: str,
    platform: str,
    config: Dict[str, Any],
    default_agent_id: Optional[str] = None,
    mode: Optional[str] = None,
    set_by: Optional[int] = None,
) -> Dict[str, Any]:
    """Create, verify and activate a channel connection — the single connect flow.

    Shared by ``POST /api/channels`` and the ``platform_connect_channel`` tool
    (PRD-143 S10), so the driver-mediated verify + install_webhook behaviour
    cannot drift between the dashboard and Auto. A polling-mode bot is started
    by the worker that owns channel polling (``channels.polling``), never in
    the request's own process. Raises ``ValueError`` on a platform with no
    driver or a required field left empty, before any row is written — the
    router maps that to HTTP 400. ``set_by`` is the person (``users.id``)
    setting the credentials; None records neither who nor when (PRD-293 US-210).
    """
    platform = (platform or "").lower()
    _validate_connect_request(db, workspace_id, platform, config, default_agent_id)
    conn_id = _insert_inactive_connection(db, workspace_id, platform, config, default_agent_id, set_by)

    # PRD-008-A.4 — driver-mediated verify + (install_webhook | the polling worker)
    driver = get_driver(platform)()
    requested_mode = _connect_mode(driver, mode)

    verify_result = await driver.verify(workspace_id=str(workspace_id), config=config)

    # Persist the mode on the row now that we know which one we'll use.
    with changes_to(db, "channel_connections", id=conn_id):
        db.execute(
            text("UPDATE channel_connections SET mode = :mode WHERE id = :id"),
            {"mode": requested_mode, "id": str(conn_id)},
        )
    db.commit()

    # If verify failed, persist the error and bail — no point installing
    # webhooks or starting polling against creds we know don't work.
    _save_verify_outcome(db, str(conn_id), verify_result)
    readiness.forget(workspace_id)
    if not verify_result.ok:
        return {
            "id": str(conn_id),
            "platform": platform,
            "status": "error",
            "mode": requested_mode,
            "test": _verify_result_dict(verify_result, config),
        }

    webhook_url: Optional[str] = None
    install_result: Optional[VerifyResult] = None

    if requested_mode == "webhook":
        webhook_url, install_result = await _install_connect_webhook(
            db, driver, conn_id, workspace_id, platform, config,
        )
        readiness.forget(workspace_id)  # a webhook that could not be set changed the row's status again
    elif requested_mode == "polling":
        await apply_polling_change(str(conn_id))

    return _connected_reply(conn_id, platform, requested_mode, webhook_url, verify_result, install_result, config)


def _current_channel_config(db: Session, channel_id: str) -> Dict[str, Any]:
    """The channel row's stored config JSONB (``{}`` if absent/non-dict).

    Read-only helper so both the trigger_mode-only update and the config-only
    update (which must preserve the stored mode, P225-RVW-7) read the current
    config from one place.
    """
    existing = db.execute(
        text("SELECT config FROM channel_connections WHERE id = :id"),
        {"id": channel_id},
    ).fetchone()
    return existing.config if existing and isinstance(existing.config, dict) else {}


def _update_channel_config(db: Session, channel_id: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The config the edit writes, its trigger_mode merged in or carried across; None when the
    edit changes neither."""
    # PRD-225 US-006: trigger_mode rides the config JSONB (no new column). Merge
    # it into the config being written — rebuild-don't-mutate — so a mode update
    # never clobbers credentials and a config update never drops the mode.
    new_config: Optional[Dict[str, Any]] = None
    if "config" in payload:
        written = payload["config"] if isinstance(payload["config"], dict) else {}
        try:
            new_config = edited_config(_current_channel_config(db, channel_id), written)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
    if "trigger_mode" in payload:
        mode = normalize_trigger_mode(payload["trigger_mode"])
        if mode is None:
            raise HTTPException(400, f"trigger_mode must be one of {list(TRIGGER_MODES)}")
        if new_config is None:
            new_config = with_trigger_mode(_current_channel_config(db, channel_id), mode)
        else:
            new_config = with_trigger_mode(new_config, mode)
    elif new_config is not None and "trigger_mode" not in new_config:
        # P225-RVW-7: a config-only edit (e.g. rotating a bot_token) REPLACES the
        # whole config JSONB. list_channels never surfaces the raw config (it
        # holds creds), so the client can't round-trip trigger_mode itself —
        # carry the stored mode across, or the operator's allow_all /
        # communication_only choice silently reverts to the strict default.
        stored = normalize_trigger_mode(
            _current_channel_config(db, channel_id).get("trigger_mode")
        )
        if stored is not None:
            new_config = with_trigger_mode(new_config, stored)
    return new_config


@router.put("/{channel_id}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def update_channel(
    channel_id: str,
    payload: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Update a channel connection's config. A config that changes the channel's
    credentials records when and by whom, neither when no person is behind the
    request; one that changes no credential records nothing
    (``channels.facts.credential_set_values``, PRD-293 US-210)."""
    row = db.execute(
        text("SELECT id FROM channel_connections WHERE id = :id AND workspace_id = :ws_id"),
        {"id": channel_id, "ws_id": str(ctx.workspace_id)},
    ).fetchone()

    if not row:
        raise HTTPException(404, "Channel connection not found")

    updates = []
    params: Dict[str, Any] = {"id": channel_id}

    new_config = _update_channel_config(db, channel_id, payload)
    if new_config is not None:
        updates.append("config = :config")
        params["config"] = _json.dumps(new_config)
        stamp = credential_set_values(_current_channel_config(db, channel_id), new_config, resolve_user_pk(db, ctx))
        updates.extend(f"{column} = :{column}" for column in stamp)
        params.update(stamp)
    if "default_agent_id" in payload:
        from core.security.workspace_scope import agent_in_workspace

        if payload["default_agent_id"] is not None and not agent_in_workspace(
                db, payload["default_agent_id"], ctx.workspace_id):
            raise HTTPException(400, "default_agent_id is not an agent of this workspace")  # F149
        updates.append("default_agent_id = :agent_id")
        params["agent_id"] = payload["default_agent_id"]

    if updates:
        updates.append("updated_at = NOW()")
        with changes_to(db, "channel_connections", id=channel_id):
            db.execute(
                text(f"UPDATE channel_connections SET {', '.join(updates)} WHERE id = :id"),  # noqa: S608 — columns named above
                params,
            )
        db.commit()
        readiness.forget(ctx.workspace_id)

    return {"status": "updated"}


@router.delete("/{channel_id}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def delete_channel(
    channel_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Delete a channel connection.

    Calls the driver's ``uninstall_webhook`` first (so the platform
    stops POSTing to us), then removes the row; the worker that owns
    channel polling stops a polling adapter once the row is gone. The
    driver call is best-effort — the row is always deleted even if it
    fails. A channel of the shared Slack app (PRD-314 §4.5) has its token
    revoked and the disconnect audited; when Slack did not confirm it, the
    answer's ``notice`` says how to remove the app in Slack.
    """
    row = db.execute(
        text(
            "SELECT id, platform, mode, config FROM channel_connections "
            "WHERE id = :id AND workspace_id = :ws_id"
        ),
        {"id": channel_id, "ws_id": str(ctx.workspace_id)},
    ).fetchone()

    if not row:
        raise HTTPException(404, "Channel connection not found")

    config = row.config or {}
    if isinstance(config, str):
        try:
            config = _json.loads(config)
        except Exception:
            config = {}

    try:
        driver = get_driver(row.platform)()
    except UnknownPlatform:
        driver = None

    uninstalled = False
    if driver is not None:
        if (row.mode or "webhook") == "webhook":
            try:
                uninstalled = await driver.uninstall_webhook(
                    workspace_id=str(ctx.workspace_id), config=config,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("uninstall_webhook failed for %s: %s", row.platform, exc)

    with changes_to(db, "channel_connections", id=channel_id):
        db.execute(
            text("DELETE FROM channel_connections WHERE id = :id"),
            {"id": channel_id},
        )
    if is_shared_app(config):  # PRD-314: recorded in the transaction that removes the row
        record_disconnect(db, ctx.workspace_id, resolve_user_pk(db, ctx), channel_id, revoked=bool(uninstalled))
    db.commit()
    readiness.forget(ctx.workspace_id)
    await apply_polling_change(channel_id)

    logger.info("Deleted channel connection %s", channel_id)
    if not is_shared_app(config):
        return {"status": "deleted"}
    return {"status": "deleted", "notice": disconnect_notice(config, revoked=bool(uninstalled))}


# ---------------------------------------------------------------------------
# Driver introspection — dashboard reads this to render the connect form.
# ---------------------------------------------------------------------------

@router.get("/platforms")
def list_supported_platforms(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    """Return every registered driver with the config fields the connect
    form needs to collect and the connectivity modes it supports, and
    whether the caller's workspace has a connected channel on it
    (``connected``, PRD-293 US-209). This is the one list of platforms a
    channel can be connected to: connect validates against the same drivers.
    A plain ``def``: it reads the database and awaits nothing."""
    connected = connected_platforms(db, ctx.workspace_id, status_reader())
    out: List[Dict[str, Any]] = []
    for platform in list_platforms():
        try:
            driver = get_driver(platform)()
        except UnknownPlatform:
            continue
        out.append({
            "platform": platform,
            "display_name": driver.display_name or platform.title(),
            "modes": [m.value for m in driver.supported_modes],
            "default_mode": driver.default_mode().value,
            "required_config": [
                {"key": k, "label": label, "placeholder": placeholder}
                for k, label, placeholder in driver.required_config
            ],
            "optional_config": [
                {"key": k, "label": label, "placeholder": placeholder}
                for k, label, placeholder in driver.optional_config
            ],
            "connected": platform in connected,
            # PRD-314: "Add to Slack" is offered when this install has the shared app's three settings.
            "one_click": platform == "slack" and slack_app_configured(),
        })
    return out


@router.post("/{channel_id}/test", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def test_channel(
    channel_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Re-verify a channel via its driver.

    Updates ``last_test_*`` / ``last_verified`` / ``last_error`` so the
    dashboard reflects the most recent outcome without a page reload.
    Never starts a stopped channel or stops a running bot
    (``_save_verify_outcome``) — see ``/start`` and ``/stop``.
    """
    row = db.execute(
        text("SELECT platform, config FROM channel_connections WHERE id = :id AND workspace_id = :ws_id"),
        {"id": channel_id, "ws_id": str(ctx.workspace_id)},
    ).fetchone()
    if not row:
        raise HTTPException(404, "Channel connection not found")

    try:
        driver = get_driver(row.platform)()
    except UnknownPlatform:
        return {"status": "error", "detail": f"No driver for platform {row.platform!r}"}

    config = row.config or {}
    if isinstance(config, str):
        try:
            config = _json.loads(config)
        except Exception:
            config = {}
    try:
        verify_result = await driver.verify(workspace_id=str(ctx.workspace_id), config=config)
    except Exception as exc:  # noqa: BLE001
        logger.exception("test_channel: driver.verify raised for %s", row.platform)
        verify_result = VerifyResult(ok=False, error=f"driver raised: {exc}")

    _save_verify_outcome(db, channel_id, verify_result, tested=True)
    readiness.forget(ctx.workspace_id)
    return _verify_result_dict(verify_result, config)


@router.post("/{channel_id}/start", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def start_channel(
    channel_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Mark this channel connection active. The worker that owns channel
    polling starts a polling-mode adapter: at once when this request reached
    it, else within one reconcile interval (``channels.polling``)."""
    row = db.execute(
        text("SELECT id, config FROM channel_connections WHERE id = :id AND workspace_id = :ws_id"),
        {"id": channel_id, "ws_id": str(ctx.workspace_id)},
    ).fetchone()

    if not row:
        raise HTTPException(404, "Channel connection not found")
    if waits_for_add_to_slack(getattr(row, "config", None)):  # PRD-314
        raise HTTPException(409, NOT_CONNECTED)

    try:
        with changes_to(db, "channel_connections", id=channel_id):
            db.execute(
                text("UPDATE channel_connections SET status = 'active', updated_at = NOW() WHERE id = :id"),
                {"id": channel_id},
            )
        db.commit()
    except Exception as e:
        logger.exception("Failed to start channel %s", channel_id)
        raise HTTPException(500, "Internal server error") from e

    readiness.forget(ctx.workspace_id)
    await apply_polling_change(channel_id)
    return {"status": "started"}


@router.post("/{channel_id}/stop", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def stop_channel(
    channel_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Mark this channel connection inactive. The worker that owns channel
    polling stops its adapter: at once when this request reached it, else
    within one reconcile interval (``channels.polling``)."""
    row = db.execute(
        text("SELECT id FROM channel_connections WHERE id = :id AND workspace_id = :ws_id"),
        {"id": channel_id, "ws_id": str(ctx.workspace_id)},
    ).fetchone()

    if not row:
        raise HTTPException(404, "Channel connection not found")

    try:
        with changes_to(db, "channel_connections", id=channel_id):
            db.execute(
                text("UPDATE channel_connections SET status = 'inactive', updated_at = NOW() WHERE id = :id"),
                {"id": channel_id},
            )
        db.commit()
    except Exception as e:
        logger.exception("Failed to stop channel %s", channel_id)
        raise HTTPException(500, "Internal server error") from e

    readiness.forget(ctx.workspace_id)
    await apply_polling_change(channel_id)
    return {"status": "stopped"}


# ── Channel Analytics ──────────────────────────────────────────────

CHANNEL_STATS_UNREAD = "The channel message counts could not be read just now. Try again later."

@router.get("/analytics")
def get_channel_analytics(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Return channel message stats for analytics dashboard (US-026): ``services.channel_stats``."""
    from services.channel_stats import messages_by_platform, messages_today_by_source

    try:
        return {
            "today_by_source": messages_today_by_source(db, ctx.workspace_id),
            "channels": messages_by_platform(db, ctx.workspace_id),
        }
    except Exception as exc:  # noqa: BLE001 — logged; a failed count is an error, never zero messages
        logger.exception("Failed to get channel analytics")
        raise HTTPException(500, CHANNEL_STATS_UNREAD) from exc
