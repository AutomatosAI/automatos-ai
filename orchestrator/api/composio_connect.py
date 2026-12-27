"""Connect an app to a workspace (PRD-286 R3, R4), and disconnect it (R5): the one path each takes.

``POST /api/composio/connect/{app_name}`` and Auto's ``platform_connect_app`` call ``connect_workspace_app``:

- Composio not configured: 400 with the same reason ``/sync`` gives.
- An app that needs no sign-in is active at once.
- An app Composio holds a live account for needs no sign-in, whatever the row says: an
  empty ``redirect_url``. An active row is left alone (Connect never downgrades); a row
  that missed its callback, or no row, becomes connected, its effects fired once.
- Otherwise a Composio hosted sign-in link is made and the row is left ``pending`` with
  no account id, in one write. A Connect that cannot start (Composio failed, or answered
  no sign-in link) writes nothing and answers 503 naming the app; the detail goes to the log.

``DELETE /api/composio/connections/{app_name}`` and Auto's ``platform_disconnect_app`` call
``disconnect_workspace_app`` (PRD-286 Wave 4 moved it here from the route). It says what it did, and
an app that was not connected is a 404 in plain words, never "disconnected".
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from fastapi import HTTPException
from sqlalchemy.orm import Session

from api.composio_connection_state import connected_at_composio, record_first_integration_if_first
from config import config
from core.composio.client import ComposioClient, composio_available, composio_unavailable_reason, get_composio_client
from core.composio.entity_manager import EntityManager
from core.composio.app_triggers import switch_off_after_disconnect
from core.composio.pending_connections import DISCONNECTED, activate_no_sign_in

logger = logging.getLogger(__name__)

DEFAULT_FRONTEND_URL = "http://localhost:3000"  # the sign-in window's callback page when FRONTEND_URL is unset
NOT_CONNECTED = "{app} is not connected to this workspace, so nothing was disconnected."


def _answer(app: str, redirect_url: str = "", auth_config_id: Optional[str] = None,
            auth_scheme: Optional[str] = None) -> Dict[str, Any]:
    """What both routes answer; an empty ``redirect_url`` means connected, no sign-in."""
    return {"redirect_url": redirect_url, "app_name": app, "auth_config_id": auth_config_id, "auth_scheme": auth_scheme}


def _could_not_start(app: str) -> HTTPException:
    """Connect could not start: the answer names the app, the detail is in the log (PRD-286 R4)."""
    return HTTPException(status_code=503, detail=f"Could not start connecting {app}. Please try again.")


def _activate_no_auth_app(entity_manager: EntityManager, entity: Dict[str, Any], app: str, workspace_id: Any) -> Dict[str, Any]:
    """A NO_AUTH app (e.g. composio_search) needs no sign-in: it is active at once."""
    activate_no_sign_in(entity_manager, entity["id"], app)
    logger.info("[CONNECT] %s is NO_AUTH: activated immediately", app)
    record_first_integration_if_first(entity_manager, workspace_id)
    return _answer(app)


def _sticky_auth_choice(choice: Optional[Any], entity_manager: EntityManager, entity_id: Any, app: str) -> Tuple[Optional[str], Optional[str]]:
    """The (auth_scheme, auth_config_id) to connect with: the caller's, else the ones a
    prior connect stored for this app, so a reconnect sticks to the scheme that worked."""
    explicit_scheme = getattr(choice, "auth_scheme", None)
    explicit_id = getattr(choice, "auth_config_id", None)
    if explicit_scheme or explicit_id:
        return explicit_scheme, explicit_id
    prior_meta = entity_manager.get_connection_metadata(entity_id=entity_id, app_name=app) or {}
    return prior_meta.get("auth_scheme") or None, prior_meta.get("auth_config_id") or None


def _start_sign_in(client: ComposioClient, entity_manager: EntityManager, entity: Dict[str, Any], app: str, choice: Optional[Any]) -> Dict[str, Any]:
    """Make a Composio hosted sign-in link and leave the row ``pending`` with the chosen auth
    config pinned, so a reconnect reuses it. Nothing is written when no link is made, or when
    Composio answers one without a sign-in address: an empty one would read as connected."""
    callback_url = getattr(choice, "callback_url", None) or f"{config.FRONTEND_URL or DEFAULT_FRONTEND_URL}/tools/callback?connected={app}"
    explicit_scheme, explicit_id = _sticky_auth_choice(choice, entity_manager, entity["id"], app)
    try:
        link = client.initiate_connection(
            entity_id=entity["composio_entity_id"], app=app, callback_url=callback_url,
            auth_config_id=explicit_id, auth_scheme=explicit_scheme,
        )
    except Exception as exc:
        logger.exception("[CONNECT] Could not start the sign-in for %s", app)
        raise _could_not_start(app) from exc
    if not (link or {}).get("redirect_url"):
        logger.error("[CONNECT] Composio answered no sign-in link for %s", app)
        raise _could_not_start(app)
    metadata = {"auth_config_id": link.get("auth_config_id"), "auth_scheme": link.get("auth_scheme")}
    entity_manager.start_sign_in(entity["id"], app, metadata)
    return _answer(app, link["redirect_url"], link.get("auth_config_id"), link.get("auth_scheme"))


def connect_workspace_app(db: Session, workspace_id: Any, app_name: str, choice: Optional[Any] = None) -> Dict[str, Any]:
    """Connect the app for the workspace; answers ``{"redirect_url", "app_name",
    "auth_config_id", "auth_scheme"}``. ``choice`` is the request body when there is one
    (``callback_url``, ``auth_scheme``, ``auth_config_id``, each optional)."""
    if not composio_available():
        raise HTTPException(status_code=400, detail=composio_unavailable_reason())
    app = app_name.upper()
    client = get_composio_client()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_or_create_entity(workspace_id)
    if client.is_no_auth_app(app_name):
        return _activate_no_auth_app(entity_manager, entity, app, workspace_id)
    if not getattr(choice, "force_reauth", False):
        try:
            connected = connected_at_composio(entity_manager, client, entity, app, workspace_id)
        except Exception as exc:
            logger.exception("[CONNECT] Could not read %s's account at Composio", app)
            raise _could_not_start(app) from exc
        if connected:
            logger.info("[CONNECT] %s is connected at Composio; no sign-in", app)
            return _answer(app)
    return _start_sign_in(client, entity_manager, entity, app, choice)


def holds_app(entity_manager: EntityManager, entity: Dict[str, Any], app: str) -> bool:
    """True when the workspace has a row for the app that is not ``disconnected``: a connected
    row, one waiting on a sign-in (``pending``) or one whose sign-in expired (``expired``, PRD-286
    Wave 5: Disconnect still removes its accounts). ``app`` is upper-case, as the rows hold it."""
    return any(row["app_name"] == app and row["status"] != DISCONNECTED
               for row in entity_manager.get_entity_connections(entity["id"]))


def _nothing_to_disconnect(app: str) -> HTTPException:
    """The app was not connected and Composio held no account: nothing was changed (PRD-286 W4)."""
    return HTTPException(status_code=404, detail=NOT_CONNECTED.format(app=app))


def disconnect_workspace_app(db: Session, workspace_id: Any, app_name: str, client: Any) -> Dict[str, Any]:
    """Disconnect the app for the workspace (PRD-286 R5): every account the workspace holds for it
    is removed at Composio, then the row is set ``disconnected`` with no account id (never deleted:
    R6), then its trigger subscriptions are switched off (best effort: the accounts are gone
    already). Answers ``{"status": "disconnected", "app_name", "accounts_removed", "was_connected"}``:
    what it did, the accounts Composio removed and whether the workspace held the app (the route
    answers only the first two). When the workspace held no row for the app and Composio held no
    account, nothing was connected: a 404 in plain words, nothing written and nothing switched off.
    When Composio cannot remove the accounts nothing changes and it is a 503 naming the app, the
    detail in the log. Agent assignments, action switches and cloud sync records are untouched.
    ``client`` is the Composio client the caller holds."""
    app = app_name.upper()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(workspace_id)
    if not entity:
        raise _nothing_to_disconnect(app)
    was_connected = holds_app(entity_manager, entity, app)
    try:
        removed = client.disconnect_app(entity["composio_entity_id"], app)
    except Exception as exc:
        logger.exception("[DISCONNECT] Composio could not remove the accounts for %s", app)
        raise HTTPException(status_code=503, detail=f"{app} was not disconnected. Please try again.") from exc
    if not was_connected and not removed:
        logger.info("[DISCONNECT] %s was not connected; nothing to disconnect", app)
        raise _nothing_to_disconnect(app)
    entity_manager.update_connection_status(entity_id=entity["id"], app_name=app, status=DISCONNECTED, connection_id=None)
    switch_off_after_disconnect(db, client, entity["id"], app)
    logger.info("[DISCONNECT] %s disconnected (%d Composio account(s) removed)", app, removed)
    return {"status": "disconnected", "app_name": app, "accounts_removed": removed, "was_connected": was_connected}
