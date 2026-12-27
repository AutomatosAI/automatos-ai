"""Connect an app (or named alias/scope tier) to a workspace (PRD-286 R3-R5 + Track D · IDEA-069).

``POST /api/composio/connect/{app_name}`` and Auto's ``platform_connect_app`` call
``connect_workspace_app``:

- Supports multiple accounts per ``(workspace, app)`` keyed by ``alias`` (default ``"default"``)
  with ``scope_tier`` (``read_only`` | ``write_approved`` | ``standard``), ``inheritable``,
  and ``is_default``.
- For ``read_only`` / ``write_approved`` tiers, programmatically provisions or reuses a
  dedicated Composio v3 Auth Config with the tier's curated OAuth scopes.
- ``disconnect_workspace_app`` with an explicit ``alias`` disconnects ONLY that alias's
  Composio account (preserving sibling aliases and keeping triggers if another alias is active).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

from fastapi import HTTPException
from sqlalchemy.orm import Session

from api.composio_connection_state import connected_at_composio, record_first_integration_if_first
from config import config
from core.composio.app_triggers import switch_off_after_disconnect
from core.composio.client import ComposioClient, composio_available, composio_unavailable_reason, get_composio_client
from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import DISCONNECTED, activate_no_sign_in
from core.composio.scope_tiers import (
    DEFAULT_ALIAS,
    SCOPE_TIER_STANDARD,
    ScopedAuthConfigError,
    default_inheritable_for,
    ensure_scoped_auth_config,
    normalize_alias,
    normalize_scope_tier,
    validate_default_for_tier,
)

logger = logging.getLogger(__name__)

DEFAULT_FRONTEND_URL = "http://localhost:3000"
NOT_CONNECTED = "{app} is not connected to this workspace, so nothing was disconnected."


def _answer(
    app: str,
    redirect_url: str = "",
    auth_config_id: Optional[str] = None,
    auth_scheme: Optional[str] = None,
    *,
    alias: str = DEFAULT_ALIAS,
    scope_tier: str = SCOPE_TIER_STANDARD,
) -> Dict[str, Any]:
    return {
        "redirect_url": redirect_url,
        "app_name": app,
        "alias": alias,
        "scope_tier": scope_tier,
        "auth_config_id": auth_config_id,
        "auth_scheme": auth_scheme,
    }


def _could_not_start(app: str) -> HTTPException:
    return HTTPException(status_code=503, detail=f"Could not start connecting {app}. Please try again.")


def _parse_choice(choice: Optional[Any]) -> Tuple[str, str, Optional[bool], Optional[bool], Optional[List[str]]]:
    raw_tier = getattr(choice, "scope_tier", None)
    raw_alias = getattr(choice, "alias", None)
    inheritable = getattr(choice, "inheritable", None)
    is_default = getattr(choice, "is_default", None)
    try:
        tier = normalize_scope_tier(raw_tier)
        alias = normalize_alias(raw_alias, scope_tier=tier if raw_alias is None and raw_tier is not None else None)
        default_inheritable_for(tier, inheritable)
        validate_default_for_tier(tier, is_default)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    raw_scopes = getattr(choice, "custom_scopes", None)
    custom_scopes = [str(s).strip() for s in raw_scopes if str(s).strip()] if isinstance(raw_scopes, list) else None
    return alias, tier, inheritable, is_default, custom_scopes


def _activate_no_auth_app(
    entity_manager: EntityManager,
    entity: Dict[str, Any],
    app: str,
    workspace_id: Any,
    *,
    alias: str,
    scope_tier: str,
    inheritable: Optional[bool] = None,
    is_default: Optional[bool] = None,
) -> Dict[str, Any]:
    if alias != DEFAULT_ALIAS or scope_tier != SCOPE_TIER_STANDARD or inheritable is not None or is_default is not None:
        activate_no_sign_in(
            entity_manager, entity["id"], app,
            alias=alias, scope_tier=scope_tier, inheritable=inheritable, is_default=is_default,
        )
    else:
        activate_no_sign_in(entity_manager, entity["id"], app)
    logger.info("[CONNECT] %s (%s) is NO_AUTH: activated immediately", app, alias)
    record_first_integration_if_first(entity_manager, workspace_id)
    return _answer(app, alias=alias, scope_tier=scope_tier)


def _sticky_auth_choice(
    choice: Optional[Any],
    client: ComposioClient,
    entity_manager: EntityManager,
    entity_id: Any,
    app: str,
    *,
    alias: str,
    scope_tier: str,
    custom_scopes: Optional[List[str]],
) -> Tuple[Optional[str], Optional[str], List[str]]:
    explicit_scheme = getattr(choice, "auth_scheme", None)
    explicit_id = getattr(choice, "auth_config_id", None)
    if (explicit_scheme or explicit_id) and (scope_tier != SCOPE_TIER_STANDARD or custom_scopes):
        raise HTTPException(
            status_code=422,
            detail="Cannot combine explicit auth_config_id/auth_scheme with scope_tier or custom_scopes.",
        )
    if explicit_scheme or explicit_id:
        return explicit_scheme, explicit_id, []
    if scope_tier != SCOPE_TIER_STANDARD or custom_scopes:
        try:
            scoped_id, scopes = ensure_scoped_auth_config(client, app, scope_tier, custom_scopes=custom_scopes)
        except ScopedAuthConfigError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return None, scoped_id, scopes
    existing = entity_manager.get_connection_by_alias(entity_id, app, alias=alias) if hasattr(entity_manager, "get_connection_by_alias") else None
    if existing and existing.get("scope_tier") == "write_approved" and scope_tier != "write_approved":
        raise HTTPException(
            status_code=422,
            detail=f"Cannot downgrade existing write_approved alias '{alias}' in-place; disconnect it first or choose a new alias.",
        )
    prior_meta = (
        entity_manager.get_connection_metadata(entity_id=entity_id, app_name=app, alias=alias)
        if alias != DEFAULT_ALIAS
        else entity_manager.get_connection_metadata(entity_id=entity_id, app_name=app)
    ) or {}
    return prior_meta.get("auth_scheme") or None, prior_meta.get("auth_config_id") or None, []


def _callback_url_for(choice: Optional[Any], app: str, alias: str) -> str:
    explicit = getattr(choice, "callback_url", None)
    if explicit:
        return explicit
    base = f"{config.FRONTEND_URL or DEFAULT_FRONTEND_URL}/tools/callback"
    qs = {"connected": app}
    if alias != DEFAULT_ALIAS:
        qs["alias"] = alias
    return f"{base}?{urlencode(qs)}"


def _start_sign_in(
    client: ComposioClient,
    entity_manager: EntityManager,
    entity: Dict[str, Any],
    app: str,
    choice: Optional[Any],
    *,
    alias: str = DEFAULT_ALIAS,
    scope_tier: str = SCOPE_TIER_STANDARD,
    inheritable: Optional[bool] = None,
    is_default: Optional[bool] = None,
    custom_scopes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    callback_url = _callback_url_for(choice, app, alias)
    explicit_scheme, explicit_id, scopes = _sticky_auth_choice(
        choice, client, entity_manager, entity["id"], app,
        alias=alias, scope_tier=scope_tier, custom_scopes=custom_scopes,
    )
    try:
        link = client.initiate_connection(
            entity_id=entity["composio_entity_id"], app=app, callback_url=callback_url,
            auth_config_id=explicit_id, auth_scheme=explicit_scheme,
        )
    except Exception as exc:
        logger.exception("[CONNECT] Could not start the sign-in for %s (%s)", app, alias)
        raise _could_not_start(app) from exc
    if not (link or {}).get("redirect_url"):
        logger.error("[CONNECT] Composio answered no sign-in link for %s (%s)", app, alias)
        raise _could_not_start(app)
    metadata = {"auth_config_id": link.get("auth_config_id"), "auth_scheme": link.get("auth_scheme")}
    if alias != DEFAULT_ALIAS or scope_tier != SCOPE_TIER_STANDARD or inheritable is not None or is_default is not None or scopes:
        entity_manager.start_sign_in(
            entity["id"], app, metadata,
            alias=alias, scope_tier=scope_tier, inheritable=inheritable, is_default=is_default, granted_scopes=scopes,
        )
    else:
        entity_manager.start_sign_in(entity["id"], app, metadata)
    return _answer(
        app, link["redirect_url"], link.get("auth_config_id"), link.get("auth_scheme"),
        alias=alias, scope_tier=scope_tier,
    )


def connect_workspace_app(db: Session, workspace_id: Any, app_name: str, choice: Optional[Any] = None) -> Dict[str, Any]:
    """Connect the app (or named alias/scope tier) for the workspace."""
    if not composio_available():
        raise HTTPException(status_code=400, detail=composio_unavailable_reason())
    app = app_name.upper()
    alias, scope_tier, inheritable, is_default, custom_scopes = _parse_choice(choice)
    client = get_composio_client()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_or_create_entity(workspace_id)
    if client.is_no_auth_app(app_name):
        return _activate_no_auth_app(
            entity_manager, entity, app, workspace_id,
            alias=alias, scope_tier=scope_tier, inheritable=inheritable, is_default=is_default,
        )
    # Only reuse an already-live default account when doing a default standard connect without force_reauth.
    force_reauth = bool(getattr(choice, "force_reauth", False))
    if not force_reauth and alias == DEFAULT_ALIAS and scope_tier == SCOPE_TIER_STANDARD and not custom_scopes:
        try:
            connected = connected_at_composio(entity_manager, client, entity, app, workspace_id)
        except Exception as exc:
            logger.exception("[CONNECT] Could not read %s's account at Composio", app)
            raise _could_not_start(app) from exc
        if connected:
            if (inheritable is not None or is_default is not None) and hasattr(entity_manager, "update_connection_policy"):
                entity_manager.update_connection_policy(
                    entity["id"], app, DEFAULT_ALIAS, inheritable=inheritable, is_default=is_default,
                )
            logger.info("[CONNECT] %s is connected at Composio; no sign-in", app)
            return _answer(app, alias=alias, scope_tier=scope_tier)
    if alias == DEFAULT_ALIAS and scope_tier == SCOPE_TIER_STANDARD and inheritable is None and is_default is None and not custom_scopes:
        return _start_sign_in(client, entity_manager, entity, app, choice)
    return _start_sign_in(
        client, entity_manager, entity, app, choice,
        alias=alias, scope_tier=scope_tier, inheritable=inheritable, is_default=is_default, custom_scopes=custom_scopes,
    )


def holds_app(entity_manager: EntityManager, entity: Dict[str, Any], app: str, *, alias: Optional[str] = None) -> bool:
    """True when the workspace holds a non-disconnected row for ``app`` (and optional ``alias``)."""
    rows = [row for row in entity_manager.get_entity_connections(entity["id"]) if row["app_name"] == app]
    if alias is not None:
        target = alias.strip().lower()
        rows = [row for row in rows if (row.get("alias") or DEFAULT_ALIAS).lower() == target]
    return any(row["status"] != DISCONNECTED for row in rows)


def _nothing_to_disconnect(app: str) -> HTTPException:
    return HTTPException(status_code=404, detail=NOT_CONNECTED.format(app=app))


def _disconnect_single_alias(
    db: Session,
    entity_manager: EntityManager,
    entity: Dict[str, Any],
    app: str,
    alias: str,
    client: Any,
) -> Dict[str, Any]:
    row = entity_manager.get_connection_by_alias(entity["id"], app, alias=alias)
    if row is None or row.get("status") == DISCONNECTED:
        raise _nothing_to_disconnect(f"{app} ({alias})")
    removed = 0
    cid = row.get("connection_id")
    if cid:
        sibling_uses_cid = any(
            c.get("alias") != alias and c.get("status") != DISCONNECTED and c.get("connection_id") == cid
            for c in entity_manager.list_app_connections(entity["id"], app)
        )
        if not sibling_uses_cid:
            try:
                removed = client.disconnect_account(entity["composio_entity_id"], app, cid)
            except TypeError:
                removed = client.disconnect_account(cid)
            except Exception as exc:
                logger.exception("[DISCONNECT] Composio could not remove account for %s (%s)", app, alias)
                raise HTTPException(
                    status_code=503, detail=f"{app} ({alias}) was not disconnected. Please try again.",
                ) from exc
    entity_manager.update_connection_status(
        entity_id=entity["id"], app_name=app, status=DISCONNECTED, alias=alias, connection_id=None,
    )
    if not holds_app(entity_manager, entity, app):
        switch_off_after_disconnect(db, client, entity["id"], app)
    return {
        "status": "disconnected", "app_name": app, "alias": alias,
        "accounts_removed": removed, "was_connected": True,
    }


def disconnect_workspace_app(
    db: Session, workspace_id: Any, app_name: str, client: Any, *, alias: Optional[str] = None,
) -> Dict[str, Any]:
    """Disconnect ``app_name`` (all accounts if ``alias`` is None, or only ``alias`` when specified)."""
    app = app_name.upper()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(workspace_id)
    if not entity:
        raise _nothing_to_disconnect(app)
    if alias is not None:
        try:
            clean_alias = normalize_alias(alias)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _disconnect_single_alias(db, entity_manager, entity, app, clean_alias, client)
    was_connected = holds_app(entity_manager, entity, app)
    try:
        removed = client.disconnect_app(entity["composio_entity_id"], app)
    except Exception as exc:
        logger.exception("[DISCONNECT] Composio could not remove the accounts for %s", app)
        raise HTTPException(status_code=503, detail=f"{app} was not disconnected. Please try again.") from exc
    if not was_connected and not removed:
        logger.info("[DISCONNECT] %s was not connected; nothing to disconnect", app)
        raise _nothing_to_disconnect(app)
    entity_manager.update_connection_status(
        entity_id=entity["id"], app_name=app, status=DISCONNECTED, connection_id=None, all_aliases=True,
    )
    switch_off_after_disconnect(db, client, entity["id"], app)
    logger.info("[DISCONNECT] %s disconnected (%d Composio account(s) removed)", app, removed)
    return {"status": "disconnected", "app_name": app, "accounts_removed": removed, "was_connected": was_connected}
