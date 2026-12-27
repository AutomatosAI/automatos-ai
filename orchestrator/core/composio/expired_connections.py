"""PRD-286 Wave 5 (§4.7): a connection that died at the provider becomes ``expired``, in one place.

A sign-in can end without anyone pressing Disconnect: the provider revokes the grant, a refresh
token expires, a password changes. Three detectors notice it (Composio's expiry event, an agent's
call that fails for want of a usable account, the daily check), and each ends in ``mark_expired``:

0. A row that could not have expired is never marked, and Composio is not asked: a row that is not
   ``active``, one with no account id (no account whose sign-in could end), or an app the catalogue
   says needs no sign-in (``needs_no_sign_in``, as the install cascade decides it: such an app is
   ``active`` with no account at Composio at all, so "no live account" means nothing for it).
1. Composio is asked first whether the workspace still holds a live account for the app, the way
   Connect asks (``live_account``: the stored auth config, then every account of the toolkit). A
   live account means nothing changes: one odd error never ends a working connection. When
   Composio cannot be reached (or is not configured), nothing changes either.
2. Otherwise the row changes with one conditional UPDATE that matches only an ``active`` row
   (``EntityManager.mark_expired``), so two detectors noticing at once make one change.
3. Only the call that changed the row tells the owner (``expiry_notice``, decision D5), after the
   change is committed; a failure to tell is logged there and never undoes the status.

Nothing else writes ``expired``. An expired row is not connected (every listing lists ``active``
only, R7); Connect on it signs in again and the usual settle makes it ``active``; Disconnect on it
sets ``disconnected``; the start-up settle reads only ``pending`` rows and leaves it alone.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Iterable, Optional, Set

from sqlalchemy import func

from core.composio.auth_config_lookup import every_toolkit_account
from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import COMPOSIO_CONNECTED, CONNECTED, app_attempts, live_account, needs_no_sign_in

logger = logging.getLogger(__name__)

Notify = Callable[[Any, str], None]


def _stored_auth_config_id(
    manager: EntityManager, entity_id: Any, app: str, *, alias: Optional[str] = None,
) -> Optional[str]:
    """The auth config the connect flow stored for the app/alias."""
    meta = (
        manager.get_connection_metadata(entity_id, app, alias=alias)
        if alias is not None
        else manager.get_connection_metadata(entity_id, app)
    ) or {}
    return meta.get("auth_config_id") or None


def no_sign_in_apps(db: Any, apps: Iterable[str]) -> Set[str]:
    """Of ``apps`` (upper-case), those the catalogue says need no sign-in (``needs_no_sign_in`` on
    the cached ``auth_schemes``): one query. Such an app is never marked expired."""
    from core.models.composio_cache import ComposioAppCache

    wanted = sorted({(app or "").upper() for app in apps if app})
    if not wanted:
        return set()
    rows = (
        db.query(ComposioAppCache.app_name, ComposioAppCache.auth_schemes)
        .filter(func.upper(ComposioAppCache.app_name).in_(wanted))
        .all()
    )
    return {row.app_name.upper() for row in rows if needs_no_sign_in(row.auth_schemes)}


def _matching_row(
    manager: EntityManager, entity: Dict[str, Any], app: str,
    *, alias: Optional[str] = None, connection_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    rows = [c for c in manager.get_entity_connections(str(entity["id"])) if c.get("app_name") == app]
    if connection_id is not None:
        by_cid = next((c for c in rows if c.get("connection_id") == connection_id), None)
        if by_cid is not None:
            return by_cid
    if alias is not None:
        target = alias.strip().lower()
        return next((c for c in rows if (c.get("alias") or "default").strip().lower() == target), None)
    return rows[0] if rows else None


def _could_expire(
    manager: EntityManager, db: Any, entity: Dict[str, Any], app: str,
    *, alias: Optional[str] = None, connection_id: Optional[str] = None,
) -> bool:
    """Whether the targeted row is ``active``, holds an account id, and needs sign-in."""
    row = _matching_row(manager, entity, app, alias=alias, connection_id=connection_id)
    if row is None or (row.get("status") or "").lower() != CONNECTED or not row.get("connection_id"):
        return False
    return app not in no_sign_in_apps(db, [app])


def _claimed_sibling_ids(
    manager: EntityManager, entity: Dict[str, Any], app: str, *, alias: Optional[str], connection_id: Optional[str],
) -> Set[str]:
    """Composio account IDs actively bound to OTHER aliases of ``(entity, app)``."""
    target_alias = (alias or "default").strip().lower()
    rows = [c for c in manager.get_entity_connections(str(entity["id"])) if c.get("app_name") == app]
    return {
        str(c["connection_id"])
        for c in rows
        if (c.get("status") or "").lower() == CONNECTED
        and c.get("connection_id")
        and str(c["connection_id"]) != str(connection_id or "")
        and (c.get("alias") or "default").strip().lower() != target_alias
    }


def _specific_account_active(
    client: Any, composio_entity_id: str, app: str, auth_config_id: Optional[str], connection_id: str,
) -> bool:
    for acc in app_attempts(client, composio_entity_id, app, auth_config_id):
        if getattr(acc, "id", None) == connection_id:
            return str(getattr(acc, "status", "") or "").upper() == COMPOSIO_CONNECTED
    for acc in every_toolkit_account(client.composio, composio_entity_id, app):
        if getattr(acc, "id", None) == connection_id:
            return str(getattr(acc, "status", "") or "").upper() == COMPOSIO_CONNECTED
    return False


def _unclaimed_live_account_exists(
    client: Any, composio_entity_id: str, app: str, auth_config_id: Optional[str], claimed_siblings: Set[str],
) -> bool:
    for acc in app_attempts(client, composio_entity_id, app, auth_config_id):
        if str(getattr(acc, "status", "") or "").upper() == COMPOSIO_CONNECTED and getattr(acc, "id", None) not in claimed_siblings:
            return True
    for acc in every_toolkit_account(client.composio, composio_entity_id, app):
        if str(getattr(acc, "status", "") or "").upper() == COMPOSIO_CONNECTED and getattr(acc, "id", None) not in claimed_siblings:
            return True
    return False


def _still_live(
    manager: EntityManager, client: Any, entity: Dict[str, Any], app: str,
    *, alias: Optional[str] = None, connection_id: Optional[str] = None,
) -> Optional[bool]:
    """Whether Composio still holds an ACTIVE account for this app/alias; None when unknown."""
    if client is None or getattr(client, "composio", None) is None:
        logger.info("[EXPIRED] Composio is not configured: %s is left as it is", app)
        return None
    try:
        auth_config_id = _stored_auth_config_id(manager, entity["id"], app, alias=alias)
        claimed = _claimed_sibling_ids(manager, entity, app, alias=alias, connection_id=connection_id)
        is_named = bool(alias and alias.strip().lower() != "default")
        if connection_id and (claimed or is_named):
            return _specific_account_active(client, entity["composio_entity_id"], app, auth_config_id, connection_id)
        if claimed:
            return _unclaimed_live_account_exists(
                client, entity["composio_entity_id"], app, auth_config_id, claimed,
            )
        return live_account(client, entity["composio_entity_id"], app, auth_config_id) is not None
    except Exception:
        logger.exception("[EXPIRED] Could not ask Composio about %s: the row is left as it is", app)
        return None


def _default_notify(workspace_id: Any, app: str) -> None:
    from core.composio.expiry_notice import notify_expired

    notify_expired(workspace_id, app)


def mark_expired(
    db: Any, client: Any, entity: Dict[str, Any], app_name: str,
    notify: Optional[Notify] = None,
    *,
    alias: Optional[str] = None,
    connection_id: Optional[str] = None,
) -> bool:
    """Mark the workspace's ``active`` row for the app/alias ``expired`` when Composio holds no
    live account for it, and say whether THIS call changed the row."""
    app = (app_name or "").upper().strip()
    manager = EntityManager(db)
    if not app:
        return False
    row = _matching_row(manager, entity, app, alias=alias, connection_id=connection_id)
    if row is None or (row.get("status") or "").lower() != CONNECTED or not row.get("connection_id"):
        return False
    if app in no_sign_in_apps(db, [app]):
        return False
    target_alias = alias if alias is not None else (row.get("alias") or None)
    target_cid = connection_id if connection_id is not None else (row.get("connection_id") or None)
    if _still_live(manager, client, entity, app, alias=target_alias, connection_id=target_cid) is not False:
        return False
    if target_alias is not None or target_cid is not None:
        try:
            changed = manager.mark_expired(entity["id"], app, alias=target_alias, connection_id=target_cid)
        except TypeError:
            changed = manager.mark_expired(entity["id"], app)
    else:
        changed = manager.mark_expired(entity["id"], app)
    if changed:
        logger.info("[EXPIRED] %s (%s) sign-in ended at the provider: the row is expired", app, target_alias or "default")
        (notify or _default_notify)(entity.get("workspace_id"), app)
    return changed


__all__ = ["mark_expired", "no_sign_in_apps"]
