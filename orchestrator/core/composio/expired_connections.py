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

from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import CONNECTED, live_account, needs_no_sign_in

logger = logging.getLogger(__name__)

Notify = Callable[[Any, str], None]


def _stored_auth_config_id(manager: EntityManager, entity_id: Any, app: str) -> Optional[str]:
    """The auth config the connect flow stored for the app: the exact key for the lookup, which
    falls back to every account of the toolkit when there is none."""
    return (manager.get_connection_metadata(entity_id, app) or {}).get("auth_config_id") or None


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


def _could_expire(manager: EntityManager, db: Any, entity: Dict[str, Any], app: str) -> bool:
    """Whether the workspace's row for the app is one whose sign-in could end: ``active``, holding
    an account id, for an app that needs a sign-in. Read from the database only."""
    row = next((c for c in manager.get_entity_connections(str(entity["id"])) if c.get("app_name") == app), None)
    if row is None or (row.get("status") or "").lower() != CONNECTED or not row.get("connection_id"):
        return False
    return app not in no_sign_in_apps(db, [app])


def _still_live(manager: EntityManager, client: Any, entity: Dict[str, Any], app: str) -> Optional[bool]:
    """Whether Composio still holds an ACTIVE account for the app; None when it cannot say."""
    if client is None or getattr(client, "composio", None) is None:
        logger.info("[EXPIRED] Composio is not configured: %s is left as it is", app)
        return None
    try:
        auth_config_id = _stored_auth_config_id(manager, entity["id"], app)
        return live_account(client, entity["composio_entity_id"], app, auth_config_id) is not None
    except Exception:
        logger.exception("[EXPIRED] Could not ask Composio about %s: the row is left as it is", app)
        return None


def _default_notify(workspace_id: Any, app: str) -> None:
    from core.composio.expiry_notice import notify_expired

    notify_expired(workspace_id, app)


def mark_expired(db: Any, client: Any, entity: Dict[str, Any], app_name: str,
                 notify: Optional[Notify] = None) -> bool:
    """Mark the workspace's ``active`` row for the app ``expired`` when Composio holds no live
    account for it, and say whether THIS call changed the row. ``entity`` is the workspace's
    Composio entity (``id``, ``composio_entity_id``, ``workspace_id``). In order: a row that is
    not ``active``, has no account id, or is for an app that needs no sign-in changes nothing (and
    Composio is not asked); then a live account, or a Composio that cannot answer, changes nothing;
    then the conditional UPDATE. Only the call that changed the row tells the owner (``notify``,
    after the commit). Synchronous: callers on the event loop run it in a thread."""
    app = (app_name or "").upper().strip()
    manager = EntityManager(db)
    if not app or not _could_expire(manager, db, entity, app):
        return False
    if _still_live(manager, client, entity, app) is not False:
        return False
    changed = manager.mark_expired(entity["id"], app)
    if changed:
        logger.info("[EXPIRED] %s's sign-in ended at the provider: the row is expired", app)
        (notify or _default_notify)(entity.get("workspace_id"), app)
    return changed


__all__ = ["mark_expired", "no_sign_in_apps"]
