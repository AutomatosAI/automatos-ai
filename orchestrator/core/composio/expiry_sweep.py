"""PRD-286 Wave 5 (US-503): the daily check for sign-ins that ended at the provider.

The daily Composio job (``services/composio_sync_scheduler.py``) runs ``check_expired_connections``
once its catalogue sync has succeeded. For each workspace with ``active`` connections, that workspace's Composio accounts are read
in ONE paginated listing (every toolkit, ``auth_config_lookup.every_account``), never one call per
app. Each ``active`` row whose app has no ACTIVE account there goes through the one function
(``expired_connections.mark_expired``), which asks Composio once more about that app before it
writes: a listing that missed an account never ends a working connection. So a workspace whose
apps are all live costs one call.

This is the path that covers an install that cannot receive Composio's webhook. When Composio is
not configured the check is skipped; when it cannot be reached for a workspace, nothing changes
for that workspace and the next one is checked. A failure is logged and never stops the job.
Only rows whose sign-in could end are compared with the listing: ``active``, holding an account
id, for an app the catalogue does not mark as needing no sign-in (such an app has no account at
Composio at all). The job runs after the catalogue sync has succeeded, and each workspace is
checked on its own session, opened and closed around it.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from core.composio.auth_config_lookup import account_slug, every_account
from core.composio.pending_connections import COMPOSIO_CONNECTED, CONNECTED

logger = logging.getLogger(__name__)

SKIPPED_NOT_CONFIGURED = "not_configured"
SKIPPED_UNREACHABLE = "unreachable"

SessionFactory = Callable[[], Any]
Workspace = Tuple[Dict[str, Any], List[str]]


def _workspaces_with_active_rows(db: Any) -> List[Workspace]:
    """Each workspace's entity with the distinct upper-case apps that have an ``active`` row
    holding an account id (excluding no-sign-in apps)."""
    from core.composio.expired_connections import no_sign_in_apps
    from core.models.composio import ComposioConnection, ComposioEntity

    rows = (
        db.query(
            ComposioEntity.id,
            ComposioEntity.composio_entity_id,
            ComposioEntity.workspace_id,
            ComposioConnection.app_name,
        )
        .join(ComposioConnection, ComposioConnection.entity_id == ComposioEntity.id)
        .filter(
            ComposioConnection.status == CONNECTED,
            ComposioConnection.connection_id.isnot(None),
            ComposioConnection.connection_id != "",
        )
        .order_by(ComposioEntity.id, ComposioConnection.app_name)
        .all()
    )
    no_sign_in = no_sign_in_apps(db, [app for *_, app in rows])
    found: Dict[int, Workspace] = {}
    for entity_pk, composio_id, workspace_id, app in rows:
        if not app or app.upper() in no_sign_in:
            continue
        entity = {"id": entity_pk, "composio_entity_id": composio_id, "workspace_id": workspace_id}
        app_list = found.setdefault(entity_pk, (entity, []))[1]
        if app.upper() not in app_list:
            app_list.append(app.upper())
    return list(found.values())


def _live_apps_and_ids(client: Any, composio_entity_id: str) -> Tuple[Set[str], Set[str]]:
    """Active toolkit slugs (lower-case) and active Composio account IDs in one paginated listing."""
    accounts = every_account(client.composio, composio_entity_id)
    live_slugs: Set[str] = set()
    live_ids: Set[str] = set()
    for a in accounts:
        if str(getattr(a, "status", "") or "").upper() == COMPOSIO_CONNECTED:
            live_slugs.add(account_slug(a))
            acc_id = str(getattr(a, "id", "") or "").strip()
            if acc_id:
                live_ids.add(acc_id)
    return live_slugs, live_ids


def _live_apps(client: Any, composio_entity_id: str) -> Set[str]:
    """The toolkits the entity holds an ACTIVE account for, lower-case: one paginated listing."""
    return _live_apps_and_ids(client, composio_entity_id)[0]


def _active_bindings_for_apps(db: Any, entity: Dict[str, Any], apps: List[str]) -> List[Tuple[str, str, Optional[str]]]:
    """Resolve ``(app, alias, connection_id)`` tuples for active rows matching ``apps``."""
    from core.composio.entity_manager import EntityManager

    wanted = {a.upper() for a in apps if a}
    if not wanted or db is None or entity.get("id") is None:
        return []
    try:
        rows = EntityManager(db).get_entity_connections(str(entity["id"]))
    except Exception:  # noqa: BLE001 — test stubs without DB tables fall back to app-level check
        return []
    return [
        (c["app_name"].upper(), (c.get("alias") or "default").strip().lower(), c.get("connection_id"))
        for c in rows
        if (c.get("app_name") or "").upper() in wanted
        and (c.get("status") or "").lower() == CONNECTED
        and c.get("connection_id")
    ]


def check_workspace(db: Any, client: Any, entity: Dict[str, Any], apps: List[str]) -> int:
    """Mark expired each of this workspace's active app bindings whose account is no longer ACTIVE
    at Composio (handles multi-account aliases cleanly without a sibling masking expiry)."""
    from core.composio.expired_connections import mark_expired

    if not entity.get("composio_entity_id"):
        return 0
    try:
        live_slugs, live_ids = _live_apps_and_ids(client, entity["composio_entity_id"])
    except Exception:
        logger.exception("[EXPIRED] Could not list workspace %s's Composio accounts: nothing changed",
                         entity.get("workspace_id"))
        return 0
    bindings = _active_bindings_for_apps(db, entity, apps)
    if bindings:
        changed = 0
        for app, alias, cid in bindings:
            if cid and cid in live_ids:
                continue
            if not cid and app.lower() in live_slugs:
                continue
            if mark_expired(db, client, entity, app, alias=alias, connection_id=cid):
                changed += 1
        return changed
    dead = [app for app in apps if app and app.lower() not in live_slugs]
    return sum(1 for app in dead if mark_expired(db, client, entity, app))


def _client() -> Optional[Any]:
    from core.composio.client import composio_available, get_composio_client

    return get_composio_client() if composio_available() else None


def _default_session_factory() -> SessionFactory:
    from core.database.database import SessionLocal

    return SessionLocal


def _checked(sessions: SessionFactory, client: Any, entity: Dict[str, Any], apps: List[str]) -> int:
    """One workspace's check on its own session, closed after; a failure is logged, the session
    rolled back, and the job goes on."""
    try:
        db = sessions()
    except Exception:
        logger.exception("[EXPIRED] No session to check workspace %s", entity.get("workspace_id"))
        return 0
    try:
        return check_workspace(db, client, entity, apps)
    except Exception:
        logger.exception("[EXPIRED] The daily check of workspace %s failed", entity.get("workspace_id"))
        db.rollback()
        return 0
    finally:
        db.close()


def _workspaces(sessions: SessionFactory) -> Optional[List[Workspace]]:
    """The workspaces to check, read on a short session of their own; None (logged) when they
    cannot be read."""
    try:
        db = sessions()
    except Exception:
        logger.exception("[EXPIRED] No session: the daily sign-in check is skipped")
        return None
    try:
        return _workspaces_with_active_rows(db)
    except Exception:
        logger.exception("[EXPIRED] The daily sign-in check could not read the connections")
        return None
    finally:
        db.close()


def check_expired_connections(session_factory: Optional[SessionFactory] = None) -> Dict[str, Any]:
    """The daily step: every workspace with ``active`` connections checked in one listing each,
    each on its own session. Returns how many workspaces were checked and rows expired, or
    ``skipped``. Never raises."""
    try:
        client = _client()
    except Exception:
        logger.exception("[EXPIRED] No Composio client: the daily sign-in check is skipped")
        return {"skipped": SKIPPED_UNREACHABLE}
    if client is None:
        logger.info("[EXPIRED] Composio is not configured: the daily sign-in check is skipped")
        return {"skipped": SKIPPED_NOT_CONFIGURED}
    try:
        sessions = session_factory or _default_session_factory()
    except Exception:
        logger.exception("[EXPIRED] No database: the daily sign-in check is skipped")
        return {"skipped": SKIPPED_UNREACHABLE}
    workspaces = _workspaces(sessions)
    if workspaces is None:
        return {"skipped": SKIPPED_UNREACHABLE}
    expired = sum(_checked(sessions, client, entity, apps) for entity, apps in workspaces)
    logger.info("[EXPIRED] Daily sign-in check: %d workspace(s), %d sign-in(s) expired", len(workspaces), expired)
    return {"workspaces": len(workspaces), "expired": expired}


__all__ = ["SKIPPED_NOT_CONFIGURED", "SKIPPED_UNREACHABLE", "check_expired_connections", "check_workspace"]
