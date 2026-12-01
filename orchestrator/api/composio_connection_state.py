"""How a workspace's app becomes connected, in one place (PRD-286 R1, R3, R8).

A row becomes ``active`` only when Composio reports an ACTIVE account for it
(``settle_pending``) or through the no-sign-in activation. Four callers settle a
row: the sign-in window's callback, ``GET /api/composio/connections``,
``GET /api/tools/connected`` and ``POST /api/tools/refresh-connections``. Each goes
through ``settle_connection``, so what must happen when a row becomes connected (the
first-integration funnel event and, for SHOPIFY, the catalogue sync) happens once,
on the transition, whichever caller saw it first. Callers settle only a row that is
not active yet, so a second read of a connected row fires nothing.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, Optional

from anyio import from_thread

from api.shopify import _product_sync_impl
from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import (
    CONNECTED, DISCONNECTED, PENDING, Settled, connect_row, live_account, settle_pending,
)

logger = logging.getLogger(__name__)

SHOPIFY = "SHOPIFY"

# What the sign-in window is told, in words of its own: the row's status words are ours to rename.
OUTCOME_CONNECTED = "connected"
OUTCOME_PENDING = "pending"
OUTCOME_ENDED = "ended"
_OUTCOME_BY_STATUS = {CONNECTED: OUTCOME_CONNECTED, DISCONNECTED: OUTCOME_ENDED}


def stored_auth_config_id(entity_manager: EntityManager, entity_id: Any, app_name: str) -> Optional[str]:
    """The Auth Config the connect flow recorded for this app, if any: the exact key for
    the Composio lookup. The lookup still has its fallback when it cannot be read."""
    try:
        meta = entity_manager.get_connection_metadata(entity_id, (app_name or "").upper()) or {}
    except Exception:
        logger.exception("Could not read the stored auth config for %s", app_name)
        return None
    return meta.get("auth_config_id") or None


def fire_shopify_autosync(workspace_id: str) -> None:
    """Kick off the first-connect Shopify catalog → graph sync (F033-safe).

    It runs as a detached task on the event loop, so it MUST own its DB session: the
    request's session is torn down the moment the route returns (F033). The task opens
    its own ``SessionLocal`` and closes it when done.
    """
    from core.database.database import SessionLocal

    async def _run() -> None:
        db = SessionLocal()
        try:
            await _product_sync_impl(str(workspace_id), db)
            logger.info("[PRD-183 S2] Auto-sync complete for workspace %s", workspace_id)
        except Exception:
            logger.exception("[PRD-183 S2] Auto-sync failed for workspace %s", workspace_id)
        finally:
            db.close()

    asyncio.create_task(_run())


def start_shopify_autosync(workspace_id: str) -> None:
    """PRD-009 Layer 2: SHOPIFY just went active, so its catalog → knowledge graph sync
    starts. The routes run in the threadpool (F257) and the sync is a task on the event
    loop, so the loop's own thread creates it."""
    try:
        from_thread.run_sync(fire_shopify_autosync, workspace_id)
        logger.info("[PRD-009] Auto-fired Shopify product sync for workspace %s", workspace_id)
    except Exception:
        logger.exception("[PRD-009] Auto-sync trigger failed for workspace %s", workspace_id)


def record_first_integration_if_first(entity_manager: EntityManager, workspace_id: Any) -> None:
    """PRD-222 US-019: emit ``first_integration_connected`` on the 0 → 1 crossing of the
    workspace's active connections. The stamp itself is once per workspace, ever. Best
    effort: a funnel miss must never break a real connection, so a failure is logged."""
    try:
        if len(entity_manager.get_connected_apps(workspace_id)) != 1:
            return
        from core.models.workspaces import Workspace
        from services.onboarding_state import record_first_integration_connected

        ws = entity_manager.db.query(Workspace).get(workspace_id)
        if ws is not None:
            record_first_integration_connected(entity_manager.db, ws)
    except Exception:
        logger.exception("[FUNNEL] first_integration_connected check failed for workspace %s", workspace_id)


def on_connected(entity_manager: EntityManager, app_name: str, workspace_id: Any) -> None:
    """What happens once when a row becomes connected (PRD-286 R8)."""
    record_first_integration_if_first(entity_manager, workspace_id)
    if (app_name or "").upper() == SHOPIFY:
        start_shopify_autosync(str(workspace_id))


def _became_connected(entity_manager: EntityManager, app_name: str, workspace_id: Any,
                      then: Optional[Callable[[], None]] = None) -> Callable[[], None]:
    """What the one conditional change to ``active`` runs, for the call that made it; ``then``
    first, when given (a caller counting the rows it changed): the row is active by now, so it
    is counted even when what becoming connected runs (the Shopify catalogue sync) raises."""
    def run() -> None:
        logger.info("[CONNECT] %s is connected", app_name)
        if then is not None:
            then()
        on_connected(entity_manager, app_name, workspace_id)

    return run


def settle_connection(
    entity_manager: EntityManager, client: Any, entity: Dict[str, Any], app_name: str, workspace_id: Any,
    on_change: Optional[Callable[[], None]] = None,
) -> Settled:
    """Settle one row that is not active yet from Composio's record (F258). What must
    happen when it becomes connected runs only for the call whose conditional update
    changed the row, so two settles at once fire it once; ``on_change`` runs then too.
    Raises what the Composio lookup raises."""
    return settle_pending(
        entity_manager, client, entity, app_name, stored_auth_config_id(entity_manager, entity["id"], app_name),
        on_connected=_became_connected(entity_manager, app_name, workspace_id, on_change),
    )


def _row(entity_manager: EntityManager, entity: Optional[Dict[str, Any]], app_name: str) -> Optional[Dict[str, Any]]:
    """The workspace's row for the app; None when it has no row."""
    if not entity:
        return None
    app = (app_name or "").upper()
    return next((c for c in entity_manager.get_entity_connections(str(entity["id"])) if c.get("app_name") == app), None)


def row_status(entity_manager: EntityManager, entity: Optional[Dict[str, Any]], app_name: str) -> Optional[str]:
    """The status of the workspace's row for the app; None when it has no row."""
    row = _row(entity_manager, entity, app_name)
    return (row.get("status") or "").lower() if row else None


def settle_after_sign_in(
    entity_manager: EntityManager, client: Any, entity: Dict[str, Any], app_name: str, workspace_id: Any,
) -> Optional[str]:
    """The sign-in window came back: the row's status once settled (PRD-286 R1). None when
    the workspace has no row for the app. ``active`` is connected, ``pending`` is a sign-in
    still under way, ``disconnected`` an ended one. An active row is answered as it is: it was
    written by Composio's own record or the no-sign-in activation. Any other row settles
    from Composio; when Composio cannot be read, the row stays as it was and the answer is
    ``pending``, not settled yet (a listing settles it later)."""
    status = row_status(entity_manager, entity, app_name)
    if status is None or status == CONNECTED:
        return status
    try:
        return settle_connection(entity_manager, client, entity, app_name, workspace_id).status
    except Exception:
        logger.exception("[CALLBACK] Could not settle %s from Composio", app_name)
        return PENDING


def connected_at_composio(
    entity_manager: EntityManager, client: Any, entity: Dict[str, Any], app_name: str, workspace_id: Any,
) -> bool:
    """Connect asks Composio before any sign-in, whatever the row says (PRD-286 R3): with a
    live account the app is connected and needs no sign-in. An active row is left as it is.
    A row that is not active (its callback was missed), or no row, becomes connected through
    the one conditional change, so the on-connected effects fire once, as the next listing's
    settle would. An active row whose account id is not the live one's keeps the live id (no
    on-connected effects: it was connected already). Raises what the Composio lookups raise."""
    app = (app_name or "").upper()
    auth_config_id = stored_auth_config_id(entity_manager, entity["id"], app)
    account = live_account(client, entity["composio_entity_id"], app, auth_config_id)
    if account is None:
        return False
    row = _row(entity_manager, entity, app)
    status = (row.get("status") or "").lower() if row else None
    if status == CONNECTED:
        if row.get("connection_id") != account.id:
            entity_manager.update_connection_status(entity_id=entity["id"], app_name=app, status=CONNECTED,
                                                    connection_id=account.id)
        return True
    if status is None:  # mark_connected changes an existing row: start it as not connected yet
        entity_manager.add_connection(entity_id=entity["id"], app_name=app, status=PENDING)
    connect_row(entity_manager, entity, app, account.id, _became_connected(entity_manager, app, workspace_id))
    return True


def callback_answer(app_name: str, settled: str) -> Dict[str, Any]:
    """The callback route's answer for a settled row: ``outcome`` is ``connected``, ``ended``
    (offered Connect again) or ``pending`` (still under way, or Composio could not tell)."""
    outcome = _OUTCOME_BY_STATUS.get(settled, OUTCOME_PENDING)
    return {"status": "success", "app_name": app_name, "connected": outcome == OUTCOME_CONNECTED, "outcome": outcome}
