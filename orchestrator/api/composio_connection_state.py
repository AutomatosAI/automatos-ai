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
    COMPOSIO_CONNECTED, CONNECTED, DISCONNECTED, PENDING, Settled, app_attempts, connect_row, live_account, settle_pending,
)

logger = logging.getLogger(__name__)

SHOPIFY = "SHOPIFY"

# What the sign-in window is told, in words of its own: the row's status words are ours to rename.
OUTCOME_CONNECTED = "connected"
OUTCOME_PENDING = "pending"
OUTCOME_ENDED = "ended"
_OUTCOME_BY_STATUS = {CONNECTED: OUTCOME_CONNECTED, DISCONNECTED: OUTCOME_ENDED}


def stored_auth_config_id(
    entity_manager: EntityManager, entity_id: Any, app_name: str, *, alias: Optional[str] = None,
) -> Optional[str]:
    """The Auth Config the connect flow recorded for this app/alias, if any: the exact key for
    the Composio lookup. The lookup still has its fallback when it cannot be read."""
    try:
        app = (app_name or "").upper()
        meta = (
            entity_manager.get_connection_metadata(entity_id, app, alias=alias)
            if alias is not None
            else entity_manager.get_connection_metadata(entity_id, app)
        ) or {}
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
    *,
    alias: Optional[str] = None,
) -> Settled:
    """Settle one row that is not active yet from Composio's record (F258)."""
    auth_cfg = stored_auth_config_id(entity_manager, entity["id"], app_name, alias=alias)
    return settle_pending(
        entity_manager, client, entity, app_name, auth_cfg,
        on_connected=_became_connected(entity_manager, app_name, workspace_id, on_change),
        alias=alias,
    )


def _row(
    entity_manager: EntityManager, entity: Optional[Dict[str, Any]], app_name: str, *, alias: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """The workspace's row for the app (and optional alias); None when it has no row."""
    if not entity:
        return None
    app = (app_name or "").upper()
    rows = [c for c in entity_manager.get_entity_connections(str(entity["id"])) if c.get("app_name") == app]
    target = (alias or "default").strip().lower()
    exact = next((c for c in rows if (c.get("alias") or "default").strip().lower() == target), None)
    if exact is not None or alias is not None:
        return exact
    return rows[0] if len(rows) == 1 else None


def row_status(
    entity_manager: EntityManager, entity: Optional[Dict[str, Any]], app_name: str, *, alias: Optional[str] = None,
) -> Optional[str]:
    """The status of the workspace's row for the app/alias; None when it has no row."""
    row = _row(entity_manager, entity, app_name, alias=alias)
    return (row.get("status") or "").lower() if row else None


def settle_after_sign_in(
    entity_manager: EntityManager, client: Any, entity: Dict[str, Any], app_name: str, workspace_id: Any,
    *,
    alias: Optional[str] = None,
) -> Optional[str]:
    """The sign-in window came back: the row's status once settled (PRD-286 R1)."""
    row = _row(entity_manager, entity, app_name, alias=alias)
    status = (row.get("status") or "").lower() if row else None
    if status is None or status == CONNECTED:
        return status
    resolved_alias = alias
    if resolved_alias is None and row is not None:
        row_alias = (row.get("alias") or "default").strip().lower()
        if row_alias != "default":
            resolved_alias = row_alias
    try:
        return settle_connection(entity_manager, client, entity, app_name, workspace_id, alias=resolved_alias).status
    except Exception:
        logger.exception("[CALLBACK] Could not settle %s from Composio", app_name)
        return PENDING


def _live_account_for_default(
    entity_manager: EntityManager,
    client: Any,
    entity: Dict[str, Any],
    app: str,
    sibling_rows: list[Dict[str, Any]],
    sibling_ids: set[str],
    default_row: Optional[Dict[str, Any]],
) -> Optional[Any]:
    """Find a live Composio account for ``alias='default'`` without touching any sibling's config or account."""
    auth_config_id = stored_auth_config_id(entity_manager, entity["id"], app) if default_row or not sibling_rows else None
    if not sibling_rows:
        account = live_account(client, entity["composio_entity_id"], app, auth_config_id)
        return None if account is None or getattr(account, "id", None) in sibling_ids else account
    if not auth_config_id:
        return None
    attempts = app_attempts(client, entity["composio_entity_id"], app, auth_config_id)
    pinned_id = (default_row or {}).get("connection_id")
    if pinned_id and pinned_id not in sibling_ids:
        pinned = next(
            (a for a in attempts if getattr(a, "id", None) == pinned_id and str(getattr(a, "status", "") or "").upper() == COMPOSIO_CONNECTED),
            None,
        )
        if pinned is not None:
            return pinned
    sibling_cfgs = {
        stored_auth_config_id(entity_manager, entity["id"], app, alias=c.get("alias"))
        for c in sibling_rows
    }
    if auth_config_id in sibling_cfgs:
        return None
    return next(
        (
            a for a in attempts
            if str(getattr(a, "status", "") or "").upper() == COMPOSIO_CONNECTED
            and getattr(a, "id", None) not in sibling_ids
        ),
        None,
    )


def connected_at_composio(
    entity_manager: EntityManager, client: Any, entity: Dict[str, Any], app_name: str, workspace_id: Any,
) -> bool:
    """Connect asks Composio before any sign-in for the default standard binding (PRD-286 R3).

    Scoped strictly to ``alias='default'``: never reuses a Composio account already bound to
    (or pending on) a non-default scoped alias (e.g. ``write_approved`` or ``read_only``),
    preventing silent cross-tier privilege escalation.
    """
    app = (app_name or "").upper()
    all_rows = [
        c for c in entity_manager.get_entity_connections(str(entity["id"]))
        if (c.get("app_name") or "").upper() == app
    ]
    sibling_rows = [c for c in all_rows if (c.get("alias") or "default").strip().lower() != "default"]
    if any((c.get("status") or "").lower() == PENDING for c in sibling_rows):
        return False
    sibling_ids = {str(c["connection_id"]) for c in sibling_rows if c.get("connection_id")}
    default_row = _row(entity_manager, entity, app, alias="default")
    account = _live_account_for_default(entity_manager, client, entity, app, sibling_rows, sibling_ids, default_row)
    if account is None:
        return False
    status = (default_row.get("status") or "").lower() if default_row else None
    if status == CONNECTED:
        if default_row.get("connection_id") != account.id:
            entity_manager.update_connection_status(
                entity_id=entity["id"], app_name=app, status=CONNECTED, connection_id=account.id,
            )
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


_MAX_SYNC_PAGES = 5


def _account_field(account: Any, *names: str) -> Any:
    for name in names:
        val = account.get(name) if isinstance(account, dict) else getattr(account, name, None)
        if val is not None:
            return val
    return None


def _extract_account_app(account: Any) -> str:
    toolkit = _account_field(account, "toolkit")
    slug = toolkit.get("slug") if isinstance(toolkit, dict) else getattr(toolkit, "slug", None)
    raw = slug or _account_field(account, "appName", "app_name") or ""
    return str(raw).strip().upper()[:100]


def _list_active_dashboard_accounts(client: Any, composio_entity_id: str) -> list[Any]:
    out: list[Any] = []
    cursor: Optional[str] = None
    for _ in range(_MAX_SYNC_PAGES):
        kwargs: Dict[str, Any] = {"user_ids": [composio_entity_id], "statuses": [COMPOSIO_CONNECTED], "limit": 100}
        if cursor:
            kwargs["cursor"] = cursor
        try:
            resp = client.composio.connected_accounts.list(**kwargs)
        except TypeError:
            resp = client.composio.connected_accounts.list(user_ids=[composio_entity_id])
            cursor = None
        items = resp.get("items") if isinstance(resp, dict) else getattr(resp, "items", None)
        for account in items or ():
            if str(_account_field(account, "status") or "").upper() != COMPOSIO_CONNECTED:
                continue
            acct_user = _account_field(account, "user_id", "userId", "entity_id")
            if acct_user is not None and str(acct_user) != composio_entity_id:
                continue
            out.append(account)
        next_cursor = resp.get("next_cursor") if isinstance(resp, dict) else getattr(resp, "next_cursor", None)
        if not next_cursor or next_cursor == cursor:
            break
        cursor = str(next_cursor)
    return out


def _sync_state_sets(existing_rows: list[Dict[str, Any]]) -> tuple[set[str], set[str], set[str], set[str]]:
    known_ids = {str(r["connection_id"]) for r in existing_rows if r.get("connection_id")}
    pending_apps = {
        str(r.get("app_name") or "").upper()
        for r in existing_rows
        if (r.get("status") or "").lower() == PENDING
    }
    existing_defaults = {
        str(r.get("app_name") or "").upper()
        for r in existing_rows
        if (r.get("alias") or "default").strip().lower() == "default"
    }
    apps_with_active_default = {
        str(r.get("app_name") or "").upper()
        for r in existing_rows
        if (r.get("status") or "").lower() == CONNECTED and bool(r.get("is_default"))
    }
    return known_ids, pending_apps, existing_defaults, apps_with_active_default


def _insert_dashboard_row(
    entity_manager: EntityManager,
    entity_id: int,
    app_name: str,
    account_id: str,
    *,
    scope_tier: str,
    make_default: bool,
) -> None:
    """Insert a newly reconciled dashboard binding insert-only (never upserts/overwrites)."""
    from datetime import datetime
    from core.models.composio import ComposioConnection

    now = datetime.utcnow()
    row = ComposioConnection(
        entity_id=entity_id,
        app_name=app_name,
        alias="default",
        scope_tier=scope_tier,
        inheritable=True,
        is_default=make_default,
        status=CONNECTED,
        connected_at=now,
        connection_id=account_id,
        connection_metadata={"synced_from": "composio_dashboard"},
        last_synced_at=now,
    )
    entity_manager.db.add(row)
    entity_manager.db.commit()


def sync_dashboard_connections(
    entity_manager: EntityManager, client: Any, entity: Dict[str, Any], workspace_id: Any,
) -> Dict[str, Any]:
    """Reconcile ACTIVE Composio dashboard accounts missing from ``composio_connections``.

    Conservative and insert-only: skips any app with a pending OAuth flow or an existing
    ``default`` alias (preserving prior tier history), lets the DB unique constraint skip
    concurrent Connect races cleanly, never steals ``is_default``, and seeds newly
    discovered accounts with ``scope_tier='read_only'``.
    """
    from sqlalchemy.exc import IntegrityError
    from core.composio.scope_tiers import SCOPE_TIER_READ_ONLY

    entity_pk = int(entity["id"])
    existing_rows = entity_manager.get_entity_connections(str(entity_pk))
    known_ids, pending_apps, existing_defaults, active_defaults = _sync_state_sets(existing_rows)
    synced: list[Dict[str, str]] = []
    skipped = 0
    for account in _list_active_dashboard_accounts(client, str(entity["composio_entity_id"])):
        app_name = _extract_account_app(account)
        account_id = str(_account_field(account, "id") or "").strip()[:255]
        if (
            not app_name
            or not account_id
            or account_id in known_ids
            or app_name in pending_apps
            or app_name in existing_defaults
        ):
            skipped += 1
            continue
        make_default = app_name not in active_defaults
        try:
            _insert_dashboard_row(
                entity_manager, entity_pk, app_name, account_id,
                scope_tier=SCOPE_TIER_READ_ONLY, make_default=make_default,
            )
        except IntegrityError:
            entity_manager.db.rollback()
            skipped += 1
            continue
        known_ids.add(account_id)
        existing_defaults.add(app_name)
        if make_default:
            active_defaults.add(app_name)
        on_connected(entity_manager, app_name, workspace_id)
        synced.append({"app_name": app_name, "alias": "default", "scope_tier": SCOPE_TIER_READ_ONLY, "connection_id": account_id})
    active_count = sum(
        1 for r in entity_manager.get_entity_connections(str(entity_pk))
        if (r.get("status") or "").lower() == CONNECTED
    )
    return {"synced": synced, "skipped": skipped, "total_active": active_count}
