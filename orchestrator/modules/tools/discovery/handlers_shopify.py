"""Shopify sync + freshness handlers for PlatformActionExecutor (PRD-183 S3, F088).

Closes the tool-surface parity gap: the only catalog refresh used to be the
bare ``POST /api/shopify/sync/products/start`` HTTP route, so Auto could
neither run the sync nor check when the graph last synced. These handlers
promote both to first-class platform tools:

  * ``shopify_sync_catalog`` — run a catalog → knowledge-graph re-sync and
    report what changed (node/edge/community counts). This is the
    "Auto, refresh the catalog and tell me what changed" moment.
  * ``shopify_sync_status`` — read graph freshness from the stored
    ``workspace.settings.product_sync`` block.

Both are workspace-scoped: ``workspace_id`` is threaded from the executor
context (the authenticated RequestContext), never from params — an agent
cannot sync or inspect another tenant's catalog.

All handlers use the standard ``(db, workspace_id, params)`` signature.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.orm import Session

# Bound at module level so it is unit-patchable and the dependency is explicit.
from api.shopify import _product_sync_impl
from modules.tools.discovery.shopify_key_view import (
    CATALOG, ORDERS, ORDERS_STATUS_UNAVAILABLE, SYNCS, failure_as_seen, sync_state_as_seen,
)

logger = logging.getLogger(__name__)

SYNC_NOT_KNOWN = "sync is 'catalog' or 'orders'."
# What an unexpected failure answers: its detail goes to the log, never to the caller.
SYNC_NOT_RUN = "The catalogue sync could not be run. Check that Shopify is connected, then try again."
SYNC_STATUS_NOT_READ = "The catalogue sync status could not be read. Try again in a moment."


async def shopify_sync_catalog(
    db: Session, workspace_id: UUID, params: Dict[str, Any]
) -> Dict[str, Any]:
    """Re-sync the Shopify catalog into the commerce graph for this workspace.

    Runs the Bulk-Op → ``map_shopify_catalog`` → ``import_graph`` pipeline and
    returns the resulting graph shape so the agent can report what changed.
    The workspace is the executor's authenticated workspace, never a param.
    """
    try:
        resp = await _product_sync_impl(str(workspace_id), db)
        data = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        return {
            "success": True,
            "status": data.get("status", "complete"),
            "node_count": data.get("node_count"),
            "edge_count": data.get("edge_count"),
            "community_count": data.get("community_count"),
            "object_count": data.get("object_count"),
            "duration_seconds": data.get("duration_seconds"),
        }
    except HTTPException as he:
        # The sync's own refusals (deny list, not connected, not configured) carry a
        # fixed detail written by this code, so Auto can say why the sync did not run.
        logger.warning("[shopify] shopify_sync_catalog refused (HTTP %s): %s", he.status_code, he.detail)
        return {"success": False, "error": he.detail if isinstance(he.detail, str) else SYNC_NOT_RUN}
    except Exception as e:  # noqa: BLE001 — surface a clean tool error
        logger.error("[shopify] shopify_sync_catalog failed: %s", e, exc_info=True)
        return {"success": False, "error": SYNC_NOT_RUN}


async def shopify_sync_status(
    db: Session, workspace_id: UUID, params: Dict[str, Any]
) -> Dict[str, Any]:
    """Report a sync's freshness: last sync status, timestamp, counts.

    Reads the block the sync stores on ``workspace.settings``
    (``services.shopify_sync_state``, as the status routes do): ``product_sync``
    for the catalog (``sync`` left out or ``catalog``), ``orders_sync`` for the
    orders (``sync`` = ``orders``). Returns ``never_synced`` (not an error)
    when the workspace has never run that sync.
    """
    from services.shopify_sync_state import ORDERS_SYNC, PRODUCT_SYNC, stored_sync_state

    sync = (params or {}).get("sync") or CATALOG
    if sync not in SYNCS:
        return {"success": False, "error": SYNC_NOT_KNOWN}
    try:
        state = stored_sync_state(db, workspace_id, ORDERS_SYNC if sync == ORDERS else PRODUCT_SYNC)
        if state is None:
            return {"success": False, "error": "Workspace not found"}
        return {"success": True, **sync_state_as_seen(state, sync)}  # PRD-299: a key reads status, counts, times
    except Exception as e:  # noqa: BLE001
        logger.error("[shopify] shopify_sync_status failed: %s", e, exc_info=True)
        said = SYNC_STATUS_NOT_READ if sync == CATALOG else ORDERS_STATUS_UNAVAILABLE
        return {"success": False, "error": failure_as_seen(said, sync)}  # a key reads its own sentence
