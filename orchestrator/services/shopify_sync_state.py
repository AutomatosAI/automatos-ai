"""The Shopify syncs' stored state (``GET /api/shopify/sync/status``, ``GET /api/shopify/sync/orders/status``,
``platform_shopify_sync_status``).

Each sync writes its state onto the workspace's settings as it runs (``api.shopify``): the catalog sync under
``product_sync``, the orders sync under ``orders_sync``. ``stored_sync_state`` reads one block; a workspace
that never ran that sync reads ``{"status": "never_synced"}``. Read-only, scoped to the one workspace.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

PRODUCT_SYNC = "product_sync"
ORDERS_SYNC = "orders_sync"
SYNC_BLOCKS = (PRODUCT_SYNC, ORDERS_SYNC)
NEVER_SYNCED = "never_synced"


def stored_sync_state(db: Session, workspace_id: Any, block: str) -> Optional[Dict[str, Any]]:
    """The workspace's stored ``block`` (one of ``SYNC_BLOCKS``), or ``{"status": "never_synced"}`` when it
    holds none; None when there is no such workspace."""
    from core.models.workspaces import Workspace

    if block not in SYNC_BLOCKS:
        raise ValueError(f"unknown sync block: {block!r}")
    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if workspace is None:
        return None
    return (workspace.settings or {}).get(block) or {"status": NEVER_SYNCED}


__all__ = ["NEVER_SYNCED", "ORDERS_SYNC", "PRODUCT_SYNC", "SYNC_BLOCKS", "stored_sync_state"]
