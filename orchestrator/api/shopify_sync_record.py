"""Where a Shopify bulk sync keeps its state while it runs (``api/shopify.py``).

A sync runs for seconds to minutes and the workspace's settings hold much more than its state: the brand kit, the
Socials switches, the other sync's state. So the settings are read again, under the row's lock, for every write,
and only the sync's own block is replaced. What anyone saved while the sync ran stays.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict

from sqlalchemy.orm import Session

from core.models.workspaces import Workspace


def _store(db: Session, workspace: Workspace, block: str, state: Dict[str, Any]) -> None:
    db.refresh(workspace, with_for_update=True)
    # A new dict, not a change in place, so SQLAlchemy sees that the JSONB column changed.
    workspace.settings = {**(workspace.settings or {}), block: state}
    db.commit()


async def store_sync_state(db: Session, workspace: Workspace, block: str, state: Dict[str, Any]) -> None:
    """Store ``state`` as the workspace's ``block`` (``services.shopify_sync_state``) and commit.

    It runs in a thread: the lock may have to wait for another save, which may need the event loop to finish."""
    await asyncio.to_thread(_store, db, workspace, block, state)
