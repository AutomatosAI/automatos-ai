"""PRD-286 Wave 2 (R1, US-201): settle, once at start-up, the pending rows that hold an account id.

Before Wave 1, ``EntityManager.get_connected_apps`` read a ``pending`` row that held a Composio
account id as connected and promoted it to ``active`` without asking Composio. Such a row may
be a finished sign-in whose callback was missed, or one that never finished, so neither a
migration nor that read may promote it blindly. Wave 1 stopped anything writing one, and this
wave deletes the promotion, so each row left like that is settled from Composio's own record
here. Composio is asked first for a live account the way Connect asks (``live_account``: the
stored auth config, then every account of the toolkit, every page), because the old read counted
the row as connected whichever config its account sat under; only then is Wave 1's settle
function (``settle_pending``) asked about the attempt itself:

* an ACTIVE account anywhere in the toolkit: ``active``, with that account's id;
* no live account, and a newest attempt that ended (EXPIRED, FAILED, INACTIVE): ``disconnected``,
  no id;
* no live account at all, and anything else (a sign-in still under way, or no attempt):
  ``pending`` with the id cleared.

Every outcome leaves the row without the pending-with-an-id shape, so a second boot finds
nothing to do. It runs on a background thread the boot stage starts
(``core/composio/bootstrap.py``), never on the event loop, and does nothing when Composio is
not configured. A row Composio cannot answer for is logged and left for the next boot; any
other failure is logged and recorded, never raised: it never stops the boot.

This is a repair of rows the old read already counted as connected, so it fires none of
what becoming connected fires (the first-integration funnel event, the Shopify catalogue
sync): those belong to a person's Connect.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from core.composio.client import composio_available, get_composio_client
from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import (
    PENDING, _claimed_sibling_ids, connect_row, live_account, settle_pending,
)
from core.database.database import SessionLocal
from core.models.composio import ComposioConnection, ComposioEntity
from core.utils.exception_telemetry import record_error

logger = logging.getLogger(__name__)

BOOT_OPERATION = "composio_pending_settle"


def _rows_to_settle(db: Any) -> List[Tuple[Any, Dict[str, Any]]]:
    """Every ``pending`` row that holds an account id, with its own workspace's entity."""
    rows = (
        db.query(ComposioConnection, ComposioEntity)
        .join(ComposioEntity, ComposioConnection.entity_id == ComposioEntity.id)
        .filter(ComposioConnection.status == PENDING, ComposioConnection.connection_id.isnot(None))
        .order_by(ComposioConnection.id)
        .all()
    )
    return [
        (row, {"id": entity.id, "composio_entity_id": entity.composio_entity_id, "workspace_id": entity.workspace_id})
        for row, entity in rows
    ]


def _settle_row(db: Any, client: Any, row: Any, entity: Dict[str, Any]) -> str:
    """Settle one row from Composio's record and answer its status (scoped by alias)."""
    manager = EntityManager(db)
    app = (row.app_name or "").upper()
    alias = (getattr(row, "alias", None) or "default").strip().lower()
    alias_kw = {"alias": alias} if alias != "default" else {}
    auth_config_id = (row.connection_metadata or {}).get("auth_config_id") or None
    settled = settle_pending(manager, client, entity, app, auth_config_id, **alias_kw)
    if settled.status == PENDING:
        if alias == "default":
            has_siblings = any(
                (c.get("alias") or "default").strip().lower() != "default"
                for c in manager.list_app_connections(entity["id"], app)
            )
            if not has_siblings:
                claimed = _claimed_sibling_ids(manager, entity, app, "default")
                account = live_account(client, entity["composio_entity_id"], app, auth_config_id)
                if account is not None and getattr(account, "id", None) not in claimed:
                    return connect_row(manager, entity, app, account.id).status
        manager.update_connection_status(
            entity_id=entity["id"], app_name=app, status=PENDING, connection_id=None, **alias_kw,
        )
    return settled.status


def _settle_each(db: Any, client: Any, rows: List[Tuple[Any, Dict[str, Any]]]) -> Dict[str, int]:
    """Settle each row on its own: one Composio failure leaves that row for the next boot."""
    counts: Dict[str, int] = {}
    for row, entity in rows:
        app = (row.app_name or "").upper()
        try:
            status = _settle_row(db, client, row, entity)
        except Exception:
            db.rollback()
            logger.exception("[PRD-286] Could not settle the pending %s connection of entity %s", app, entity["id"])
            status = "failed"
        counts = {**counts, status: counts.get(status, 0) + 1}
    return counts


def settle_pending_on_boot() -> Dict[str, Any]:
    """The start-up settle (background thread). Answers what it did; never raises."""
    if not composio_available():
        return {"status": "unavailable", "settled": {}}
    db = SessionLocal()
    try:
        rows = _rows_to_settle(db)
        if not rows:
            return {"status": "nothing_to_settle", "settled": {}}
        counts = _settle_each(db, get_composio_client(), rows)
        logger.info("[PRD-286] Settled %d pending connection(s) at start-up: %s", len(rows), counts)
        return {"status": "settled", "settled": counts}
    except Exception as exc:
        db.rollback()
        logger.exception("[PRD-286] The start-up settle of pending connections failed")
        record_error(subsystem="startup", operation=BOOT_OPERATION, error=exc)
        return {"status": "failed", "settled": {}}
    finally:
        db.close()


__all__ = ["settle_pending_on_boot"]
