"""PRD-313 US-401: the audit log's feed (``services.audit_feed``), for a customer's own monitoring.

``GET /api/v1/governance/audit/feed`` answers a server key whose only scope is ``audit:read``, with the key's own
workspace. ``GET /api/admin/audit/feed`` gives the install's operator the rows that belong to no workspace.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.scopes import AUDIT_READ
from core.auth.server_key_gate import server_key_only
from core.auth.super_admin import require_system_admin
from core.database.database import get_db
from core.models.sdk_api_keys import SdkApiKey
from core.workspaces.audit_feed_readers import AuditFeedReader
from services.audit_check import snapshot
from services.audit_feed import MOST_ROWS, AnotherLog, Cursor, NotACursor, Page, read_feed
from services.audit_state import record_feed_read

logger = logging.getLogger(__name__)

ONLY_THIS_SCOPE = f"A key that reads the audit log has {AUDIT_READ} as its only scope, and is not a module's"
_LONGEST_CURSOR = 60
READ_KEY = server_key_only(AUDIT_READ)
After = Query(None, max_length=_LONGEST_CURSOR, description="The last cursor you got: `next`, or the one beside a row")
Limit = Query(200, ge=1, le=MOST_ROWS)

router = APIRouter(prefix="/api/v1/governance/audit", tags=["governance"])
operator_router = APIRouter(prefix="/api/admin/audit", tags=["admin"], dependencies=[Depends(require_system_admin)])


@router.get("/feed")
def read_audit_feed(after: Optional[str] = After, limit: int = Limit, ctx: RequestContext = Depends(READ_KEY),
                    db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The workspace's sealed audit rows after a cursor, oldest first. Go on while ``more`` is true, and ask again later
    with ``next``. ``removed`` and ``missing`` say which rows before ``next`` you did not get."""
    key_id = UUID(str(ctx.api_key_id))
    _require_only_this_scope(db, key_id)
    page = _page(db, ctx.workspace_id, after, limit)
    record_feed_read(db, ctx.workspace_id)
    _keep_place(db, key_id, ctx.workspace_id, page.next)
    return page.as_dict()


@operator_router.get("/feed")
def read_install_feed(after: Optional[str] = After, limit: int = Limit, ctx: RequestContext = Depends(require_system_admin),
                      db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The same, for the audit rows that belong to no workspace. That it was read has no row, only the server's log:
    nothing but receipts of erasures and of retention can be written without a workspace."""
    page = _page(db, None, after, limit)
    logger.info("[audit] the audit rows with no workspace were read by %s", ctx.user.id if ctx.user else None)
    return page.as_dict()


def _require_only_this_scope(db: Session, key_id: UUID) -> None:
    """Asked again here: a key can be made without the check on the screen's route (``api.api_keys``)."""
    key = db.query(SdkApiKey.permissions, SdkApiKey.module_id).filter(SdkApiKey.id == key_id).first()
    if key is None or set(key.permissions or ()) != {AUDIT_READ} or key.module_id:
        raise HTTPException(status_code=403, detail=ONLY_THIS_SCOPE)


def _page(db: Session, workspace_id: Optional[Any], after: Optional[str], limit: int) -> Page:
    db.rollback()  # one connection at a time
    try:
        with snapshot() as log:
            return read_feed(log, workspace_id, Cursor.read(after) if after else None, limit)
    except NotACursor as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except AnotherLog as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _keep_place(db: Session, key_id: UUID, workspace_id: Any, got: Optional[Cursor]) -> None:
    place = {"seal": got.seal if got else 0, "row_id": got.row if got else None, "read_at": datetime.now(timezone.utc)}
    db.execute(insert(AuditFeedReader).values(api_key_id=key_id, workspace_id=workspace_id, **place)
               .on_conflict_do_update(index_elements=[AuditFeedReader.api_key_id], set_=place))
    db.commit()


__all__ = ["READ_KEY", "operator_router", "router"]
