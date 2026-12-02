"""PRD-288 US-105 (§9.3, §9.4): ``GET /api/menu``, the one menu, served by core.

Any member of the workspace reads it (``members:read``); a server key reaches it no more than any
other workspace-role route (``core/auth/workspace_permission.py``). The document is built for the
caller in their own workspace only (``services/core_menu``). A plain ``def`` route: FastAPI runs it
in its threadpool, off the event loop.
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.core_menu.document import build_menu
from services.core_menu.gates import WorkspaceNotFound

router = APIRouter(prefix="/api/menu", tags=["menu"])

NOT_FOUND = 404
WORKSPACE_NOT_FOUND = "Workspace not found"


@router.get("", dependencies=[Depends(require_workspace_permission("members:read"))])
def get_menu(ctx: RequestContext = Depends(get_request_context_hybrid),
             db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The menu this caller sees in this workspace: core's entries, then each visible module's."""
    try:
        return build_menu(db, ctx)
    except WorkspaceNotFound:
        raise HTTPException(status_code=NOT_FOUND, detail=WORKSPACE_NOT_FOUND) from None
