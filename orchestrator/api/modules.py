"""The modules this install knows, with their states for the caller's workspace (PRD-288 §9.3, US-101).

``GET /api/modules`` lists every module the install knows, each as the row §9.3 shows: present,
allowed and on with the reason for each that is false, the state word, and whether this caller sees
it. ``GET /api/modules/{module_id}`` is one module's row; 404 for a module the install does not know.

Any member may read them (``members:read``); a server key holds no workspace role and is refused.
Every read is scoped to the caller's workspace. Plain ``def`` routes: FastAPI runs them in its
threadpool, off the event loop.
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.module_host.ids import is_module_id
from services.module_host.packages import package_of
from services.module_host.rows import module_row
from services.module_host.states import ModuleState, state_of, states_for_workspace
from services.module_host.visible import viewer_of

router = APIRouter(prefix="/api/modules", tags=["modules"])

MEMBER = "members:read"
NOT_FOUND = 404
UNKNOWN_MODULE = "This install does not know that module."


def module_state_or_404(db: Session, ctx: RequestContext, module_id: str) -> ModuleState:
    """The module's state for the caller's workspace; 404 when the install does not know it."""
    package = package_of(db, module_id) if is_module_id(module_id) else None
    state = state_of(db, ctx.workspace_id, package) if package is not None else None
    if state is None:
        raise HTTPException(status_code=NOT_FOUND, detail=UNKNOWN_MODULE)
    return state


@router.get("", dependencies=[Depends(require_workspace_permission(MEMBER))])
def list_modules(ctx: RequestContext = Depends(get_request_context_hybrid),
                 db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Every module the install knows, with its states for this workspace."""
    viewer = viewer_of(db, ctx)
    return {"modules": [module_row(db, ctx, state, viewer=viewer)
                        for state in states_for_workspace(db, ctx.workspace_id)]}


@router.get("/{module_id}", dependencies=[Depends(require_workspace_permission(MEMBER))])
def read_module(module_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                db: Session = Depends(get_db)) -> Dict[str, Any]:
    """One module, with its states for this workspace."""
    return module_row(db, ctx, module_state_or_404(db, ctx, module_id))
