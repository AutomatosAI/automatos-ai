"""PRD-313 US-303: legal holds, what waits for them, and how long a workspace keeps its audit log (§4.8).

A workspace's admins do it for their own workspace, and the operator of the install for any, also one that is closed:
its admins cannot sign in to it any more. Every change asks for a recent sign-in, and leaves an audit row.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from sqlalchemy import text
from sqlalchemy.orm import Session
from typing_extensions import Annotated

from config import config
from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.roles import caller_is_admin
from core.auth.step_up import require_step_up
from core.auth.super_admin import SYSTEM_ADMIN_ONLY, require_system_admin
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import get_db
from core.workspaces.legal_holds import AuditWindow
from services import legal_holds
from services.audit_retention import LONGEST_WINDOW_DAYS, Windows, set_window
from services.waiting_erasures import run_waiting

STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
NO_SUCH_HOLD = "There is no such hold in force"
Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=2000)]

router = APIRouter(prefix="/api/v1/governance", tags=["governance"], dependencies=[Depends(require_workspace_admin)])
operator_router = APIRouter(prefix="/api/admin/workspaces/{workspace_id}", tags=["Admin Workspaces"],
                            dependencies=[Depends(require_system_admin)])


class NewHold(BaseModel):
    """``person`` is an email address, or the workspace's own id for somebody. Without it the whole log is held."""

    model_config = ConfigDict(extra="forbid")
    person: Optional[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]] = None
    reason: Reason


class Window(BaseModel):
    """``days`` is how long the workspace keeps its log, or null for as long as the install does."""

    model_config = ConfigDict(extra="forbid")
    days: Optional[int] = Field(None, ge=1, le=LONGEST_WINDOW_DAYS)
    reason: Optional[Reason] = None

    @model_validator(mode="after")
    def longer_needs_a_reason(self) -> "Window":
        if self.days is not None and self.reason is None:
            raise ValueError("say why the log is kept for longer")
        return self


@router.get("/legal-holds")
def list_holds(ctx: RequestContext = Depends(require_workspace_admin), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The workspace's holds, the erasures that wait for them, and how long its log is kept."""
    said = _of(db, ctx.workspace_id)
    return {**said, "holds": [_without_why(each) if each["by_operator"] else each for each in said["holds"]]}


@router.post("/legal-holds", status_code=201, dependencies=[Depends(STEP_UP)])
def place_hold(hold: NewHold, ctx: RequestContext = Depends(require_workspace_admin),
               db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Keep the workspace's audit rows, or one person's in it, until the hold is lifted."""
    return _place(db, ctx.workspace_id, hold, ctx)


@router.post("/legal-holds/{hold_id}/lift", dependencies=[Depends(STEP_UP)])
def lift_hold(hold_id: UUID, background: BackgroundTasks, ctx: RequestContext = Depends(require_workspace_admin),
              db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Lift it. What waited for it is erased right after."""
    return _lift(db, ctx.workspace_id, hold_id, ctx, background)


@router.put("/retention", dependencies=[Depends(STEP_UP)])
def set_retention(window: Window, ctx: RequestContext = Depends(require_workspace_admin),
                  db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Keep the workspace's audit log for longer than the install does, with a reason; never for less."""
    shortest = Windows(db, datetime.now(timezone.utc)).days
    if window.days is not None and window.days < shortest:
        raise HTTPException(status_code=422, detail=f"The log is kept for at least {shortest} days")
    set_window(db, ctx.workspace_id, window.days, reason=window.reason or "", set_by=resolve_user_pk(db, ctx))
    return _window(db, ctx.workspace_id)


@operator_router.get("/legal-holds")
def list_holds_of(workspace_id: UUID, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return _of(db, workspace_id)


@operator_router.post("/legal-holds", status_code=201, dependencies=[Depends(STEP_UP)])
def place_hold_on(workspace_id: UUID, hold: NewHold, ctx: RequestContext = Depends(require_system_admin),
                  db: Session = Depends(get_db)) -> Dict[str, Any]:
    _require_admin(ctx)
    if db.execute(text("SELECT 1 FROM workspaces WHERE id = :ws UNION ALL SELECT 1 FROM audit_logs WHERE workspace_id = :ws "
                       "LIMIT 1"), {"ws": workspace_id}).first() is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return _place(db, workspace_id, hold, ctx, by_operator=True)


@operator_router.post("/legal-holds/{hold_id}/lift", dependencies=[Depends(STEP_UP)])
def lift_hold_on(workspace_id: UUID, hold_id: UUID, background: BackgroundTasks,
                 ctx: RequestContext = Depends(require_system_admin), db: Session = Depends(get_db)) -> Dict[str, Any]:
    _require_admin(ctx)
    return _lift(db, workspace_id, hold_id, ctx, background, by_operator=True)


def _require_admin(ctx: RequestContext) -> None:
    """As the router's own gate, asked again where the change is made (as in ``api.module_packages``)."""
    if ctx.user is None or not caller_is_admin(ctx.user):
        raise HTTPException(status_code=403, detail=SYSTEM_ADMIN_ONLY)


def _place(db: Session, workspace_id: Any, hold: NewHold, ctx: RequestContext, *, by_operator: bool = False) -> Dict[str, Any]:
    try:
        placed = legal_holds.place(db, workspace_id, reason=hold.reason, whom=hold.person, placed_by=resolve_user_pk(db, ctx),
                                   by_operator=by_operator)
    except legal_holds.TryAgainLater as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return _hold(placed)


def _lift(db: Session, workspace_id: Any, hold_id: UUID, ctx: RequestContext, background: BackgroundTasks, *,
          by_operator: bool = False) -> Dict[str, Any]:
    lifted = legal_holds.lift(db, workspace_id, hold_id, lifted_by=resolve_user_pk(db, ctx), by_operator=by_operator)
    if lifted is None:
        raise HTTPException(status_code=404, detail=NO_SUCH_HOLD)
    background.add_task(run_waiting)
    return _hold(lifted)


def _of(db: Session, workspace_id: Any) -> Dict[str, Any]:
    found = legal_holds.of_workspace(db, workspace_id)
    return {
        "holds": [_hold(each) for each in found["holds"]],
        "waiting": [{"reference": each.reference, "what": each.kind, "asked_at": each.asked_at.isoformat()}
                    for each in found["waiting"]],
        "retention": _window(db, workspace_id),
    }


def _without_why(hold: Dict[str, Any]) -> Dict[str, Any]:
    """The operator's hold as the workspace sees it: that it is there, and not on whom, why or by whom."""
    return {**hold, "person": None, "reason": "", "placed_by": None, "lifted_by": None}


def _hold(hold: Any) -> Dict[str, Any]:
    return {"id": str(hold.id), "by_operator": hold.by_operator, "covers": hold.covers, "person": hold.person, "reason": hold.reason,
            "placed_by": hold.placed_by, "placed_at": hold.placed_at.isoformat(), "lifted_by": hold.lifted_by,
            "lifted_at": hold.lifted_at.isoformat() if hold.lifted_at else None}


def _window(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """How long the log is kept, and what the workspace itself asked for."""
    windows = Windows(db, datetime.now(timezone.utc))
    own = db.get(AuditWindow, workspace_id)
    return {"days": windows.of(workspace_id), "install_days": windows.days, "longest_days": LONGEST_WINDOW_DAYS,
            "own_days": own.days if own else None, "reason": own.reason if own else None}


__all__ = ["operator_router", "router"]
