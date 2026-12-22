"""PRD-313: what an admin can ask of their workspace's audit log beside reading it (``api.governance``).

``POST /verify`` says whether it is what was written, and ``GET /anchor`` gives the list to keep elsewhere, which
shows later that nothing was cut off. Admins only, and the workspace is the caller's own, never a parameter.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import get_db
from core.workspaces.audit import AuditService
from services.audit_anchor import NotAnAnchor, make_anchor
from services.audit_check import CheckRunning, check_chain, snapshot

router = APIRouter(prefix="/api/v1/governance/audit", tags=["governance"], dependencies=[Depends(require_workspace_admin)])


@router.post("/verify")
def verify_audit_log(
    anchor: Optional[Dict[str, Any]] = Body(None, embed=True),
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Check every row and seal of the workspace's log and, with an ``anchor`` saved earlier, that nothing was cut
    off since. Repairs nothing."""
    db.rollback()  # reading a long log must not hold the request's connection in a transaction
    try:
        with snapshot() as log:
            report = check_chain(log, ctx.workspace_id, anchor).as_dict()
    except NotAnAnchor as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except CheckRunning as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    AuditService(db).log(
        ctx.workspace_id, None, "audit:checked", resource_type="audit_log",
        details={"intact": report["intact"], "problems": report["problem_counts"], "rows": report["rows"]["checked"],
                 "last_seal": (report["last_seal"] or {}).get("number"), "with_anchor": anchor is not None})
    return report


@router.get("/anchor")
def get_audit_anchor(
    ctx: RequestContext = Depends(require_workspace_admin), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The newest seal of the workspace's log, signed. Save it somewhere else and give it to ``/verify`` later."""
    anchor = make_anchor(db, ctx.workspace_id)
    if not anchor["chains"]:
        raise HTTPException(status_code=409, detail="nothing of this workspace's log is sealed yet; try again in a minute")
    return anchor


__all__ = ["router"]
