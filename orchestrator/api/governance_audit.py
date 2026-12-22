"""PRD-313: what an admin can ask of their workspace's audit log beside reading it (``api.governance``).

``POST /verify`` says whether it is what was written, and ``GET /anchor`` gives the list to keep elsewhere, which
shows later that nothing was cut off. ``POST /export`` gives evidence to hand over, and ``GET /state`` says how the log
is doing. Admins only, and the workspace is the caller's own, never a parameter.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
from tempfile import SpooledTemporaryFile
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import get_db
from core.workspaces.audit import AuditService
from services.audit_anchor import NotAnAnchor, make_anchor
from services.audit_check import CheckRunning, snapshot
from services.audit_export import TooManyRows, write_export
from services.audit_state import AUDIT_LOG, EXPORTED, check, state
from services.audit_view import in_utc

_IN_MEMORY = 10 * 1024 * 1024  # a longer export goes to a temporary file
_CHUNK = 256 * 1024

router = APIRouter(prefix="/api/v1/governance/audit", tags=["governance"], dependencies=[Depends(require_workspace_admin)])


@router.get("/state")
def get_audit_state(
    ctx: RequestContext = Depends(require_workspace_admin), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """When the workspace's log was last sealed and checked, what could not be written, its holds and its window."""
    return state(db, ctx.workspace_id)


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
        return check(db, ctx.workspace_id, anchor)
    except NotAnAnchor as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except CheckRunning as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get("/anchor")
def get_audit_anchor(
    ctx: RequestContext = Depends(require_workspace_admin), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The newest seal of the workspace's log, signed. Save it somewhere else and give it to ``/verify`` later."""
    anchor = make_anchor(db, ctx.workspace_id)
    if not anchor["chains"]:
        raise HTTPException(status_code=409, detail="nothing of this workspace's log is sealed yet; try again in a minute")
    return anchor


class ExportDates(BaseModel):
    """From ``since`` up to, and not including, ``until``: the whole log up to now unless said otherwise."""

    since: Optional[datetime] = None
    until: Optional[datetime] = None


@router.post("/export")
def export_audit_log(
    dates: ExportDates,
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """A zip file with the rows of these dates, their seals and a script that checks them with nothing but Python. The
    log keeps that it was made, and by whom, or it is not given."""
    since, until = _range(dates)
    db.rollback()  # as in ``verify_audit_log``
    file = SpooledTemporaryFile(max_size=_IN_MEMORY)
    try:
        with snapshot() as log:
            made = write_export(log, ctx.workspace_id, since, until, file)
        kept = AuditService(db).save(
            ctx.workspace_id, None, EXPORTED, resource_type=AUDIT_LOG,
            details={"since": made["since"], "until": made["until"], "rows": made["rows"], "intact": made["intact"]})
    except TooManyRows as error:
        file.close()
        raise HTTPException(status_code=413, detail=str(error)) from error
    except CheckRunning as error:
        file.close()
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception:
        file.close()
        raise
    if kept is None:
        file.close()
        raise HTTPException(status_code=503, detail="the export could not be recorded, so it is not given; try again")
    size = file.tell()
    file.seek(0)
    name = f"audit-log-{ctx.workspace_id}-{until:%Y-%m-%d}.zip"
    return StreamingResponse(
        iter(partial(file.read, _CHUNK), b""), media_type="application/zip", background=BackgroundTask(file.close),
        headers={"Content-Disposition": f'attachment; filename="{name}"', "Content-Length": str(size),
                 "Cache-Control": "no-store"})


def _range(dates: ExportDates) -> Tuple[Optional[datetime], datetime]:
    now = in_utc(datetime.now(timezone.utc))
    try:
        since, until = in_utc(dates.since) if dates.since else None, in_utc(dates.until) if dates.until else now
    except OverflowError as error:
        raise HTTPException(status_code=422, detail="that is not a date") from error
    if since is not None and since >= until:
        raise HTTPException(status_code=422, detail="since is not before until")
    return since, min(until, now)


__all__ = ["router"]
