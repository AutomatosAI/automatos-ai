"""The operator adds, replaces and removes a module's package (PRD-288 D24, §9.3).

``PUT /api/modules/{module_id}/package`` takes ``{manifest, files, signature, services_confirmed}``
and stores the module's package, replacing the one there (``services/module_host/packages.py``
checks it). It answers with the module's row for the caller's workspace. A manifest alone makes the
module known and not present, so a workspace can ask for it. ``DELETE`` removes the package and, in the
same transaction, switches the module off and revokes its keys in every workspace; every workspace's row
stays. A refusal is a 422 carrying what to change; nothing changes. A second request adding the same
new module at the same moment is a 409 with a sentence; nothing is stored.

Both are for a system admin (``require_system_admin``), after a fresh sign-in check (``STEP_UP``):
a package reaches the whole install, not one workspace. A workspace owner or admin whose system role
is ``user``, and a server key, are refused. The handler checks the admin again (``_require_admin``),
as the theme review routes do. Plain ``def`` routes, off the event loop.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.roles import caller_is_admin
from core.auth.step_up import require_step_up
from core.auth.super_admin import SYSTEM_ADMIN_ONLY, require_system_admin
from core.database.database import get_db
from services.module_host.errors import ManifestRefused
from services.module_host.packages import Actor, PackageConflict, PackageRequest, add_package, remove_package
from services.module_host.rows import module_row
from services.module_host.states import state_of

router = APIRouter(prefix="/api/modules", tags=["modules"])

# A package changes the whole install: a sign-in from the last STEP_UP_MAX_AGE_MINUTES minutes in the
# hosted and enterprise editions (core/auth/step_up.py; the local edition passes), after the admin gate.
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
NOT_FOUND, CONFLICT, UNPROCESSABLE = 404, 409, 422
NO_PACKAGE = "This install holds no package for that module."
NO_WORKSPACE = "This request names no workspace to record the change in."


class PackageBody(BaseModel):
    """A module's package: its manifest, the text of the files it lists (path to text), the signature
    envelope that travels beside it, and whether the operator confirms its services run."""

    manifest: Dict[str, Any]
    files: Dict[str, str] = Field(default_factory=dict)
    signature: Optional[Dict[str, Any]] = None
    services_confirmed: bool = False


def _require_admin(ctx: RequestContext) -> None:
    if not caller_is_admin(getattr(ctx, "user", None)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SYSTEM_ADMIN_ONLY)


def _actor(db: Session, ctx: RequestContext) -> Actor:
    if getattr(ctx, "workspace_id", None) is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=NO_WORKSPACE)
    return Actor(workspace_id=ctx.workspace_id, user_id=resolve_user_pk(db, ctx))


@router.put("/{module_id}/package", dependencies=[Depends(require_system_admin), Depends(STEP_UP)])
def put_module_package(module_id: str, body: PackageBody,
                       ctx: RequestContext = Depends(get_request_context_hybrid),
                       db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Add or replace the module's package; the module's row for this workspace. 422 says what to change;
    409 when another request added the same new module at the same moment."""
    _require_admin(ctx)
    request = PackageRequest(module_id=module_id, manifest=body.manifest, files=body.files,
                             signature=body.signature, services_confirmed=body.services_confirmed)
    try:
        package = add_package(db, request, _actor(db, ctx))
    except ManifestRefused as refused:
        raise HTTPException(status_code=UNPROCESSABLE, detail=refused.message) from None
    except PackageConflict as conflict:
        raise HTTPException(status_code=CONFLICT, detail=conflict.message) from None
    state = state_of(db, ctx.workspace_id, package)
    return module_row(db, ctx, state) if state is not None else {"id": package.module_id}


@router.delete("/{module_id}/package", dependencies=[Depends(require_system_admin), Depends(STEP_UP)])
def delete_module_package(module_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Remove the module's package, switching it off and revoking its keys in every workspace; the rows stay."""
    _require_admin(ctx)
    if not remove_package(db, module_id, _actor(db, ctx)):
        raise HTTPException(status_code=NOT_FOUND, detail=NO_PACKAGE)
    return {"removed": module_id}
