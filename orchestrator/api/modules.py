"""The modules this install knows, with their states for the caller's workspace (PRD-288 §9.3, US-101).

``GET /api/modules`` lists every module the install knows, each as the row §9.3 shows: present,
allowed and on with the reason for each that is false, the state word, and whether this caller sees
it. ``GET /api/modules/{module_id}`` is one module's row; 404 for a module the install does not know.

Any member may read them (``members:read``); a server key holds no workspace role and is refused.

``POST /api/modules/{module_id}/on`` and ``/off`` switch the module on or off in the caller's workspace
(``services/module_host/switching.py``), for a workspace manager (``workspace:manage``). ``on`` takes
``{"scopes": [...]}``, the scopes the manager was shown, and also the fresh sign-in check (``STEP_UP``,
as ``api/api_keys.py`` builds it) because it mints a key; it answers ``{"module": row, "key":
{id, prefix, secret} | null}``, the secret shown this once. ``off`` answers ``{"module": row}``. A switch
the host refuses is a 409 carrying the reason, and a package removed meanwhile is a 404; nothing changes
then. ``off`` for a module the install holds no readable package for still switches the workspace's row
off and revokes its keys, and answers ``{"module": null}``; it is 404 only when the workspace has no row
either.

``POST /api/modules/{module_id}/install-request`` (``workspace:manage``) files one board ticket asking
for a module the workspace may use and the install does not have (``services/module_host/
install_request.py``), and answers ``{task_id, number, already_filed}``; asking again while it is open
answers the same ticket. Any other module is a 409 with the reason.

``POST /api/modules/{module_id}/defaults/{kind}/{key}/replace`` (``workspace:manage`` and a fresh sign-in, as
switching on: the newer document's cascade adds apps, plugins and skills) replaces the workspace's copy of the
module's agent or Playbook (``kind``: ``agent`` or ``playbook``; ``key``: its document's externalId) with its newer
default, writing an audit row (PRD-290 US-103, ``services/module_host/replacing.py``), and answers
``{"module": row, "replaced": {kind, key, copy_id, from_version, to_version, fields, added}}``. A copy with no newer
default, or a module not allowed or not on in the workspace, is a 409 with the reason.
Every read is scoped to the caller's workspace. Plain ``def`` routes: FastAPI runs them in its
threadpool, off the event loop.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, Path
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.module_host.agent_modules import max_modules_per_agent
from services.module_host.ids import is_module_id
from services.module_host.install_request import InstallRequestRefused, request_install
from services.module_host.key_rotation import KeyRotationRefused, revoke_previous_keys, rotate_key
from services.module_host.module_defaults import DefaultRefused
from services.module_host.packages import Actor, package_of
from services.module_host.replacing import replace_with_default
from services.module_host.rows import module_row
from services.module_host.states import ModuleState, state_of, states_for_workspace
from services.module_host.switching import (
    PackageGone, SwitchRefused, switch_off, switch_off_without_package, switch_on,
)
from services.module_host.visible import viewer_of

router = APIRouter(prefix="/api/modules", tags=["modules"])

MEMBER = "members:read"
MANAGE = "workspace:manage"
NOT_FOUND, CONFLICT = 404, 409
# Switching on mints a key: a sign-in from the last STEP_UP_MAX_AGE_MINUTES minutes (core/auth/step_up.py).
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
UNKNOWN_MODULE = "This install does not know that module."
REPLACEABLE_KINDS = "^(agent|playbook)$"


def module_state(db: Session, ctx: RequestContext, module_id: str) -> Optional[ModuleState]:
    """The module's state for the caller's workspace; None when the install holds no readable package for it."""
    package = package_of(db, module_id) if is_module_id(module_id) else None
    return state_of(db, ctx.workspace_id, package) if package is not None else None


def module_state_or_404(db: Session, ctx: RequestContext, module_id: str) -> ModuleState:
    """The module's state for the caller's workspace; 404 when the install does not know it."""
    state = module_state(db, ctx, module_id)
    if state is None:
        raise HTTPException(status_code=NOT_FOUND, detail=UNKNOWN_MODULE)
    return state


@router.get("", dependencies=[Depends(require_workspace_permission(MEMBER))])
def list_modules(ctx: RequestContext = Depends(get_request_context_hybrid),
                 db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Every module the install knows, with its states for this workspace."""
    viewer = viewer_of(db, ctx)
    return {
        "modules": [module_row(db, ctx, state, viewer=viewer)
                    for state in states_for_workspace(db, ctx.workspace_id)],
        "agent_max_modules": max_modules_per_agent(),
    }


@router.get("/{module_id}", dependencies=[Depends(require_workspace_permission(MEMBER))])
def read_module(module_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                db: Session = Depends(get_db)) -> Dict[str, Any]:
    """One module, with its states for this workspace."""
    return module_row(db, ctx, module_state_or_404(db, ctx, module_id))


class SwitchOnBody(BaseModel):
    """The scopes the workspace manager was shown before switching the module on."""

    scopes: List[str]


class RevokePreviousKeyBody(BaseModel):
    """Optional previous key id from the caller's view for optimistic concurrency (409 when stale)."""

    previous_key_id: Optional[UUID] = None


def _actor(db: Session, ctx: RequestContext) -> Actor:
    return Actor(workspace_id=ctx.workspace_id, user_id=resolve_user_pk(db, ctx))


@router.post("/{module_id}/on", dependencies=[Depends(require_workspace_permission(MANAGE)), Depends(STEP_UP)])
def switch_module_on(module_id: str, body: SwitchOnBody, ctx: RequestContext = Depends(get_request_context_hybrid),
                     db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Switch the module on in this workspace and mint its key; 409 with the reason when it may not be."""
    state = module_state_or_404(db, ctx, module_id)
    try:
        switched = switch_on(db, _actor(db, ctx), state.package, body.scopes)
    except PackageGone:
        raise HTTPException(status_code=NOT_FOUND, detail=UNKNOWN_MODULE) from None
    except SwitchRefused as refused:
        raise HTTPException(status_code=CONFLICT, detail=refused.message) from None
    return {"module": module_row(db, ctx, switched.state),
            "key": switched.key.as_answer() if switched.key is not None else None}


@router.post("/{module_id}/off", dependencies=[Depends(require_workspace_permission(MANAGE))])
def switch_module_off(module_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                      db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Switch the module off in this workspace and revoke its key; 409 while a module that needs it is on.
    With no readable package, the workspace's row is switched off and its keys revoked (``{"module": null}``)."""
    state = module_state(db, ctx, module_id)
    if state is None:
        if not (is_module_id(module_id) and switch_off_without_package(db, _actor(db, ctx), module_id)):
            raise HTTPException(status_code=NOT_FOUND, detail=UNKNOWN_MODULE)
        return {"module": None}
    try:
        after = switch_off(db, _actor(db, ctx), state.package)
    except SwitchRefused as refused:
        raise HTTPException(status_code=CONFLICT, detail=refused.message) from None
    return {"module": module_row(db, ctx, after)}


@router.post("/{module_id}/key/rotate",
             dependencies=[Depends(require_workspace_permission(MANAGE)), Depends(STEP_UP)])
def rotate_module_key(module_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                      db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Rotate the module's service key without switching it off, keeping the previous key active for overlap."""
    state = module_state_or_404(db, ctx, module_id)
    try:
        rotated = rotate_key(db, _actor(db, ctx), state.package)
    except PackageGone:
        raise HTTPException(status_code=NOT_FOUND, detail=UNKNOWN_MODULE) from None
    except KeyRotationRefused as refused:
        raise HTTPException(status_code=CONFLICT, detail=refused.message) from None
    return {"module": module_row(db, ctx, rotated.state), "key": rotated.key.as_answer()}


@router.post("/{module_id}/key/revoke-previous", dependencies=[Depends(require_workspace_permission(MANAGE))])
def revoke_previous_module_key(module_id: str, body: Optional[RevokePreviousKeyBody] = Body(default=None),
                               ctx: RequestContext = Depends(get_request_context_hybrid),
                               db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Revoke the module's previous overlap key(s) while keeping its newest active service key."""
    state = module_state_or_404(db, ctx, module_id)
    try:
        revoked = revoke_previous_keys(
            db, _actor(db, ctx), state.package,
            expected_previous_key_id=body.previous_key_id if body is not None else None,
        )
    except PackageGone:
        raise HTTPException(status_code=NOT_FOUND, detail=UNKNOWN_MODULE) from None
    except KeyRotationRefused as refused:
        raise HTTPException(status_code=CONFLICT, detail=refused.message) from None
    return {"module": module_row(db, ctx, revoked.state), "revoked_count": revoked.revoked_count}


@router.post("/{module_id}/install-request", dependencies=[Depends(require_workspace_permission(MANAGE))])
def request_module_install(module_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                           db: Session = Depends(get_db)) -> Dict[str, Any]:
    """File one ticket asking for the module, or answer the open one; 409 for a module that can't be asked for."""
    state = module_state_or_404(db, ctx, module_id)
    try:
        filed = request_install(db, ctx, _actor(db, ctx), state)
    except InstallRequestRefused as refused:
        raise HTTPException(status_code=CONFLICT, detail=refused.message) from None
    return filed.as_answer()


@router.post("/{module_id}/defaults/{kind}/{key}/replace",
             dependencies=[Depends(require_workspace_permission(MANAGE)), Depends(STEP_UP)])
def replace_module_default(module_id: str, key: str, kind: str = Path(..., pattern=REPLACEABLE_KINDS),
                           ctx: RequestContext = Depends(get_request_context_hybrid),
                           db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Replace this workspace's copy of the module's agent or Playbook with its newer default; 409 with the reason
    when there is none."""
    module_state_or_404(db, ctx, module_id)
    try:
        replaced = replace_with_default(db, _actor(db, ctx), module_id, kind, key)
    except DefaultRefused as refused:
        raise HTTPException(status_code=CONFLICT, detail=refused.message) from None
    details = replaced.as_dict()
    return {"module": module_row(db, ctx, module_state_or_404(db, ctx, module_id)),
            "replaced": {"kind": kind, "key": key, "copy_id": details["copy_id"],
                         "from_version": details["copy_version"], "to_version": details["new_version"],
                         "fields": [change["field"] for change in details["fields"]],
                         "added": [dict(item) for item in replaced.added]}}
