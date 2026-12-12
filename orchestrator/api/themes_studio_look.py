"""PRD-301 US-105 (§4.8) — Studio's own look: the workspace look, a person's look and the look they see.

==========================================  ======================  ==============================================
``GET /api/themes/studio-look``             member                  ``StudioLookState``: the workspace look and
                                                                    locks, the caller's fields and saved looks,
                                                                    the presets, the fonts, the resolved look and
                                                                    ``mayManage``
``GET /api/themes/studio-look/resolved``    member, paired phone    ``ResolvedStudioLook``, ``private, no-store``
``PUT /api/themes/studio-look/mine``        member                  ``{fields, saved}``, both every time
``PUT /api/themes/studio-look/workspace``   ``workspace:manage``    ``{look, locks}``, both every time; no step-up
                                                                    (D16: a look is not a security setting)
==========================================  ======================  ==============================================

The shapes are ``frontend/lib/studio-look/contract.ts``'s. "Member" is ``require_workspace_permission
("members:read")``, which also admits a paired phone (a ``device`` caller is its bound person in the one
workspace its pairing names: ``core/auth/workspace_permission.py``), as ``GET /api/themes/active`` does for the
phone. Every read and write is scoped to the caller's workspace and own ``users.id`` (``resolve_user_pk``), so
another workspace's look, or another member's, is never reached. Both editions: the local edition's operator is
the owner.

A failing look is 422 ``{"detail": "<one sentence>", "errors": [{code, path, message, pair?}]}`` naming the field
(``colours.light.text``); a body of the wrong shape is FastAPI's own 422 before any look is read. Each write logs
the workspace, the user and the groups that changed, never their values. Plain ``def`` routes over the synchronous
session (AGENTS.md).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.themes.choices import ThemeInstallError
from services.themes.looks import LooksError
from services.themes.studio_look import (
    resolved_studio_look, save_my_studio_look, save_workspace_studio_look, studio_look_state,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/themes", tags=["themes"])

MEMBER = require_workspace_permission("members:read")
MANAGE = require_workspace_permission("workspace:manage")
# The look follows the person and the workspace, so no cache may keep it (as GET /api/themes/mobile/...).
NO_STORE = {"Cache-Control": "private, no-store"}
NO_PERSON = "A Studio look is kept for a signed-in person, and this request has none. Sign in and try again."
NO_WORKSPACE = "Open a workspace first: a Studio look is kept per workspace."


class LocksBody(BaseModel):
    """The groups a manager locks (D8: density and motion can't be)."""

    model_config = ConfigDict(extra="forbid")
    colours: StrictBool
    fonts: StrictBool
    shape: StrictBool


class MyStudioLookBody(BaseModel):
    """``PUT /api/themes/studio-look/mine``: both keys, every time (a save replaces both).

    The look itself is checked by ``services/themes/studio_look_check.py``, field by field.
    """

    model_config = ConfigDict(extra="forbid")
    look_fields: Dict[str, Any] = Field(alias="fields")
    saved: List[Any]


class WorkspaceStudioLookBody(BaseModel):
    """``PUT /api/themes/studio-look/workspace``: both keys; ``look`` null puts the workspace on plain Studio."""

    model_config = ConfigDict(extra="forbid")
    look: Optional[Dict[str, Any]]
    locks: LocksBody


def _refusal(error: LooksError) -> JSONResponse:
    content: dict = {"detail": error.detail}
    if error.errors:
        content["errors"] = error.errors
    return JSONResponse(status_code=error.status, content=content)


def _caller(db: Session, ctx: RequestContext) -> Tuple[UUID, int]:
    """The caller's workspace and own ``users.id``; LooksError when either is missing."""
    workspace_id = getattr(ctx, "workspace_id", None)
    if workspace_id is None:
        raise LooksError(400, NO_WORKSPACE)
    user_id = resolve_user_pk(db, ctx)
    if user_id is None:
        raise LooksError(403, NO_PERSON)
    return UUID(str(workspace_id)), user_id


@router.get("/studio-look")
def get_studio_look(ctx: RequestContext = Depends(MEMBER), db: Session = Depends(get_db)) -> Any:
    """Both layers of the workspace's Studio look as this caller has them, and what they may change."""
    try:
        workspace_id, user_id = _caller(db, ctx)
        return studio_look_state(db, ctx, workspace_id, user_id)
    except LooksError as error:
        return _refusal(error)


@router.get("/studio-look/resolved")
def get_resolved_studio_look(ctx: RequestContext = Depends(MEMBER), db: Session = Depends(get_db)) -> Any:
    """The look this caller sees, with its tokens per tone (null on plain Studio): the first paint and the phone."""
    try:
        workspace_id, user_id = _caller(db, ctx)
        answer = resolved_studio_look(db, workspace_id, user_id)
    except LooksError as error:
        return _refusal(error)
    return JSONResponse(content=answer, headers=NO_STORE)


@router.put("/studio-look/mine")
def put_my_studio_look(
    body: MyStudioLookBody, ctx: RequestContext = Depends(MEMBER), db: Session = Depends(get_db),
) -> Any:
    """Replace the caller's own fields and saved looks; 422 naming the field when the look they'd see fails."""
    try:
        workspace_id, user_id = _caller(db, ctx)
        changed = save_my_studio_look(db, workspace_id, user_id, body.look_fields, body.saved)
    except LooksError as error:
        return _refusal(error)
    logger.info(
        "[StudioLook] workspace %s, user %s: their own look changed (%s)",
        workspace_id, user_id, ", ".join(changed) or "nothing",
    )
    return studio_look_state(db, ctx, workspace_id, user_id)


@router.put("/studio-look/workspace")
def put_workspace_studio_look(
    body: WorkspaceStudioLookBody, ctx: RequestContext = Depends(MANAGE), db: Session = Depends(get_db),
) -> Any:
    """Replace the workspace look and its locks (owners and admins); 422 naming the field for a failing look."""
    try:
        workspace_id, user_id = _caller(db, ctx)
        changed = save_workspace_studio_look(db, workspace_id, user_id, body.look, body.locks.model_dump())
    except LooksError as error:
        return _refusal(error)
    except ThemeInstallError as refusal:
        db.rollback()
        raise HTTPException(status_code=refusal.status_code, detail=refusal.message) from refusal
    logger.info(
        "[StudioLook] workspace %s, user %s: the workspace look changed (%s)",
        workspace_id, user_id, ", ".join(changed) or "nothing",
    )
    return studio_look_state(db, ctx, workspace_id, user_id)


__all__ = ["router"]
