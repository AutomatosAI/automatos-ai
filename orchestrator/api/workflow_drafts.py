"""PRD-320 US-201, US-202 and US-206: proposed changes to workflows. Read what one changes, save it, throw it away, or make one by
changing a value on the picture.

Saving needs a person, as every version does (rule 1). No tool and no server key reaches it."""
from __future__ import annotations

from typing import List, Optional, Union
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field, StrictBool, StrictFloat, StrictInt, StrictStr
from sqlalchemy.orm import Session

from api.workflow_errors import said_plainly
from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.pdlc.approvals import get_approval_policy
from services.workflow_engine import drafts, store, views
from services.workflow_engine.checks import checks_here
from services.workflow_engine.format.edit import CannotEdit, change, editable
from services.workflow_engine.format.reader import read
from services.workflow_engine.format.spec import MAX_TEXT

router = APIRouter(prefix="/api/workflow-drafts", tags=["workflows"])

READ, CREATE, UPDATE = (Depends(require_workspace_permission(f"playbooks:{what}")) for what in ("read", "create", "update"))
MAX_EDITS, MAX_DEPTH = 50, 24
Key = Union[StrictInt, StrictStr]


class Edit(BaseModel):
    path: List[Key] = Field(..., min_length=1, max_length=MAX_DEPTH, description="Where the value is, as the workflow's ``edits`` give it")
    value: Union[StrictBool, StrictInt, StrictFloat, StrictStr]


class Edits(BaseModel):
    """Values to change, in one version or in an open draft."""

    workflow: Optional[UUID] = None
    based_on: Optional[int] = Field(None, ge=1, description="The version that was on the screen")
    draft: Optional[UUID] = None
    edits: List[Edit] = Field(..., min_length=1, max_length=MAX_EDITS)
    note: Optional[str] = Field(None, max_length=MAX_TEXT)


@router.get("", dependencies=[READ])
def list_drafts(
    workflow: Optional[UUID] = Query(None), ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """The open drafts, the latest first."""
    return {"drafts": [views.draft_row(one) for one in drafts.drafts(db, ctx.workspace_id, workflow)]}


@router.post("", status_code=201, dependencies=[UPDATE])
def change_values(
    body: Edits, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Change some values, and keep the rest of the file to the letter. It makes a draft."""
    with said_plainly():
        text, based_on = _start_from(db, ctx, body)
        checks = checks_here(db, ctx.workspace_id)
        policy_info = get_approval_policy(db, ctx.workspace_id)
        initial_locked = {
            tuple(one["path"]): one.get("lock_reason") or "Locked by organisation policy."
            for some in editable(
                read(text)[0],
                checks=checks,
                org_lock=policy_info["org_lock"],
                workspace_policy=policy_info["policy"],
                has_explicit_policy=not policy_info["is_default"],
            ).values()
            for one in some
            if one.get("locked")
        }
        for one in body.edits:
            target = tuple(one.path)
            if target in initial_locked and one.value is True:
                raise CannotEdit(initial_locked[target])
            text = change(
                text,
                target,
                one.value,
                checks=checks,
                org_lock=policy_info["org_lock"],
                workspace_policy=policy_info["policy"],
                has_explicit_policy=not policy_info["is_default"],
            )
        made = drafts.make(db, ctx.workspace_id, text, made_for=person, by_auto=False, definition_id=body.workflow,
                           based_on=based_on, note=body.note, replaces=body.draft)
        db.commit()
        return views.draft(db, ctx.workspace_id, made.id)


@router.get("/{draft_id}", dependencies=[READ])
def read_draft(draft_id: UUID, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """What it changes: the picture of both, the list in words, and each way in which it asks for less."""
    with said_plainly():
        return views.draft(db, ctx.workspace_id, draft_id)


@router.post("/{draft_id}/save", status_code=201, dependencies=[CREATE, UPDATE])
def save_draft(
    draft_id: UUID, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Make it the next version. 409 when it is not open any more, or when someone saved a newer version meanwhile."""
    with said_plainly():
        saved = drafts.save(db, ctx.workspace_id, draft_id, person)
        db.commit()
    return {"id": str(saved.definition_id), "version": saved.version}


@router.post("/{draft_id}/throw-away", dependencies=[UPDATE])
def throw_draft_away(
    draft_id: UUID, _person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    with said_plainly():
        found = drafts.throw_away(db, ctx.workspace_id, draft_id)
        db.commit()
    return views.draft_row(found)


def _start_from(db: Session, ctx: RequestContext, body: Edits) -> tuple[str, Optional[int]]:
    if body.draft is not None:
        found = drafts.draft(db, ctx.workspace_id, body.draft)
        return found.source, found.based_on
    if body.workflow is None:
        raise store.NotFound("Say which workflow, or which draft.")
    shown = store.version(db, store.definition(db, ctx.workspace_id, body.workflow), body.based_on)
    return shown.source, shown.version
