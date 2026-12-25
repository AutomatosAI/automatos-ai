"""PRD-320 US-405: a workspace keeps its workflows in a repository, and a person loads them from there."""
from __future__ import annotations

from typing import Any, Dict, Optional
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from api.workflow_errors import said_plainly
from core.auth.a_person import require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.workflow_engine import people, repository, store
from services.workflow_engine.origin import Repository, repository_of

router = APIRouter(prefix="/api/workflow-repository", tags=["workflows"])

MANAGES = "workspace:manage"
READ, CREATE, UPDATE, MANAGE = (Depends(require_workspace_permission(what)) for what in ("playbooks:read", "playbooks:create", "playbooks:update", MANAGES))


class Where(BaseModel):
    repo: str = Field(..., max_length=200, description="owner/name")
    branch: str = Field("main", max_length=200)
    folder: str = Field("", max_length=300, description="Every .yaml file in it and below it is a workflow")


class Looked(BaseModel):
    commit: str = Field(..., pattern="^[0-9a-f]{40}$", description="The commit that was looked at")


@router.get("", dependencies=[READ])
def read_where(ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Where this workspace keeps its workflows, or null when that is here, and whether the reader may change it."""
    may = people.People(people.members_of(db, ctx.workspace_id), {}).may(the_person(db, ctx), MANAGES)
    return {"repository": repository_of(db, ctx.workspace_id), "may": may}


@router.put("", dependencies=[MANAGE])
def keep_them_in_a_repository(
    body: Where, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """From now on the files are written there, and only read here."""
    with said_plainly():
        kept = repository.keep_in(db, ctx.workspace_id, body.repo, body.branch, body.folder, by=person)
        db.commit()
    return {"repository": kept}


@router.delete("", dependencies=[MANAGE])
def keep_them_here(
    person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    with said_plainly():
        repository.keep_here(db, ctx.workspace_id, by=person)
        db.commit()
    return {"repository": None}


@router.post("/look", dependencies=[CREATE, UPDATE])
async def look_what_would_change(
    person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """What loading the newest commit would do. It saves nothing."""
    return await _read_and_load(db, ctx.workspace_id, person, None)


@router.post("/load", dependencies=[CREATE, UPDATE])
async def load_what_was_looked_at(
    body: Looked, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """Load the commit that was looked at: every file of it, or none when one is wrong. 409 when the branch has a newer one by now."""
    return await _read_and_load(db, ctx.workspace_id, person, body.commit)


async def _read_and_load(db: Session, workspace_id: UUID, person: int, commit: Optional[str]) -> Dict[str, Any]:
    with said_plainly():
        where = await run_in_threadpool(_where, db, workspace_id)
        files = await repository.read(workspace_id, where, commit)
        return await run_in_threadpool(_load, db, workspace_id, person, files, commit is None)


def _where(db: Session, workspace_id: UUID) -> Repository:
    where = repository_of(db, workspace_id)
    db.rollback()  # GitHub is asked next, and no transaction is held meanwhile
    if where is None:
        raise repository.NotLikeThis("This workspace does not keep its workflows in a repository.")
    return where


def _load(db: Session, workspace_id: UUID, person: int, read: repository.Read, dry_run: bool) -> Dict[str, Any]:
    if repository_of(db, workspace_id) != read.where:
        raise repository.Moved("Somebody has just changed where this workspace keeps its workflows. Look again.")
    good, results = store.load(db, workspace_id, read.files, saved_by=person, dry_run=dry_run, origin=read.origin())
    if good and not dry_run:
        db.commit()
    return {"commit": read.commit, "good": good, "saved": good and not dry_run, "files": results}
