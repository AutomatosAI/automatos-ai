"""PRD-320 US-107: workflows, their versions and their pictures, and starting a run.

Saving and starting need the permissions that a Playbook's do, and a person (rule 1). The old ``/api/workflows`` is something else."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Path, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.workflow_errors import said_plainly
from core.auth.a_person import only_a_person, require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.workflow_engine import by_itself, examples, start, store, views
from services.workflow_engine.checks import checks_here
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.spec import MAX_BYTES
from services.workflow_engine.origin import kept_elsewhere
from services.workflow_engine.picture import draw

router = APIRouter(prefix="/api/workflow-definitions", tags=["workflows"])

MAX_NOTE, MAX_PATH, MAX_FILES = 500, 300, 100
READ, CREATE, UPDATE, RUN = (Depends(require_workspace_permission(f"playbooks:{what}")) for what in (
    "read", "create", "update", "execute"))


class File(BaseModel):
    source: str = Field(..., max_length=MAX_BYTES)


class NewFile(File):
    note: Optional[str] = Field(None, max_length=MAX_NOTE)


class NextVersion(NewFile):
    based_on: int = Field(..., ge=1, description="The version this change was made to")


class LoadedFile(File):
    path: str = Field(..., min_length=1, max_length=MAX_PATH)


class Files(BaseModel):
    files: List[LoadedFile] = Field(..., min_length=1, max_length=MAX_FILES)
    dry_run: bool = Field(True, description="Say what would happen, and save nothing")


class Case(File):
    given: Dict[str, Any] = Field(default_factory=dict, description="A value for each fact or answer that a rule looks at, by its path")


class Start(BaseModel):
    facts: Dict[str, Any] = Field(default_factory=dict)
    version: Optional[int] = Field(None, ge=1)


@router.get("", dependencies=[READ])
def list_workflows(
    archived: bool = Query(False), ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """This workspace's workflows, the examples it can start from, and why this caller can only look, when they can."""
    return {"workflows": views.workflows(db, ctx.workspace_id, archived=archived), "examples": examples.offered(),
            "only_looking": only_a_person() if the_person(db, ctx) is None else None,
            "kept_elsewhere": kept_elsewhere(db, ctx.workspace_id)}


@router.post("", status_code=201, dependencies=[CREATE])
def create_workflow(
    body: NewFile, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    with said_plainly():
        saved = store.create(db, ctx.workspace_id, body.source, saved_by=person, note=body.note)
        db.commit()
    return {"id": str(saved.definition_id), "version": saved.version}


@router.post("/picture", dependencies=[READ])
def draw_a_file(body: File, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """The picture of a file that is not saved, or what is wrong with it and on which line."""
    checks = checks_here(db, ctx.workspace_id)
    try:
        return {"picture": draw(parse(body.source, checks).body, checks), "problem": None}
    except BadWorkflow as problem:
        return {"picture": None, "problem": {"message": problem.message, "line": problem.line}}


@router.post("/path", dependencies=[READ])
def follow_a_case(body: Case, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """What if: the steps that run when the rules see these values, and the questions that matter on the way."""
    checks = checks_here(db, ctx.workspace_id)
    with said_plainly():
        return views.path(parse(body.source, checks).body, checks, body.given)


@router.post("/load", dependencies=[CREATE, UPDATE])
def load_files(
    body: Files, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Make the saved workflows match these files: all of them, or none if one is wrong."""
    with said_plainly():
        good, results = store.load(db, ctx.workspace_id, [(one.path, one.source) for one in body.files], saved_by=person,
                                   dry_run=body.dry_run)
    if good and not body.dry_run:
        db.commit()
    return {"good": good, "saved": good and not body.dry_run, "files": results}


@router.get("/{definition_id}", dependencies=[READ])
def read_workflow(
    definition_id: UUID, version: Optional[int] = Query(None, ge=1), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    with said_plainly():
        return views.workflow(db, ctx.workspace_id, definition_id, version, viewer=the_person(db, ctx))


@router.post("/{definition_id}/versions", status_code=201, dependencies=[UPDATE])
def save_a_version(
    definition_id: UUID, body: NextVersion, person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """Save a change to one version as the next. 409 when someone saved a newer one meanwhile."""
    with said_plainly():
        saved = store.save(db, ctx.workspace_id, definition_id, body.source, saved_by=person, based_on=body.based_on, note=body.note)
        db.commit()
    return {"id": str(saved.definition_id), "version": saved.version}


@router.post("/{definition_id}/versions/{version}/let-run", dependencies=[UPDATE])
def let_a_version_run(
    definition_id: UUID, version: int = Path(..., ge=1), person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """The yes that a version needs before it runs, when it can change something outside. 409 from the person who wrote it."""
    with said_plainly():
        store.let_run(db, ctx.workspace_id, definition_id, version, person)
        db.commit()
    return {"id": str(definition_id), "version": version}


@router.post("/{definition_id}/archive", dependencies=[UPDATE])
def archive_workflow(
    definition_id: UUID, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """It starts no new run. Its runs go on, and its versions stay."""
    return _set_archived(db, ctx, definition_id, True, person)


@router.post("/{definition_id}/restore", dependencies=[UPDATE])
def restore_workflow(
    definition_id: UUID, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    return _set_archived(db, ctx, definition_id, False, person)


@router.post("/{definition_id}/runs", status_code=201, dependencies=[RUN])
def start_a_run(
    definition_id: UUID, body: Start, person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    with said_plainly():
        run = start.start(db, ctx.workspace_id, definition_id, body.facts, start.Starter(person, str(ctx.user.id)), version=body.version)
        db.commit()
    return views.run_row(run)


@router.post("/{definition_id}/turn-on", status_code=201, dependencies=[RUN])
def turn_on_what_starts_it(
    definition_id: UUID, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """From now on it starts by itself, as its file says, in the name of whoever turns it on. The secret of a signed call is shown this once."""
    with said_plainly():
        made, secret = by_itself.turn_on(db, ctx.workspace_id, definition_id, by=person)
        db.commit()
    return {"id": str(made.id), "address": f"/api/workflow-calls/{made.id}" if secret else None, "secret": secret}


@router.post("/{definition_id}/turn-off", dependencies=[RUN])
def turn_off_what_starts_it(
    definition_id: UUID, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Only a person starts it from now on. The runs that are open go on."""
    with said_plainly():
        by_itself.turn_off(db, ctx.workspace_id, definition_id, by=person)
        db.commit()
    return {"id": str(definition_id)}


def _set_archived(db: Session, ctx: RequestContext, definition_id: UUID, archived: bool, person: int) -> Dict[str, Any]:
    with said_plainly():
        found = store.set_archived(db, ctx.workspace_id, definition_id, archived, by=person)
        db.commit()
    return {"id": str(found.id), "archived": archived}
