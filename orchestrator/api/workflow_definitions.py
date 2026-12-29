"""PRD-320 US-107: workflows, their versions and their pictures, and starting a run.

Saving and starting need the permissions that a Playbook's do, and a person (rule 1). The old ``/api/workflows`` is something else."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import time
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.widgets.rate_limit import RateLimitStore
from api.workflow_errors import said_plainly
from config import config
from core.auth.a_person import only_a_person, require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.step_up import check_step_up, require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.workflow_engine import by_itself, examples, start, store, views, webhook_deliveries
from services.workflow_engine.checks import checks_here
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.spec import MAX_BYTES
from services.workflow_engine.origin import kept_elsewhere
from services.workflow_engine.picture import draw

router = APIRouter(prefix="/api/workflow-definitions", tags=["workflows"])

MAX_NOTE, MAX_PATH, MAX_FILES = 500, 300, 100
SECRET_RATE_LIMIT, SECRET_RATE_WINDOW = 5, 3600
_secret_rate_store = RateLimitStore()
READ, CREATE, UPDATE, RUN = (Depends(require_workspace_permission(f"playbooks:{what}")) for what in (
    "read", "create", "update", "execute"))
MANAGE = Depends(require_workspace_permission("workspace:manage"))
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
_STEP_UP = Depends(STEP_UP)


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


class TurnOnBody(BaseModel):
    secret: Optional[str] = Field(None, max_length=1024)
    signature_profile: Optional[str] = Field(None, max_length=32)


class SetSecretBody(BaseModel):
    secret: str = Field(..., min_length=1, max_length=1024)
    signature_profile: Optional[str] = Field(None, max_length=32)


class RotateSecretBody(BaseModel):
    secret: Optional[str] = Field(None, max_length=1024)
    grace_minutes: int = Field(0, ge=0, le=1440)


class ReplayBody(BaseModel):
    override_fields: Optional[Dict[str, Any]] = None


class WebhookTestBody(BaseModel):
    payload: Dict[str, Any] = Field(default_factory=dict)
    headers: Optional[Dict[str, str]] = None


def _limit_secret_change(workspace_id: UUID) -> None:
    allowed, _lim, _rem, reset = _secret_rate_store.check(
        f"workflow_webhook_secret:{workspace_id}", SECRET_RATE_LIMIT, SECRET_RATE_WINDOW,
        label="workflow webhook secret rate limiter",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Webhook secrets can be changed {SECRET_RATE_LIMIT} times an hour per workspace. Try again later.",
            headers={"Retry-After": str(reset)},
        )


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


@router.get("/triggers", dependencies=[READ])
def list_workflow_triggers(
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """Trigger summary rows for all active workflows in this workspace."""
    return {"triggers": by_itself.list_triggers(db, ctx.workspace_id)}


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
    definition_id: UUID, body: Optional[TurnOnBody] = None, person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """From now on it starts by itself, as its file says, in the name of whoever turns it on. An auto-generated secret is shown this once."""
    if body is not None and body.secret is not None:
        check_step_up(ctx, config.STEP_UP_MAX_AGE_MINUTES, time.time())
    with said_plainly():
        made, secret = by_itself.turn_on(
            db, ctx.workspace_id, definition_id, by=person,
            secret=body.secret if body else None,
            signature_profile=body.signature_profile if body else None,
        )
        db.commit()
    return {
        "id": str(made.id),
        "address": f"/api/workflow-calls/{made.id}" if made.sort == "webhook" else None,
        "secret": secret,
        "secret_configured": bool(made.secret_encrypted),
        "signature_profile": made.signature_profile if made.sort == "webhook" else None,
    }


@router.post("/{definition_id}/webhook/set-secret", dependencies=[MANAGE, _STEP_UP])
def set_webhook_secret(
    definition_id: UUID, body: SetSecretBody, person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """Set a vendor-supplied webhook signing secret (never echoed back)."""
    _limit_secret_change(ctx.workspace_id)
    with said_plainly():
        row = by_itself.set_webhook_secret(
            db, ctx.workspace_id, definition_id, by=person,
            secret=body.secret, signature_profile=body.signature_profile,
        )
        db.commit()
    return {"ok": True, "signature_profile": row.signature_profile, "secret_configured": True, "secret": None, "grace_expires_at": None}


@router.post("/{definition_id}/webhook/rotate-secret", dependencies=[MANAGE, _STEP_UP])
def rotate_webhook_secret(
    definition_id: UUID, body: Optional[RotateSecretBody] = None, person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """Rotate the webhook signing secret with an optional grace window (0..1440 min)."""
    _limit_secret_change(ctx.workspace_id)
    with said_plainly():
        row, shown_once = by_itself.rotate_webhook_secret(
            db, ctx.workspace_id, definition_id, by=person,
            secret=body.secret if body else None,
            grace_minutes=body.grace_minutes if body else 0,
        )
        db.commit()
    return {
        "ok": True,
        "signature_profile": row.signature_profile,
        "secret_configured": True,
        "secret": shown_once,
        "grace_expires_at": row.previous_secret_expires_at.isoformat() if row.previous_secret_expires_at else None,
    }


@router.get("/{definition_id}/webhook/deliveries", dependencies=[MANAGE])
def list_webhook_deliveries(
    definition_id: UUID, limit: int = Query(50, ge=1, le=100), outcome: Optional[str] = Query(None, max_length=32),
    _person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Redacted inbound webhook delivery receipts for this workflow."""
    with said_plainly():
        deliveries = webhook_deliveries.list_deliveries(db, ctx.workspace_id, definition_id, limit=limit, outcome=outcome)
    return {"deliveries": deliveries}


@router.post("/{definition_id}/webhook/deliveries/{delivery_id}/replay", dependencies=[MANAGE])
def replay_webhook_delivery(
    definition_id: UUID, delivery_id: UUID, body: Optional[ReplayBody] = None,
    person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Replay a stored failed delivery under ``WorkflowStart.turned_on_by``."""
    with said_plainly():
        run, delivery = webhook_deliveries.replay_delivery(
            db, ctx.workspace_id, definition_id, delivery_id, actor_id=person,
            override_fields=body.override_fields if body else None,
        )
        db.commit()
    return {"ok": True, "run_id": str(run.id), "delivery_id": str(delivery.id)}


@router.post("/{definition_id}/webhook/test", dependencies=[MANAGE])
def test_webhook_delivery(
    definition_id: UUID, body: WebhookTestBody, _person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """Dry-run webhook fact mapping + ``transform`` + ``when:`` simulation with zero side effects."""
    with said_plainly():
        return webhook_deliveries.test_webhook(
            db, ctx.workspace_id, definition_id, payload=body.payload, headers=body.headers,
        )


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
