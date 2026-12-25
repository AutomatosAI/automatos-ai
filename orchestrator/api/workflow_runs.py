"""PRD-320 US-107: a workflow's runs. Read one, answer what it asks, pause it and stop it.

Anyone who may read Playbooks reaches a card's routes, because a workflow can name a viewer. The card says whose answer counts."""
from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Optional
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.workflow_errors import said_plainly
from core.auth.a_person import require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import SessionLocal, get_db
from services.workflow_engine import answers, control, notices, views

router = APIRouter(prefix="/api/workflow-runs", tags=["workflows"])

READ, RUN = (Depends(require_workspace_permission(f"playbooks:{what}")) for what in ("read", "execute"))


class Answer(BaseModel):
    answer: Literal["yes", "no", "done", "happened", "did_not"]
    values: Dict[str, Any] = Field(default_factory=dict, description="What a step asks a person to enter")
    reason: Optional[str] = Field(None, max_length=answers.MAX_REASON)
    not_an_author: bool = Field(default=False, description="Confirmation that approver is not an unlinked author")


class StandIn(BaseModel):
    person: int
    reason: str = Field(..., min_length=1, max_length=answers.MAX_REASON)


@router.get("", dependencies=[READ])
def list_runs(
    state: Literal["open", "ended"] = Query("open"), workflow: Optional[UUID] = Query(None), limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0), ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """Open runs, the longest wait first, or ended ones, the latest first."""
    return {"runs": views.runs(db, ctx.workspace_id, definition_id=workflow, is_open=state == "open", limit=limit, offset=offset)}


@router.get("/{run_id}", dependencies=[READ])
def read_run(run_id: UUID, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    return _view(db, ctx, run_id)


@router.post("/{run_id}/pause", dependencies=[RUN])
def pause_run(
    run_id: UUID, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    return _control(control.pause, db, ctx, run_id, person)


@router.post("/{run_id}/resume", dependencies=[RUN])
def resume_run(
    run_id: UUID, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    return _control(control.resume, db, ctx, run_id, person)


@router.post("/{run_id}/stop", dependencies=[RUN])
def stop_run(
    run_id: UUID, after: BackgroundTasks, person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """What it has already changed outside stays changed: ``changed`` in the run says what."""
    with said_plainly():
        moved = control.stop(db, ctx.workspace_id, run_id, person)
        db.commit()
    after.add_task(notices.send, SessionLocal, moved)
    return _view(db, ctx, run_id)


@router.post("/{run_id}/cards/{card_id}/answer", dependencies=[READ])
def answer_card(
    run_id: UUID, card_id: int, body: Answer, person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    with said_plainly():
        answers.answer(
            db, ctx.workspace_id, card_id, person, body.answer,
            run_id=run_id, values=body.values, reason=body.reason, not_an_author=body.not_an_author,
        )
        db.commit()
    return _view(db, ctx, run_id)


@router.post("/{run_id}/cards/{card_id}/take-back", dependencies=[READ])
def take_back_a_yes(
    run_id: UUID, card_id: int, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    with said_plainly():
        answers.take_back(db, ctx.workspace_id, card_id, person, run_id=run_id)
        db.commit()
    return _view(db, ctx, run_id)


@router.post("/{run_id}/cards/{card_id}/stand-in", dependencies=[READ])
def name_a_stand_in(
    run_id: UUID, card_id: int, body: StandIn, person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
):
    """An owner or admin lets someone else answer for a named person who is away."""
    with said_plainly():
        answers.name_stand_in(db, ctx.workspace_id, card_id, person, body.person, body.reason, run_id=run_id)
        db.commit()
    return _view(db, ctx, run_id)


def _control(change: Callable[..., Any], db: Session, ctx: RequestContext, run_id: UUID, person: int) -> Dict[str, Any]:
    with said_plainly():
        change(db, ctx.workspace_id, run_id, person)
        db.commit()
    return _view(db, ctx, run_id)


def _view(db: Session, ctx: RequestContext, run_id: UUID) -> Dict[str, Any]:
    with said_plainly():
        return views.run(db, ctx.workspace_id, run_id, the_person(db, ctx))
