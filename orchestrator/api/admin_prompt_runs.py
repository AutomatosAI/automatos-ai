"""PRD-294 §4.5 (US-203): a stored prompt's test runs, for a system admin.

Routes (prefix ``/api/admin/prompts``):

==============================================  ===================================================
``GET    /{prompt_id}/runs/estimate``            what a run of ``version_id`` would do and cost (D13)
``POST   /{prompt_id}/runs``                     start a run of one draft against the live version; 202
``GET    /{prompt_id}/runs``                     the prompt's runs, newest first, without results
``GET    /{prompt_id}/runs/{run_id}``            one run, with each case's result
==============================================  ===================================================

Starting returns at once with the run ``queued``; a job worker runs it (``core/services/prompt_test_runner``).
Read the run until its ``state`` is ``done`` or ``failed``. A run that cannot start is refused with 422 and one
sentence; a second start while one of the prompt's runs is queued or running, 409.

Each run answers who started it by ``users.id`` and by display name (``started_by_name``, null for the system),
the names read in one query for a list (``api.admin_prompts.person_names``).

Who: the rule of ``api/admin_prompts.py`` (PRD-294 §4.4, D19), by the same check: every handler calls
``_require_admin(ctx)`` first, a system admin signed in as a person, never a key. Starting a run stores the
person's ``users.id``. Plain ``def`` handlers over the synchronous session. The prompts are install-wide: no
workspace scopes them; a run's model calls are booked in the workspace the admin acted from.
"""
from __future__ import annotations

from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from api.admin_prompts import _person, _require_admin, _run, person_names
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.system_prompts import (
    PromptRunEstimate,
    PromptRunResponse,
    PromptRunStart,
    PromptRunSummary,
    SystemPromptTestRun,
)
from core.services import prompt_test_runs
from core.services.prompt_run_reads import run_summary, version_numbers

router = APIRouter(prefix="/api/admin/prompts", tags=["Admin Prompts"])

ACCEPTED = 202


def _full(db: Session, run: SystemPromptTestRun) -> PromptRunResponse:
    summary = run_summary(run, version_numbers(db, run.prompt_id), person_names(db, [run.started_by]))
    return PromptRunResponse(**summary.model_dump(), results=list(run.results or []))


@router.get("/{prompt_id}/runs/estimate", response_model=PromptRunEstimate)
def estimate_run(
    prompt_id: UUID,
    version_id: UUID = Query(..., description="The draft a run would test"),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """The cases, the model calls and the models a run would use, and its cost when stored usage gives one."""
    _require_admin(ctx)
    return _run(lambda: prompt_test_runs.estimate_run(db, prompt_id, version_id, ctx.workspace_id))


@router.post("/{prompt_id}/runs", response_model=PromptRunSummary, status_code=ACCEPTED)
def start_run(
    prompt_id: UUID,
    body: PromptRunStart,
    request: Request,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Start testing a draft against the live version; it runs in the background (422 or 409 when it cannot)."""
    _require_admin(ctx)
    who = _person(db, ctx, request)
    run = _run(lambda: prompt_test_runs.start_run(db, prompt_id, body.version_id, who))
    return run_summary(run, version_numbers(db, prompt_id), person_names(db, [run.started_by]))


@router.get("/{prompt_id}/runs", response_model=List[PromptRunSummary])
def list_runs(
    prompt_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """The prompt's runs, newest first, without their per-case results."""
    _require_admin(ctx)
    runs = _run(lambda: prompt_test_runs.list_runs(db, prompt_id))
    numbers = version_numbers(db, prompt_id)
    names = person_names(db, [run.started_by for run in runs])
    return [run_summary(run, numbers, names) for run in runs]


@router.get("/{prompt_id}/runs/{run_id}", response_model=PromptRunResponse)
def read_run(
    prompt_id: UUID,
    run_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """One run: its state, totals and cost, and each case's two answers and checks."""
    _require_admin(ctx)
    return _full(db, _run(lambda: prompt_test_runs.get_run(db, prompt_id, run_id)))
