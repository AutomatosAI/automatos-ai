"""A workspace's own prompts: their test cases and test runs (PRD-307 §4.3).

Routes (prefix ``/api/workspace-prompts/{target_kind}/{target_id}``, as ``api/workspace_prompts.py``):

==============================  =======================================================================
``GET    /cases``                the prompt's test cases, oldest first
``POST   /cases``                add a case; 201
``PUT    /cases/{case_id}``      replace a case
``DELETE /cases/{case_id}``      delete a case; 204
``GET    /runs/estimate``        what a run of ``version_id`` would do and cost
``POST   /runs``                 start testing a draft against the words in use; 202
``GET    /runs``                 the prompt's runs, newest first, without results
``GET    /runs/{run_id}``        one run, with each case's result
==============================  =======================================================================

A run is made in the background (``services/workspace_prompts/runner.py``) and paid by the workspace, inside its
spending limits. Who may read, change and run is ``api/workspace_prompts.py``'s rule.
"""
from __future__ import annotations

from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from api.admin_prompts import _run
from api.workspace_prompts import NO_CONTENT, PREFIX, the_person, the_prompt, the_prompt_to_change
from core.database.database import get_db
from core.models.system_prompts import (
    PromptCaseBody, PromptCaseResponse, PromptRunEstimate, PromptRunResponse, PromptRunStart, PromptRunSummary,
)
from services.workspace_prompts import cases, reads, runs
from services.workspace_prompts.versions import Prompt

router = APIRouter(prefix=PREFIX, tags=["Workspace Prompts"])

ACCEPTED = 202


@router.get("/cases", response_model=List[PromptCaseResponse])
def list_cases(prompt: Prompt = Depends(the_prompt), db: Session = Depends(get_db)):
    """The prompt's test cases, oldest first."""
    return _run(lambda: [reads.case_response(case) for case in cases.list_cases(db, prompt)])


@router.post("/cases", response_model=PromptCaseResponse, status_code=201)
def add_case(
    body: PromptCaseBody,
    prompt: Prompt = Depends(the_prompt_to_change),
    person: Optional[int] = Depends(the_person),
    db: Session = Depends(get_db),
):
    """Add a case. One that does not give exactly what the prompt reads is refused (422); a name in use, 409."""
    return _run(lambda: reads.case_response(cases.add_case(db, prompt, body, person)))


@router.put("/cases/{case_id}", response_model=PromptCaseResponse)
def edit_case(
    case_id: UUID,
    body: PromptCaseBody,
    prompt: Prompt = Depends(the_prompt_to_change),
    db: Session = Depends(get_db),
):
    """Replace a case with the body; checked as when it is added."""
    return _run(lambda: reads.case_response(cases.edit_case(db, prompt, case_id, body)))


@router.delete("/cases/{case_id}", status_code=NO_CONTENT)
def delete_case(case_id: UUID, prompt: Prompt = Depends(the_prompt_to_change), db: Session = Depends(get_db)):
    """Delete a case. The runs that ran it keep their results."""
    _run(lambda: cases.delete_case(db, prompt, case_id))
    return Response(status_code=NO_CONTENT)


@router.get("/runs/estimate", response_model=PromptRunEstimate)
def estimate_run(
    version_id: UUID = Query(..., description="The draft a run would test"),
    prompt: Prompt = Depends(the_prompt),
    db: Session = Depends(get_db),
):
    """The cases, the model calls and the models a run would use, and its cost when stored usage gives one."""
    return _run(lambda: runs.estimate_run(db, prompt, version_id))


@router.post("/runs", response_model=PromptRunSummary, status_code=ACCEPTED)
def start_run(
    body: PromptRunStart,
    prompt: Prompt = Depends(the_prompt_to_change),
    person: Optional[int] = Depends(the_person),
    db: Session = Depends(get_db),
):
    """Start testing a draft against the words in use; it runs in the background (422 or 409 when it cannot)."""
    return _run(lambda: reads.run_summaries(db, prompt, [runs.start_run(db, prompt, body.version_id, person)])[0])


@router.get("/runs", response_model=List[PromptRunSummary])
def list_runs(prompt: Prompt = Depends(the_prompt), db: Session = Depends(get_db)):
    """The prompt's runs, newest first, without their per-case results."""
    return _run(lambda: reads.run_summaries(db, prompt, runs.list_runs(db, prompt)))


@router.get("/runs/{run_id}", response_model=PromptRunResponse)
def read_run(run_id: UUID, prompt: Prompt = Depends(the_prompt), db: Session = Depends(get_db)):
    """One run: its state, totals and cost, and each case's two answers and checks."""
    return _run(lambda: reads.full_run(db, prompt, run_id))
