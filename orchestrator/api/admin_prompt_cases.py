"""PRD-294 §4.5 (US-201): a stored prompt's test cases, for a system admin.

Routes (prefix ``/api/admin/prompts``):

==============================================  ===================================================
``GET    /{prompt_id}/cases``                    the prompt's cases, oldest first
``POST   /{prompt_id}/cases``                    add a case; 201. Its input is checked (422)
``PUT    /{prompt_id}/cases/{case_id}``          replace a case with the body; its input is checked
``DELETE /{prompt_id}/cases/{case_id}``          delete a case; 204
==============================================  ===================================================

Who: the rule of ``api/admin_prompts.py`` (PRD-294 §4.4, D19), by the same check: every handler calls
``_require_admin(ctx)`` first, a system admin signed in as a person, never a key. Adding a case stores the
person's ``users.id``. A starter case may be edited or deleted; what deleting it does is in
``core/services/prompt_cases.py`` (it stays deleted). Plain ``def`` handlers over the synchronous session.
The prompts are install-wide: no workspace scopes them.
"""
from __future__ import annotations

from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session

from api.admin_prompts import _person, _require_admin, _run
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.system_prompts import PromptCaseBody, PromptCaseResponse, SystemPromptTestCase
from core.services import prompt_cases

router = APIRouter(prefix="/api/admin/prompts", tags=["Admin Prompts"])

NO_CONTENT = 204


def _case_to_response(case: SystemPromptTestCase) -> PromptCaseResponse:
    return PromptCaseResponse(
        id=str(case.id),
        name=case.name,
        input=dict(case.input or {}),
        must_contain=list(case.must_contain or []),
        must_not_contain=list(case.must_not_contain or []),
        expectation=case.expectation,
        seeded=case.seeded_as is not None,
        created_by=case.created_by,
        created_at=case.created_at.isoformat(),
        updated_at=case.updated_at.isoformat(),
    )


@router.get("/{prompt_id}/cases", response_model=List[PromptCaseResponse])
def list_cases(
    prompt_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """The prompt's test cases, oldest first."""
    _require_admin(ctx)
    return [_case_to_response(case) for case in _run(lambda: prompt_cases.list_cases(db, prompt_id))]


@router.post("/{prompt_id}/cases", response_model=PromptCaseResponse, status_code=201)
def add_case(
    prompt_id: UUID,
    body: PromptCaseBody,
    request: Request,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Add a case. An input name the prompt does not take is refused (422); a name in use, 409."""
    _require_admin(ctx)
    who = _person(db, ctx, request)
    return _case_to_response(_run(lambda: prompt_cases.add_case(db, prompt_id, body, who.user_id)))


@router.put("/{prompt_id}/cases/{case_id}", response_model=PromptCaseResponse)
def edit_case(
    prompt_id: UUID,
    case_id: UUID,
    body: PromptCaseBody,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Replace a case with the body, starter cases included; checked as when it is added."""
    _require_admin(ctx)
    return _case_to_response(_run(lambda: prompt_cases.edit_case(db, prompt_id, case_id, body)))


@router.delete("/{prompt_id}/cases/{case_id}", status_code=NO_CONTENT)
def delete_case(
    prompt_id: UUID,
    case_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Delete a case. A starter case stays deleted: the seed never writes it again."""
    _require_admin(ctx)
    _run(lambda: prompt_cases.delete_case(db, prompt_id, case_id))
    return Response(status_code=NO_CONTENT)
