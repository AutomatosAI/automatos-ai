"""A workspace's own prompts: their versions (PRD-307 §4.3).

Routes (prefix ``/api/workspace-prompts/{target_kind}/{target_id}``):

================================================  ==========================================================
``GET    ""``                                      the words in use, and what a test case gives
``GET    /versions``                               its versions, newest first, each with its latest test run
``POST   /versions``                               a new draft; 201. Nothing that is sent changes
``POST   /versions/{version_id}/activate``        Make live: a draft, with a reason
``POST   /rollback``                               an earlier version's words live again, with a reason
``DELETE /versions/{version_id}``                  delete a draft; 204
``GET    /compare``                                two versions and a line diff
``GET    /changes``                                what went live, when, by whom and why
================================================  ==========================================================

``target_kind`` is ``agent_persona`` (``target_id``: an agent's id, or ``auto`` for the workspace's own Auto) or
``playbook_step`` (``<Playbook id>:<step>``). The answers have the shapes of the stored prompts' routes
(``api/admin_prompts.py``); test cases and runs are in ``api/workspace_prompt_tests.py``.

Who: whoever may read or edit the agent or the Playbook (``agents:read`` and ``agents:update``, ``playbooks:read``
and ``playbooks:update``), in their own workspace. Changing Auto's own words needs ``workspace:manage``, as Settings →
Auto does. Plain ``def`` handlers over the synchronous session.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.orm import Session

from api.admin_prompts import _run
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import (
    PERMISSION_MARKER_ATTR, require_workspace_permission, workspace_permission_granted,
)
from core.database.database import get_db
from core.models.system_prompts import (
    PromptChangeResponse, PromptCompareResponse, PromptReason, PromptRollback, PromptVersionCreate, PromptVersionResponse,
)
from core.models.workspace_prompts import AGENT_PERSONA, PLAYBOOK_STEP, WorkspacePromptResponse
from services.workspace_prompts import reads, versions
from services.workspace_prompts.targets import NO_SUCH_KIND
from services.workspace_prompts.versions import Prompt

PREFIX = "/api/workspace-prompts/{target_kind}/{target_id}"
router = APIRouter(prefix=PREFIX, tags=["Workspace Prompts"])

FORBIDDEN, NOT_FOUND, NO_CONTENT = 403, 404, 204
AUTO_PERMISSION = "workspace:manage"
AUTO_IS_SETTINGS = "Only someone who can change this workspace's settings can change Auto's own words."
RESOURCES = {AGENT_PERSONA: "agents", PLAYBOOK_STEP: "playbooks"}


def prompt_permission(action: str) -> Callable:
    """Dependency factory: 403 unless the caller may ``action`` (read, update) the kind of thing the address names;
    404 for a kind there is none of."""
    gates = {kind: require_workspace_permission(f"{resource}:{action}") for kind, resource in RESOURCES.items()}

    def _dep(target_kind: str, request: Request, ctx: RequestContext = Depends(get_request_context_hybrid),
             db: Any = Depends(get_db)) -> RequestContext:
        gate = gates.get(target_kind)
        if gate is None:
            raise HTTPException(status_code=NOT_FOUND, detail=NO_SUCH_KIND)
        return gate(request, ctx=ctx, db=db)

    setattr(_dep, PERMISSION_MARKER_ATTR, " or ".join(f"{resource}:{action}" for resource in RESOURCES.values()))
    return _dep


may_read = prompt_permission("read")
may_update = prompt_permission("update")


def the_prompt(target_kind: str, target_id: str, ctx: RequestContext = Depends(may_read)) -> Prompt:
    """The prompt the address names, in the caller's workspace."""
    return Prompt(ctx.workspace_id, target_kind, target_id)


def the_prompt_to_change(target_kind: str, target_id: str, ctx: RequestContext = Depends(may_update),
                         db: Session = Depends(get_db)) -> Prompt:
    """The prompt the address names, for someone who may change it."""
    prompt = Prompt(ctx.workspace_id, target_kind, target_id)
    if _run(lambda: versions.found(db, prompt)).is_auto and not workspace_permission_granted(db, ctx, AUTO_PERMISSION):
        raise HTTPException(status_code=FORBIDDEN, detail=AUTO_IS_SETTINGS)
    return prompt


def the_person(ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)) -> Optional[int]:
    """The ``users.id`` of whoever is asking; None when the caller is no person of this install."""
    return resolve_user_pk(db, ctx)


@router.get("", response_model=WorkspacePromptResponse)
def read_prompt(prompt: Prompt = Depends(the_prompt), db: Session = Depends(get_db)):
    """The words in use now, and what a test case of them gives."""
    return _run(lambda: reads.read_prompt(db, prompt))


@router.get("/versions", response_model=List[PromptVersionResponse])
def list_versions(prompt: Prompt = Depends(the_prompt), db: Session = Depends(get_db)):
    """The prompt's versions, newest first, each with its latest test run."""
    return _run(lambda: reads.list_versions(db, prompt))


@router.get("/compare", response_model=PromptCompareResponse)
def compare_versions(
    base: Optional[UUID] = Query(None, description="The version compared from; the live one by default"),
    other: Optional[UUID] = Query(None, description="The version compared to; the newest draft by default"),
    prompt: Prompt = Depends(the_prompt),
    db: Session = Depends(get_db),
):
    """Two versions' texts and the lines that differ between them."""
    return _run(lambda: reads.compare(db, prompt, base, other))


@router.get("/changes", response_model=List[PromptChangeResponse])
def list_changes(prompt: Prompt = Depends(the_prompt), db: Session = Depends(get_db)):
    """What went live, when, by whom and why: newest first."""
    return _run(lambda: reads.list_changes(db, prompt))


@router.post("/versions", response_model=PromptVersionResponse, status_code=201)
def create_version(
    body: PromptVersionCreate,
    prompt: Prompt = Depends(the_prompt_to_change),
    person: Optional[int] = Depends(the_person),
    db: Session = Depends(get_db),
):
    """Save a new draft. What the agent or the Playbook sends does not change."""
    return _run(lambda: reads.one_version(
        db, prompt, versions.save_draft(db, prompt, body.content, body.change_note, person)))


@router.post("/versions/{version_id}/activate", response_model=PromptVersionResponse)
def activate_version(
    version_id: UUID,
    body: PromptReason,
    prompt: Prompt = Depends(the_prompt_to_change),
    person: Optional[int] = Depends(the_person),
    db: Session = Depends(get_db),
):
    """Make a draft live, with a reason. Where the install asks for a passing test, a draft without one is refused
    (409)."""
    return _run(lambda: reads.one_version(db, prompt, versions.make_live(db, prompt, version_id, body.reason, person)))


@router.post("/rollback", response_model=PromptVersionResponse)
def rollback_version(
    body: PromptRollback,
    prompt: Prompt = Depends(the_prompt_to_change),
    person: Optional[int] = Depends(the_person),
    db: Session = Depends(get_db),
):
    """Bring an earlier version's words back as a new live version, with a reason."""
    return _run(lambda: reads.one_version(
        db, prompt, versions.roll_back(db, prompt, body.version_id, body.reason, person)))


@router.delete("/versions/{version_id}", status_code=NO_CONTENT)
def delete_draft(version_id: UUID, prompt: Prompt = Depends(the_prompt_to_change), db: Session = Depends(get_db)):
    """Delete a draft. Live and archived versions are history and stay (409)."""
    _run(lambda: versions.delete_draft(db, prompt, version_id))
    return Response(status_code=NO_CONTENT)
