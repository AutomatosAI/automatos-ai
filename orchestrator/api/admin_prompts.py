"""PRD-58 · PRD-294: the stored prompts, for a system admin.

Routes (prefix ``/api/admin/prompts``):

==========================================================  ===============================================
``GET    ""``                                                every prompt (``category``, ``search``)
``GET    /categories``                                       categories with counts
``GET    /{prompt_id}``                                      one prompt, its live text and its names
``GET    /{prompt_id}/versions``                             its versions, newest first, each with its latest test run
``POST   /{prompt_id}/versions``                             a new draft, checked (§4.3); 201
``POST   /{prompt_id}/versions/{version_id}/activate``      Make live: a draft, with a reason (D18: untested too)
``POST   /{prompt_id}/rollback``                             Roll back to any archived version, with a reason
``POST   /{prompt_id}/reset``                                Reset to default, with a reason
``DELETE /{prompt_id}/versions/{version_id}``                delete a draft; 204
``DELETE /{prompt_id}/versions/{version_id}/note``           clear HARNESS's note and aim on a version; 200
``GET    /{prompt_id}/compare``                              two versions and a line diff
``GET    /{prompt_id}/changes``                              the prompt's record of changes, newest first
==========================================================  ===============================================

Who made each version, change and run is answered by ``users.id`` and by the person's display name
(``created_by_name``, ``made_by_name``, ``started_by_name``): ``users.name``, else ``username``, as Team Chat
names people (``services.rooms.roster.names_of``), read in one query for a whole answer. A name is null when
the row was made by the system (no id, or ``created_by`` "system") or the person no longer exists.

Who (PRD-294 §4.4, D19): every route needs a system admin (``caller_is_admin``) signed in as a person:
a Clerk or session sign-in, a paired phone, or the local edition's operator. A key (an API key, an SDK
key) is refused, whatever its role. A change stores the person's ``users.id`` on the version and on the
change row; a person with no ``users`` row is refused. Each handler calls ``_require_admin(ctx)`` first
(``tests/authz_sweep_probe.py`` classifies the routes by it). Plain ``def`` handlers over the
synchronous session (AGENTS.md). The prompts are install-wide: no workspace scopes them.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Mapping, Optional, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_admin import is_system_admin_person
from core.database.database import get_db
from core.models.system_prompts import (
    VERSION_DRAFT,
    VERSION_LIVE,
    DiffLine,
    PromptChangeResponse,
    PromptCompareResponse,
    PromptReason,
    PromptResponse,
    PromptRollback,
    PromptRunSummary,
    PromptVersionCreate,
    PromptVersionResponse,
    SystemPrompt,
    SystemPromptChange,
    SystemPromptVersion,
)
from core.services import prompt_history, prompt_run_reads, prompt_versions
from core.services.prompt_check import PROMPT_TEXT_MAX_CHARS, placeholders_of
from services import admin_audit
from services.rooms.roster import names_of
from services.workspace_prompts.gate import needs_a_passing_test

router = APIRouter(prefix="/api/admin/prompts", tags=["Admin Prompts"])

FORBIDDEN, NO_CONTENT = 403, 204
ADMIN_REQUIRED = "Only a system admin, signed in as a person, can see or change the stored prompts."

T = TypeVar("T")


# ===================================================================
# Helpers
# ===================================================================

def _require_admin(ctx: RequestContext) -> None:
    """403 unless the caller is a system admin signed in as a person (never a key)."""
    if not is_system_admin_person(ctx):
        raise HTTPException(status_code=FORBIDDEN, detail=ADMIN_REQUIRED)


def _person(db: Session, ctx: RequestContext, request: Request) -> admin_audit.AdminRequest:
    """Who is changing a prompt: their ``users.id`` is required, so a change is never unattributed."""
    who = admin_audit.admin_request(db, ctx, request)
    if who.user_id is None:
        raise HTTPException(status_code=FORBIDDEN, detail=ADMIN_REQUIRED)
    return who


def _run(work: Callable[[], T]) -> T:
    """Run one read or change; a refusal answers its own status and sentence."""
    try:
        return work()
    except prompt_versions.PromptChangeRefused as refusal:
        raise HTTPException(status_code=refusal.status_code, detail=refusal.message) from refusal


def _user_id(value: Any) -> Optional[int]:
    """The ``users.id`` a row names, or None: the system made it (no id, or ``created_by`` "system")."""
    if isinstance(value, int):
        return value
    text = str(value or "").strip()
    return int(text) if text.isdigit() else None


def person_names(db: Session, ids: Iterable[Any]) -> Mapping[int, str]:
    """Each named person's display name, by ``users.id``, read in one query (none when no row names one)."""
    wanted = {user_id for user_id in map(_user_id, ids) if user_id is not None}
    if not wanted:
        return prompt_run_reads.NO_NAMES
    user_names, _agents = names_of(db, wanted, ())
    return user_names


def name_of(names: Mapping[int, str], value: Any) -> Optional[str]:
    """The display name of the person ``value`` names, from ``names``; None for the system or no such person."""
    user_id = _user_id(value)
    return names.get(user_id) if user_id is not None else None


def _version_number(prompt: SystemPrompt, status: str) -> Optional[int]:
    numbers = [v.version_number for v in prompt.versions if v.status == status]
    return max(numbers) if numbers else None


def _prompt_to_response(prompt: SystemPrompt) -> PromptResponse:
    """The prompt with its live version, its newest draft's number and the names the code fills in."""
    live = next((v for v in prompt.versions if v.status == VERSION_LIVE), None)
    return PromptResponse(
        id=str(prompt.id),
        slug=prompt.slug,
        display_name=prompt.display_name,
        category=prompt.category,
        description=prompt.description,
        placeholders=list(placeholders_of(prompt.slug)),
        max_chars=PROMPT_TEXT_MAX_CHARS,
        is_active=prompt.is_active,
        active_version_number=live.version_number if live else None,
        active_content=live.content if live else None,
        draft_version_number=_version_number(prompt, VERSION_DRAFT),
        version_count=len(prompt.versions),
        needs_passing_test=needs_a_passing_test(),
        created_at=prompt.created_at.isoformat(),
        updated_at=prompt.updated_at.isoformat(),
    )


def _version_to_response(v: SystemPromptVersion, latest_run: Optional[PromptRunSummary] = None,
                         names: Mapping[int, str] = prompt_run_reads.NO_NAMES) -> PromptVersionResponse:
    return PromptVersionResponse(
        id=str(v.id),
        version_number=v.version_number,
        content=v.content,
        change_note=v.change_note,
        aim=v.aim,
        status=v.status,
        created_by=v.created_by,
        created_by_name=name_of(names, v.created_by),
        created_at=v.created_at.isoformat(),
        latest_run=latest_run,
    )


def _versions_named(db: Session, versions: List[SystemPromptVersion]) -> List[PromptVersionResponse]:
    """Each version with the name of the person who saved it, the names read in one query."""
    names = person_names(db, [v.created_by for v in versions])
    return [_version_to_response(v, names=names) for v in versions]


def _with_latest_runs(db: Session, prompt_id: UUID, versions: List[SystemPromptVersion]) -> List[PromptVersionResponse]:
    """Each version with the latest test run on that exact version (PRD-294 §4.5), in one read, and the names of
    the people who saved the versions and started the runs, in one query."""
    latest = prompt_run_reads.latest_runs(db, [v.id for v in versions])
    numbers = prompt_run_reads.version_numbers(db, prompt_id) if latest else {}
    names = person_names(db, [*(v.created_by for v in versions), *(run.started_by for run in latest.values())])
    return [_version_to_response(v, prompt_run_reads.run_summary(latest[v.id], numbers, names)
                                 if v.id in latest else None, names)
            for v in versions]


def _change_to_response(change: SystemPromptChange, names: Mapping[int, str]) -> PromptChangeResponse:
    return PromptChangeResponse(
        id=str(change.id), action=change.action, from_version=change.from_version, to_version=change.to_version,
        reason=change.reason, made_by=change.made_by, made_by_name=name_of(names, change.made_by),
        made_at=change.made_at.isoformat(), without_test=bool(change.without_test),
    )


# ===================================================================
# Reading
# ===================================================================

@router.get("", response_model=List[PromptResponse])
def list_prompts(
    category: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """List all system prompts, optionally filtered by category or search term."""
    _require_admin(ctx)
    q = db.query(SystemPrompt).order_by(SystemPrompt.category, SystemPrompt.display_name)
    if category:
        q = q.filter(SystemPrompt.category == category)
    if search:
        pattern = f"%{search}%"
        q = q.filter(
            SystemPrompt.display_name.ilike(pattern)
            | SystemPrompt.slug.ilike(pattern)
            | SystemPrompt.description.ilike(pattern)
        )
    return [_prompt_to_response(p) for p in q.all()]


@router.get("/categories")
def list_categories(
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """List distinct categories with counts."""
    _require_admin(ctx)
    rows = (
        db.query(SystemPrompt.category, func.count(SystemPrompt.id))
        .group_by(SystemPrompt.category)
        .order_by(SystemPrompt.category)
        .all()
    )
    return [{"category": cat, "count": cnt} for cat, cnt in rows]


@router.get("/{prompt_id}", response_model=PromptResponse)
def get_prompt(
    prompt_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """One prompt, with its live version and the names the code fills in."""
    _require_admin(ctx)
    return _prompt_to_response(_run(lambda: prompt_versions.find_prompt(db, prompt_id)))


@router.get("/{prompt_id}/versions", response_model=List[PromptVersionResponse])
def list_versions(
    prompt_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """List all versions for a prompt (newest first), each with its latest test run; 404 for no such prompt."""
    _require_admin(ctx)
    _run(lambda: prompt_versions.find_prompt(db, prompt_id))
    prompt_run_reads.close_stopped_runs(db, prompt_id)
    versions = (
        db.query(SystemPromptVersion)
        .filter(SystemPromptVersion.prompt_id == prompt_id)
        .order_by(SystemPromptVersion.version_number.desc())
        .all()
    )
    return _with_latest_runs(db, prompt_id, versions)


@router.get("/{prompt_id}/compare", response_model=PromptCompareResponse)
def compare_versions(
    prompt_id: UUID,
    base: Optional[UUID] = Query(None, description="The version compared from; the live one by default"),
    other: Optional[UUID] = Query(None, description="The version compared to; the newest draft by default"),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Two versions' texts and the lines that differ between them."""
    _require_admin(ctx)
    first, second = _run(lambda: prompt_history.versions_to_compare(db, prompt_id, base, other))
    lines = [DiffLine(kind=kind, text=text) for kind, text in prompt_history.line_diff(first.content, second.content)]
    named_first, named_second = _versions_named(db, [first, second])
    return PromptCompareResponse(base=named_first, other=named_second, lines=lines)


@router.get("/{prompt_id}/changes", response_model=List[PromptChangeResponse])
def list_changes(
    prompt_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """What was made live, when, by whom and why: newest first."""
    _require_admin(ctx)
    changes = _run(lambda: prompt_history.changes_of(db, prompt_id))
    names = person_names(db, [c.made_by for c in changes])
    return [_change_to_response(c, names) for c in changes]


# ===================================================================
# Changing
# ===================================================================

@router.post("/{prompt_id}/versions", response_model=PromptVersionResponse, status_code=201)
def create_version(
    prompt_id: UUID,
    body: PromptVersionCreate,
    request: Request,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Save a new draft. Saving never makes a version live; a text that does not fit is refused (422)."""
    _require_admin(ctx)
    who = _person(db, ctx, request)
    version = _run(lambda: prompt_versions.save_draft(db, prompt_id, body.content, body.change_note, who.user_id))
    return _versions_named(db, [version])[0]


@router.post("/{prompt_id}/versions/{version_id}/activate", response_model=PromptVersionResponse)
def activate_version(
    prompt_id: UUID,
    version_id: UUID,
    body: PromptReason,
    request: Request,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Make live: a draft, checked again, with a reason, recorded and audited, or nothing changes. The answer
    carries the latest test run on that version; with no finished one it still goes live, recorded as made
    live without a test (D18)."""
    _require_admin(ctx)
    who = _person(db, ctx, request)
    version = _run(lambda: prompt_versions.make_live(db, prompt_id, version_id, body.reason, who))
    return _with_latest_runs(db, prompt_id, [version])[0]


@router.post("/{prompt_id}/rollback", response_model=PromptVersionResponse)
def rollback_version(
    prompt_id: UUID,
    body: PromptRollback,
    request: Request,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Roll back to any earlier (archived) version, with a reason, recorded and audited."""
    _require_admin(ctx)
    who = _person(db, ctx, request)
    version = _run(lambda: prompt_versions.roll_back(db, prompt_id, body.version_id, body.reason, who))
    return _versions_named(db, [version])[0]


@router.post("/{prompt_id}/reset", response_model=PromptVersionResponse)
def reset_prompt(
    prompt_id: UUID,
    body: PromptReason,
    request: Request,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Reset to default: the code's text as a new version, made live with a reason."""
    _require_admin(ctx)
    who = _person(db, ctx, request)
    return _versions_named(db, [_run(lambda: prompt_versions.reset_to_default(db, prompt_id, body.reason, who))])[0]


@router.delete("/{prompt_id}/versions/{version_id}", status_code=NO_CONTENT)
def delete_draft(
    prompt_id: UUID,
    version_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Delete a draft. Live and archived versions are history and stay (409)."""
    _require_admin(ctx)
    _run(lambda: prompt_versions.delete_draft(db, prompt_id, version_id))
    return Response(status_code=NO_CONTENT)


@router.delete("/{prompt_id}/versions/{version_id}/note", response_model=PromptVersionResponse)
def clear_harness_note(
    prompt_id: UUID,
    version_id: UUID,
    request: Request,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Clear a HARNESS-authored note and aim (draft, live, or archived); refuses non-HARNESS versions (409)."""
    _require_admin(ctx)
    who = _person(db, ctx, request)
    version = _run(lambda: prompt_versions.clear_harness_note(db, prompt_id, version_id, who))
    return _with_latest_runs(db, prompt_id, [version])[0]
