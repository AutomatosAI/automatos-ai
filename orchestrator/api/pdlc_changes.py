"""PDLC Change Proof API routes: start "Prove a pull request", list & read Change Proofs, and module status (PRD-321 US-109)."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from core.auth.a_person import require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import SessionLocal, get_db
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.change_proof import (
    PDLC_WORKFLOW_NAMES,
    _resolve_pull,
    list_change_proofs,
)
from services.pdlc.change_facts import LivePull
from services.pdlc.change_words import Viewer, change_view
from services.pdlc.prove_pr import (
    ProvePrError,
    PullRequestMetadata,
    WorkflowConfirmationRequiredError,
    fetch_pr_metadata,
    is_pdlc_enabled,
    parse_github_pr_address,
    pdlc_module_status,
    start_prove_pr_run,
)
from services.pdlc.scorecard import build_verification_scorecard
from services.pdlc.timeline import build_change_timeline
from services.pdlc.pull_requests import pull_or_nothing
from services.pdlc.ticket_to_merge import resolve_workspace_ticket, start_ticket_to_merge_run
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine.origin import KeptElsewhere
from services.workflow_engine.start import CannotStart

router = APIRouter(prefix="/api/v1/pdlc/changes", tags=["pdlc-changes"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EXECUTOR = Depends(require_workspace_permission("playbooks:execute"))
EDITOR_CREATE = Depends(require_workspace_permission("playbooks:create"))
HUMAN = Depends(require_a_person)


class ProvePrRequest(BaseModel):
    pr_url: Optional[str] = Field(default=None, max_length=500)
    app_id: Optional[UUID] = None
    repo: Optional[str] = Field(default=None, max_length=200)
    pull: Optional[int] = Field(default=None, ge=1)
    expected_commit: Optional[str] = Field(default=None, max_length=64)


class FromTicketRequest(BaseModel):
    app_id: UUID
    ticket_id: int = Field(..., ge=1)


def viewer_of(db: Session, ctx: RequestContext) -> Viewer:
    """Who reads, and whether this router's own rules let them start a check."""
    return Viewer(the_person(db, ctx), may_run=workspace_permission_granted(db, ctx, "playbooks:execute"))


def _resolve_repo_and_pull(body: ProvePrRequest) -> Tuple[str, int]:
    if body.pr_url and body.pr_url.strip():
        try:
            addr = parse_github_pr_address(body.pr_url)
        except ProvePrError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return addr.repository, addr.number
    if not body.repo or body.pull is None:
        raise HTTPException(
            status_code=400,
            detail="Provide pr_url or both repo (owner/name) and pull (number).",
        )
    try:
        clean_repo = validate_repo_slug(body.repo)
    except GitGrantError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return clean_repo, int(body.pull)


def _resolve_app(db: Session, workspace_id: UUID, *, app_id: Optional[UUID], repo: str) -> PdlcApp:
    if app_id is not None:
        app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_id).first()
        if app is None:
            raise HTTPException(status_code=404, detail="PDLC app not found in this workspace.")
        if app.repository.lower() != repo.lower():
            raise HTTPException(
                status_code=400,
                detail=f"App '{app.name}' belongs to repository '{app.repository}', not '{repo}'.",
            )
        return app
    app = (
        db.query(PdlcApp)
        .filter(PdlcApp.workspace_id == workspace_id, func.lower(PdlcApp.repository) == repo.lower())
        .order_by(PdlcApp.folder.asc())
        .first()
    )
    if app is None:
        raise HTTPException(
            status_code=404,
            detail=f"No connected PDLC app found for '{repo}'. Connect it on the Apps page first.",
        )
    return app


async def _fetch_verified_pr(
    workspace_id: UUID, repo: str, pull: int, expected_commit: Optional[str],
) -> PullRequestMetadata:
    pinned_commit: Optional[str] = None
    if expected_commit is not None and expected_commit.strip():
        try:
            pinned_commit = validate_commit_sha(expected_commit.strip())
        except SandboxError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    try:
        meta = await fetch_pr_metadata(workspace_id, repo, pull)
    except ProvePrError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if pinned_commit is not None and meta.commit.lower() != pinned_commit.lower():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Pull request head commit moved to {meta.commit[:12]} "
                f"(expected {pinned_commit[:12]})."
            ),
        )
    return meta


def _created_by_label(ctx: RequestContext, actor_id: int) -> str:
    user = getattr(ctx, "user", None)
    return str(getattr(user, "clerk_user_id", None) or getattr(user, "email", None) or f"user:{actor_id}")


@contextmanager
def _open_route_db(request: Request) -> Iterator[Session]:
    """Open an owned SessionLocal() in production, or honor FastAPI's get_db override in tests."""
    override = request.app.dependency_overrides.get(get_db)
    if override is None:
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()
        return
    res = override()
    if isinstance(res, Session):
        yield res
        return
    db = next(res)
    try:
        yield db
    finally:
        try:
            next(res)
        except StopIteration:
            pass


def _check_prereqs_sync(request: Request, workspace_id: UUID, app_id: Optional[UUID], repo: str) -> UUID:
    with _open_route_db(request) as db:
        if not is_pdlc_enabled(db, workspace_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="PDLC is not enabled for this workspace. Enable the PDLC module or coding sandboxes first.",
            )
        app = _resolve_app(db, workspace_id, app_id=app_id, repo=repo)
        return app.id


def _start_and_build_sync(
    request: Request,
    workspace_id: UUID,
    actor_id: int,
    created_by: str,
    app_id: UUID,
    meta: PullRequestMetadata,
) -> Dict[str, Any]:
    with _open_route_db(request) as db:
        app = _resolve_app(db, workspace_id, app_id=app_id, repo=meta.repo)
        try:
            run = start_prove_pr_run(
                db, workspace_id, actor_id=actor_id, created_by=created_by, app=app, meta=meta,
            )
        except WorkflowConfirmationRequiredError as exc:
            db.commit()  # persist newly seeded workflow so a second person can confirm it (US-307)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "message": str(exc),
                    "needs_confirmation": True,
                    "definition_id": str(exc.definition_id),
                    "version": exc.version,
                },
            ) from None
        except (CannotStart, KeptElsewhere, ProvePrError) as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
        db.commit()
        db.refresh(run)
        return change_view(db, workspace_id, run, Viewer(actor_id, may_run=True), asked_github=True, latest=LivePull(meta.commit))


def _start_ticket_and_build_sync(
    request: Request,
    workspace_id: UUID,
    actor_id: int,
    created_by: str,
    app_id: UUID,
    ticket_id: int,
) -> Dict[str, Any]:
    with _open_route_db(request) as db:
        if not is_pdlc_enabled(db, workspace_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="PDLC is not enabled for this workspace. Enable the PDLC module or coding sandboxes first.",
            )
        app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_id).first()
        if app is None:
            raise HTTPException(status_code=404, detail="PDLC app not found in this workspace.")
        ticket = resolve_workspace_ticket(db, workspace_id, ticket_id)
        if ticket is None:
            raise HTTPException(status_code=404, detail="Ticket not found in this workspace.")
        try:
            run = start_ticket_to_merge_run(
                db, workspace_id, actor_id=actor_id, created_by=created_by, app=app, ticket=ticket,
            )
        except WorkflowConfirmationRequiredError as exc:
            db.commit()  # persist newly seeded workflow so a second person can confirm it (US-307)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "message": str(exc),
                    "needs_confirmation": True,
                    "definition_id": str(exc.definition_id),
                    "version": exc.version,
                },
            ) from None
        except (CannotStart, KeptElsewhere, ProvePrError) as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
        db.commit()
        db.refresh(run)
        return change_view(db, workspace_id, run, Viewer(actor_id, may_run=True))


def _load_run_target_sync(request: Request, workspace_id: UUID, run_id: UUID) -> Tuple[Optional[str], Optional[int]]:
    with _open_route_db(request) as db:
        run = (
            db.query(WorkflowRun)
            .join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id)
            .filter(
                WorkflowRun.id == run_id,
                WorkflowRun.workspace_id == workspace_id,
                WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES),
            )
            .first()
        )
        if run is None:
            raise HTTPException(status_code=404, detail="Change proof run not found.")
        facts = run.facts if isinstance(run.facts, dict) else {}
        repo = str(facts["repo"]) if facts.get("repo") else None
        pull = _resolve_pull(run, facts)
        return repo, pull


def _build_change_view_sync(
    request: Request, ctx: RequestContext, run_id: UUID, latest: Optional[LivePull], asked_github: bool,
) -> Dict[str, Any]:
    with _open_route_db(request) as db:
        run = (
            db.query(WorkflowRun)
            .join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id)
            .filter(
                WorkflowRun.id == run_id,
                WorkflowRun.workspace_id == ctx.workspace_id,
                WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES),
            )
            .first()
        )
        if run is None:
            raise HTTPException(status_code=404, detail="Change proof run not found.")
        return change_view(db, ctx.workspace_id, run, viewer_of(db, ctx), asked_github=asked_github, latest=latest)


@router.get("/status", dependencies=[VIEWER])
def get_pdlc_status(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return workspace PDLC module/capability enablement and built-in workflow readiness."""
    return pdlc_module_status(db, ctx.workspace_id)


@router.get("", dependencies=[VIEWER])
def get_pdlc_changes(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List recent PDLC change-proof runs for this workspace (derived from workflow_runs)."""
    return list_change_proofs(db, ctx.workspace_id, limit=limit, offset=offset)


@router.post("/prove", status_code=status.HTTP_201_CREATED, dependencies=[EXECUTOR])
async def prove_pull_request(
    request: Request,
    body: ProvePrRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Start a 'Prove a pull request' workflow run using authoritative PR metadata from GitHub."""
    repo, pull = _resolve_repo_and_pull(body)
    app_id = await asyncio.to_thread(_check_prereqs_sync, request, ctx.workspace_id, body.app_id, repo)
    meta = await _fetch_verified_pr(ctx.workspace_id, repo, pull, body.expected_commit)
    return await asyncio.to_thread(
        _start_and_build_sync,
        request,
        ctx.workspace_id,
        person,
        _created_by_label(ctx, person),
        app_id,
        meta,
    )


@router.post("/from-ticket", status_code=status.HTTP_201_CREATED, dependencies=[HUMAN, EDITOR_CREATE])
async def start_from_ticket(
    request: Request,
    body: FromTicketRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Start a 'Take a ticket to a merge' workflow run for a workspace ticket and app."""
    return await asyncio.to_thread(
        _start_ticket_and_build_sync,
        request,
        ctx.workspace_id,
        person,
        _created_by_label(ctx, person),
        body.app_id,
        body.ticket_id,
    )


@router.get("/{run_id}/scorecard", dependencies=[VIEWER])
def get_pdlc_change_scorecard(
    run_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read the deterministic, strictly read-only VerificationScorecard for one PDLC run."""
    run = (
        db.query(WorkflowRun)
        .join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id)
        .filter(
            WorkflowRun.id == run_id,
            WorkflowRun.workspace_id == ctx.workspace_id,
            WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES),
        )
        .first()
    )
    if run is None:
        raise HTTPException(status_code=404, detail="Change proof run not found.")
    return build_verification_scorecard(db, ctx.workspace_id, run)


@router.get("/{run_id}/timeline", dependencies=[VIEWER])
def get_pdlc_change_timeline(
    run_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read the unified, strictly read-only ``change_timeline@1`` view for one PDLC run."""
    run = (
        db.query(WorkflowRun)
        .join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id)
        .filter(
            WorkflowRun.id == run_id,
            WorkflowRun.workspace_id == ctx.workspace_id,
            WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES),
        )
        .first()
    )
    if run is None:
        raise HTTPException(status_code=404, detail="Change proof run not found.")
    return build_change_timeline(db, ctx.workspace_id, run)


@router.get("/{run_id}", dependencies=[VIEWER])
async def get_pdlc_change(
    request: Request,
    run_id: UUID,
    check_latest: bool = Query(default=True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Read the unified Change Proof record for one 'Prove a pull request' run (One record, not two)."""
    repo, pull = await asyncio.to_thread(_load_run_target_sync, request, ctx.workspace_id, run_id)
    asks_github = bool(check_latest and repo and pull)
    latest = await pull_or_nothing(ctx.workspace_id, repo, pull) if asks_github else None
    return await asyncio.to_thread(_build_change_view_sync, request, ctx, run_id, latest, asks_github)
