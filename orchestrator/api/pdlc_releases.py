"""PDLC Signed Release & After-Release Incident Traceability API routes (PRD-321 Wave 3B: US-302 & US-303)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.pdlc_changes import viewer_of
from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.models.core import Chat
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_releases import PDLC_RELEASE_STATUSES, PdlcIncidentLink, PdlcRelease
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_PRODUCT
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from services.pdlc.change_words import change_view
from services.pdlc.incident_links import (
    IncidentLinkError,
    IncidentLinkNotFoundError,
    get_incident_change_context,
    link_incident_to_release,
    serialize_incident_links_for_releases,
    unlink_incident_from_release,
)
from services.pdlc.prove_pr import (
    PROVE_PR_WORKFLOW_NAME,
    ProvePrError,
    WorkflowConfirmationRequiredError,
    is_pdlc_enabled,
)
from services.pdlc.release_build import start_release_build_run
from services.pdlc.release_state import (
    ReleaseBuildError,
    ReleaseNotFoundError,
    link_rollback_proposal,
    read_release_live_state,
    serialize_release,
)
from services.pdlc.ticket_to_merge import TICKET_TO_MERGE_NAME
from services.rooms.access import MANAGE_ROOMS, room_open_to
from services.workflow_engine import people
from services.workflow_engine.origin import KeptElsewhere
from services.workflow_engine.start import CannotStart

router = APIRouter(prefix="/api/v1/pdlc", tags=["pdlc-releases"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EDITOR_CREATE = Depends(require_workspace_permission("playbooks:create"))
ADMIN = Depends(require_workspace_permission("workspace:manage"))
HUMAN = Depends(require_a_person)
_SOURCE_WORKFLOW_NAMES = (PROVE_PR_WORKFLOW_NAME, TICKET_TO_MERGE_NAME)


class StartReleaseRequest(BaseModel):
    digest: str = Field(..., min_length=10, max_length=128)
    app_id: Optional[UUID] = None
    commit: Optional[str] = Field(default=None, max_length=64)


class LinkRollbackRequest(BaseModel):
    rollback_proposal_id: UUID


class LinkIncidentRequest(BaseModel):
    incident_room_id: Optional[UUID] = None
    incident_task_id: Optional[int] = Field(default=None, ge=1)
    match_reason: Optional[str] = Field(default=None, max_length=500)


def _created_by_label(ctx: RequestContext, actor_id: int) -> str:
    user = getattr(ctx, "user", None)
    return str(getattr(user, "clerk_user_id", None) or getattr(user, "email", None) or f"user:{actor_id}")


def _require_room_access(db: Session, ctx: RequestContext, room_id: UUID) -> None:
    """Enforce room membership or ``rooms:manage`` (non-product rooms only); return 404 to prevent existence leaks."""
    if room_open_to(db, ctx, room_id) is not None:
        return
    if workspace_permission_granted(db, ctx, MANAGE_ROOMS):
        exists = (
            db.query(Chat.id)
            .filter(
                Chat.id == room_id,
                Chat.workspace_id == ctx.workspace_id,
                Chat.kind == CHAT_KIND_ROOM,
                Chat.room_kind != ROOM_KIND_PRODUCT,
            )
            .first()
        )
        if exists is not None:
            return
    raise HTTPException(status_code=404, detail="Incident room not found in this workspace.")


def _serialize_releases_batch(
    db: Session, workspace_id: UUID, rows: List[PdlcRelease],
) -> List[Dict[str, Any]]:
    if not rows:
        return []
    app_ids = {r.app_id for r in rows}
    apps = {
        a.id: a
        for a in db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id.in_(app_ids)).all()
    }
    uids = {int(r.released_by) for r in rows if r.released_by is not None}
    names = people.names(db, uids) if uids else {}
    by_release, _ = serialize_incident_links_for_releases(db, workspace_id, [r.id for r in rows])
    items: List[Dict[str, Any]] = []
    for rel in rows:
        proposal, rollback, eff_status, eff_released_at, eff_rolled_back_at = read_release_live_state(db, rel)
        items.append(
            serialize_release(
                rel,
                app=apps.get(rel.app_id),
                proposal=proposal,
                rollback=rollback,
                incidents=by_release.get(rel.id, ()),
                names=names,
                status_override=eff_status,
                released_at_override=eff_released_at,
                rolled_back_at_override=eff_rolled_back_at,
            )
        )
    return items


def _load_source_run_and_app(
    db: Session, workspace_id: UUID, run_id: UUID, app_id: Optional[UUID],
) -> tuple[WorkflowRun, Optional[PdlcApp]]:
    source_run = (
        db.query(WorkflowRun)
        .join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id)
        .filter(
            WorkflowRun.id == run_id,
            WorkflowRun.workspace_id == workspace_id,
            WorkflowDefinition.name.in_(_SOURCE_WORKFLOW_NAMES),
        )
        .first()
    )
    if source_run is None:
        raise HTTPException(status_code=404, detail="Source change proof run not found in this workspace.")
    app: Optional[PdlcApp] = None
    if app_id is not None:
        app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_id).first()
        if app is None:
            raise HTTPException(status_code=404, detail="PDLC app not found in this workspace.")
    return source_run, app


@router.post(
    "/changes/{run_id}/release",
    status_code=status.HTTP_201_CREATED,
    dependencies=[HUMAN, EDITOR_CREATE],
)
def start_release_from_change(
    run_id: UUID,
    body: StartReleaseRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Start a signed ``release-a-build`` workflow run linked to a workspace Change Proof run."""
    if not is_pdlc_enabled(db, ctx.workspace_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="PDLC is not enabled for this workspace.")
    source_run, app = _load_source_run_and_app(db, ctx.workspace_id, run_id, body.app_id)
    try:
        release_run = start_release_build_run(
            db,
            ctx.workspace_id,
            actor_id=person,
            created_by=_created_by_label(ctx, person),
            digest=body.digest,
            source_run=source_run,
            app=app,
            commit=body.commit,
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
    except ReleaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except (CannotStart, KeptElsewhere, ReleaseBuildError, ProvePrError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    db.commit()
    db.refresh(release_run)
    return change_view(db, ctx.workspace_id, release_run, viewer_of(db, ctx))


@router.get("/releases", dependencies=[VIEWER])
def list_pdlc_releases(
    app_id: Optional[UUID] = Query(default=None),
    source_run_id: Optional[UUID] = Query(default=None),
    release_status: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List workspace PDLC releases with optional app, source run, and status filters."""
    if release_status is not None and release_status not in PDLC_RELEASE_STATUSES:
        raise HTTPException(status_code=400, detail=f"Invalid release status '{release_status}'.")
    q = db.query(PdlcRelease).filter(PdlcRelease.workspace_id == ctx.workspace_id)
    if app_id is not None:
        q = q.filter(PdlcRelease.app_id == app_id)
    if source_run_id is not None:
        q = q.filter(PdlcRelease.source_run_id == source_run_id)
    if release_status is not None:
        q = q.filter(PdlcRelease.status == release_status)
    total = q.count()
    rows = q.order_by(PdlcRelease.created_at.desc(), PdlcRelease.id.desc()).offset(offset).limit(limit).all()
    items = _serialize_releases_batch(db, ctx.workspace_id, rows)
    return {"items": items, "total": total}


@router.get("/releases/{release_id}", dependencies=[VIEWER])
def get_pdlc_release(
    release_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read one PDLC release with live PRD-316 proposal/rollback state and linked incidents."""
    rel = (
        db.query(PdlcRelease)
        .filter(PdlcRelease.workspace_id == ctx.workspace_id, PdlcRelease.id == release_id)
        .first()
    )
    if rel is None:
        raise HTTPException(status_code=404, detail="PDLC release not found in this workspace.")
    return _serialize_releases_batch(db, ctx.workspace_id, [rel])[0]


@router.post("/releases/{release_id}/rollback", dependencies=[HUMAN, ADMIN])
def link_pdlc_release_rollback(
    release_id: UUID,
    body: LinkRollbackRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Link a workspace-scoped rollback ``ChangeProposal`` to a PDLC release."""
    try:
        rel = link_rollback_proposal(
            db,
            ctx.workspace_id,
            release_id=release_id,
            rollback_proposal_id=body.rollback_proposal_id,
            actor_id=person,
        )
    except ReleaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ReleaseBuildError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    item = _serialize_releases_batch(db, ctx.workspace_id, [rel])[0]
    db.commit()
    return item


@router.post(
    "/releases/{release_id}/incidents",
    status_code=status.HTTP_201_CREATED,
    dependencies=[HUMAN, EDITOR_CREATE],
)
def add_pdlc_release_incident(
    release_id: UUID,
    body: LinkIncidentRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Explicitly link a workspace-scoped incident room or board ticket to a PDLC release."""
    if body.incident_room_id is not None:
        _require_room_access(db, ctx, body.incident_room_id)
    try:
        link, created = link_incident_to_release(
            db,
            ctx.workspace_id,
            release_id=release_id,
            incident_room_id=body.incident_room_id,
            incident_task_id=body.incident_task_id,
            match_reason=body.match_reason,
            linked_by=person,
        )
    except IncidentLinkNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except IncidentLinkError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    by_release, _ = serialize_incident_links_for_releases(db, ctx.workspace_id, [release_id])
    serialized = next((item for item in by_release.get(release_id, []) if item["link_id"] == str(link.id)), None)
    db.commit()
    return {"created": created, "link": serialized}


@router.delete("/releases/{release_id}/incidents/{link_id}", dependencies=[HUMAN, EDITOR_CREATE])
def delete_pdlc_release_incident(
    release_id: UUID,
    link_id: UUID,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Remove an incident link from a PDLC release."""
    existing = (
        db.query(PdlcIncidentLink)
        .filter(
            PdlcIncidentLink.id == link_id,
            PdlcIncidentLink.release_id == release_id,
            PdlcIncidentLink.workspace_id == ctx.workspace_id,
        )
        .first()
    )
    if existing is None:
        raise HTTPException(status_code=404, detail="Incident link not found for this release.")
    if existing.incident_room_id is not None:
        _require_room_access(db, ctx, existing.incident_room_id)
    try:
        unlink_incident_from_release(
            db, ctx.workspace_id, release_id=release_id, link_id=link_id, actor_id=person,
        )
    except IncidentLinkNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    db.commit()
    return {"deleted": True, "release_id": str(release_id), "link_id": str(link_id)}


@router.get("/incidents/context", dependencies=[VIEWER])
def get_pdlc_incident_context(
    room_id: Optional[UUID] = Query(default=None),
    task_id: Optional[int] = Query(default=None, ge=1),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """One-click 'What changed?' Change Proof context for an incident room or ticket."""
    if room_id is not None:
        _require_room_access(db, ctx, room_id)
    try:
        items = get_incident_change_context(db, ctx.workspace_id, room_id=room_id, task_id=task_id)
    except IncidentLinkNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except IncidentLinkError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {
        "room_id": str(room_id) if room_id is not None else None,
        "task_id": task_id,
        "items": items,
    }
