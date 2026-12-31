"""PRD-326 Wave 2A (US-202): Cross-island Automation Blueprints REST API.

Routes:
  - ``POST /api/v1/pdlc/blueprints/compose``                   (human + workspace:manage, audits)
  - ``GET  /api/v1/pdlc/blueprints``                           (read-only, optional ?app_id=)
  - ``GET  /api/v1/pdlc/blueprints/{blueprint_id}``            (read-only)
  - ``POST /api/v1/pdlc/blueprints/{blueprint_id}/stage``      (human + workspace:manage + preview confirmation)
  - ``POST /api/v1/pdlc/blueprints/{blueprint_id}/approve-prod`` (human + workspace:manage + SoD + atomic rollout)
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from core.auth.a_person import only_a_person, require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_admin import may_answer_workspace_approvals
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_blueprints import PdlcAutomationBlueprint, SECRET_DELIVERY_EXTERNAL_SECRETS
from core.workspaces.audit import AuditService
from services.pdlc.blueprint_composer import (
    BlueprintError,
    build_approval_card,
    compose_blueprint,
    serialize_blueprint,
    without_approval_id,
)
from services.pdlc.blueprint_lifecycle import approve_prod_blueprint, stage_blueprint
from services.pdlc.build_to_approve import why_not_approve

router = APIRouter(prefix="/api/v1/pdlc/blueprints", tags=["pdlc-blueprints"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
MANAGER = Depends(require_workspace_permission("workspace:manage"))
HUMAN = Depends(require_a_person)


class ComposeBlueprintRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: UUID
    spec_deliverable_id: UUID
    source_run_id: Optional[UUID] = None
    trigger_event: str = Field(..., min_length=2, max_length=120)
    webhook_profile: str = Field(default="ddef_hmac", min_length=3, max_length=32)
    connector_action: str = Field(..., min_length=5, max_length=120)
    redact_fields: List[str] = Field(default_factory=list, max_length=30)
    allowlist: Optional[List[str]] = Field(default=None, max_length=50)
    stg_allowlist: Optional[List[str]] = Field(default=None, max_length=50)
    secret_delivery_mode: str = Field(default=SECRET_DELIVERY_EXTERNAL_SECRETS, max_length=32)


class StageBlueprintRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmed: bool = False
    confirmed_connector_action: str = Field(..., min_length=5, max_length=120)
    confirmed_allowlist: List[str] = Field(default_factory=list, max_length=50)
    confirmed_redact_fields: List[str] = Field(default_factory=list, max_length=30)
    confirmed_webhook_profile: str = Field(..., min_length=3, max_length=32)


class ApproveProdBlueprintRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_digest: str = Field(..., min_length=10, max_length=128)
    commit_sha: str = Field(..., min_length=7, max_length=64)
    image_ref: Optional[str] = Field(default=None, max_length=400)
    source_run_id: Optional[UUID] = None
    release_id: Optional[UUID] = None
    approval_grant_id: Optional[int] = Field(default=None, ge=1)
    confirm_approve: bool = True


def _get_app_or_404(db: Session, workspace_id: UUID, app_id: UUID) -> PdlcApp:
    app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_id).first()
    if app is None:
        raise HTTPException(status_code=404, detail="PDLC app not found.")
    return app


def _get_blueprint_or_404(db: Session, workspace_id: UUID, blueprint_id: UUID) -> PdlcAutomationBlueprint:
    bp = (
        db.query(PdlcAutomationBlueprint)
        .filter(PdlcAutomationBlueprint.workspace_id == workspace_id, PdlcAutomationBlueprint.id == blueprint_id)
        .first()
    )
    if bp is None:
        raise HTTPException(status_code=404, detail="Automation blueprint not found.")
    return bp


def _raise_blueprint_http(exc: BlueprintError) -> None:
    if exc.extra:
        raise HTTPException(status_code=exc.status_code, detail={"message": str(exc), **exc.extra}) from None
    raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


def _role_refusal(db: Session, ctx: RequestContext) -> Optional[str]:
    if the_person(db, ctx) is None:
        return only_a_person()
    if not workspace_permission_granted(db, ctx, "workspace:manage"):
        return "Only an owner or admin of this workspace can approve this automation."
    return None


def _why_not_approve(
    db: Session, ctx: RequestContext, bp: PdlcAutomationBlueprint, card: Mapping[str, Any],
) -> Optional[str]:
    """Why ``approve-prod`` would refuse this person whatever the build is, in the order that route asks."""
    if (refusal := _role_refusal(db, ctx)) is not None:
        return refusal
    offered = (card.get("build") or {}).get("source_run_id")
    return why_not_approve(db, ctx.workspace_id, int(the_person(db, ctx)), bp, UUID(offered) if offered else bp.source_run_id)


def _card_for(db: Session, ctx: RequestContext, bp: PdlcAutomationBlueprint, card: Dict[str, Any]) -> Dict[str, Any]:
    """The card with what the person who reads it may do. An approval's id goes only to those who may answer approvals."""
    reason = _why_not_approve(db, ctx, bp, card)
    grant_id = card["approval_grant_id"] if may_answer_workspace_approvals(db, ctx) else None
    return {**card, "approval_grant_id": grant_id, "viewer": {"may_approve": reason is None, "reason": reason}}


def _record_for(db: Session, ctx: RequestContext, bp: PdlcAutomationBlueprint) -> Dict[str, Any]:
    """The blueprint, with its approval's id only for those who may answer approvals: the rule of the card."""
    record = serialize_blueprint(bp)
    return record if may_answer_workspace_approvals(db, ctx) else without_approval_id(record)


@router.post("/compose", status_code=201, dependencies=[HUMAN, MANAGER])
def post_compose_blueprint(
    body: ComposeBlueprintRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Compose a sanitized ``automation_blueprint@1`` draft strictly from a locked ``living_spec@1``."""
    app = _get_app_or_404(db, ctx.workspace_id, body.app_id)
    resolved_allowlist = body.allowlist if body.allowlist is not None else (body.stg_allowlist or [])
    try:
        composed = compose_blueprint(
            db, ctx.workspace_id, app=app, spec_deliverable_id=body.spec_deliverable_id,
            source_run_id=body.source_run_id, trigger_event=body.trigger_event,
            webhook_profile=body.webhook_profile, connector_action=body.connector_action,
            redact_fields=body.redact_fields, stg_allowlist=resolved_allowlist,
            secret_delivery_mode=body.secret_delivery_mode, actor_id=person,
        )
    except BlueprintError as exc:
        _raise_blueprint_http(exc)
    AuditService(db).add(
        ctx.workspace_id, person, "pdlc.blueprint.composed",
        resource_type="pdlc_automation_blueprint", resource_id=str(composed.blueprint.id),
        details={
            "app_id": str(app.id), "trigger_event": composed.blueprint.trigger_event,
            "webhook_profile": composed.blueprint.webhook_profile,
            "digest_sha256": composed.blueprint.digest_sha256,
        },
    )
    db.commit()
    db.refresh(composed.blueprint)
    return {
        "blueprint": _record_for(db, ctx, composed.blueprint),
        "connect_app_card": composed.connect_app_card,
        "stg_preview": composed.stg_preview,
        "approval_card": _card_for(db, ctx, composed.blueprint, composed.approval_card),
    }


@router.get("", dependencies=[VIEWER])
def list_blueprints(
    app_id: Optional[UUID] = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List workspace automation blueprints (read-only)."""
    query = db.query(PdlcAutomationBlueprint).filter(PdlcAutomationBlueprint.workspace_id == ctx.workspace_id)
    if app_id is not None:
        query = query.filter(PdlcAutomationBlueprint.app_id == app_id)
    rows = query.order_by(PdlcAutomationBlueprint.created_at.desc()).limit(limit).all()
    reason = _role_refusal(db, ctx)
    return {
        "blueprints": [_record_for(db, ctx, row) for row in rows], "total": len(rows),
        "viewer": {"may_approve": reason is None, "reason": reason},
    }


@router.get("/{blueprint_id}", dependencies=[VIEWER])
def get_blueprint(
    blueprint_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Get a single automation blueprint and its sanitized ``blueprint_approval@1`` card (read-only)."""
    bp = _get_blueprint_or_404(db, ctx.workspace_id, blueprint_id)
    app = _get_app_or_404(db, ctx.workspace_id, bp.app_id)
    return {
        "blueprint": _record_for(db, ctx, bp),
        "approval_card": _card_for(db, ctx, bp, build_approval_card(db, ctx.workspace_id, app, bp)),
    }


@router.post("/{blueprint_id}/stage", dependencies=[HUMAN, MANAGER])
def post_stage_blueprint(
    blueprint_id: UUID,
    body: StageBlueprintRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Verify explicit staging confirmation, mint isolated ``stg`` secret, and activate ``stg`` workflow."""
    bp = _get_blueprint_or_404(db, ctx.workspace_id, blueprint_id)
    app = _get_app_or_404(db, ctx.workspace_id, bp.app_id)
    try:
        result = stage_blueprint(
            db, ctx.workspace_id, app, bp, actor_id=person, confirmed=body.confirmed,
            confirmed_connector_action=body.confirmed_connector_action,
            confirmed_allowlist=body.confirmed_allowlist,
            confirmed_redact_fields=body.confirmed_redact_fields,
            confirmed_webhook_profile=body.confirmed_webhook_profile,
        )
    except BlueprintError as exc:
        _raise_blueprint_http(exc)
    db.commit()
    db.refresh(bp)
    return {"blueprint": _record_for(db, ctx, bp), **result, "approval_card": _card_for(db, ctx, bp, result["approval_card"])}


@router.post("/{blueprint_id}/approve-prod", dependencies=[HUMAN, MANAGER])
def post_approve_prod_blueprint(
    blueprint_id: UUID,
    body: ApproveProdBlueprintRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Unified pre-prod human approval: enforce SoD + scorecard + write_approved, mint prod secret, activate & promote."""
    if body.confirm_approve is not True:
        raise HTTPException(status_code=400, detail="confirm_approve must be true to approve production rollout.")
    bp = _get_blueprint_or_404(db, ctx.workspace_id, blueprint_id)
    app = _get_app_or_404(db, ctx.workspace_id, bp.app_id)
    try:
        result = approve_prod_blueprint(
            db, ctx.workspace_id, app, bp, actor_id=person, image_digest=body.image_digest,
            commit_sha=body.commit_sha, image_ref=body.image_ref, source_run_id=body.source_run_id,
            release_id=body.release_id, approval_grant_id=body.approval_grant_id,
        )
    except BlueprintError as exc:
        _raise_blueprint_http(exc)
    db.commit()
    db.refresh(bp)
    return {"blueprint": _record_for(db, ctx, bp), **result, "approval_card": _card_for(db, ctx, bp, result["approval_card"])}
