"""PRD-326 Wave 1 (US-102, US-103): PDLC environments, promotions, and GitOps PR bridge API.

Routes:
  - ``GET  /api/v1/pdlc/apps/{app_id}/environments``                   (read-only)
  - ``PUT  /api/v1/pdlc/apps/{app_id}/environments``                   (workspace:manage, audits)
  - ``POST /api/v1/pdlc/apps/{app_id}/environments/apply-preset``      (workspace:manage, audits)
  - ``POST /api/v1/pdlc/apps/{app_id}/environments/{env_name}/promote`` (human + prod gates + provenance)
  - ``GET  /api/v1/pdlc/apps/{app_id}/promotions``                     (read-only)
  - ``POST /api/v1/pdlc/apps/{app_id}/gitops/preview``                 (read-only overlay preview)
  - ``POST /api/v1/pdlc/gitops/reconcile-webhook``                     (timestamp + HMAC-SHA256 verified)
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from core import editions
from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_admin import may_answer_workspace_approvals
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.models.approval_grants import ApprovalGrant, GrantStatus, SUBJECT_PDLC_BLUEPRINT, SUBJECT_PDLC_PROMOTION
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    BRIDGE_MODE_GITOPS_PR,
    ENV_STATUS_ARCHIVED,
    PROMOTION_STATUS_FAILED,
    PROMOTION_STATUS_PENDING,
    PROMOTION_STATUS_PR_OPENED,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.services.approval_grants import create_grant, is_authorising, is_lapsed
from core.workspaces.audit import AuditService
from services.pdlc.approvals import get_approval_policy, policy_rules
from services.pdlc.change_build import NOT_OF_THIS_CHANGE, change_is_of_app, commit_is_of_change
from services.pdlc.change_proof import PDLC_WORKFLOW_NAMES
from services.pdlc.cluster_agent_service import (
    ClusterAgentError,
    enqueue_promotion_deploy_job,
    find_online_cluster_agent,
)
from services.pdlc.env_presets import (
    EnvironmentConfigError,
    apply_env_preset,
    list_app_environments,
    needs_approval,
    serialize_environment,
    serialize_promotion,
    upsert_app_environments,
)
from services.pdlc.gitops_bridge import (
    GitOpsBridgeError,
    ReconcileStateConflictError,
    open_gitops_promotion_pr,
    reconcile_gitops_promotion,
    render_gitops_overlay,
    resolve_workspace_slug,
    validate_commit_ref,
    validate_immutable_image_ref,
    verify_provenance_for_promotion,
    verify_reconcile_signature,
)
from services.pdlc.scorecard import build_verification_scorecard

router = APIRouter(prefix="/api/v1/pdlc", tags=["pdlc-environments"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EXECUTOR = Depends(require_workspace_permission("playbooks:execute"))
MANAGER = Depends(require_workspace_permission("workspace:manage"))
HUMAN = Depends(require_a_person)


class EnvironmentStageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    env_name: str = Field(..., min_length=1, max_length=32)
    stage_order: Optional[int] = Field(default=None, ge=1, le=20)
    namespace: Optional[str] = Field(default=None, max_length=120)
    guardrail_mode: str = Field(default="sandbox", max_length=32)
    require_human_approval: Optional[bool] = None
    replicas: int = Field(default=1, ge=1, le=50)
    deploy_bridge_mode: str = Field(default="gitops_pr", max_length=32)
    bridge_config: Dict[str, Any] = Field(default_factory=dict)
    resource_quota: Optional[Dict[str, str]] = None


class UpdateEnvironmentsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    environments: Optional[List[EnvironmentStageInput]] = Field(default=None, min_length=1, max_length=10)
    stages: Optional[List[EnvironmentStageInput]] = Field(default=None, min_length=1, max_length=10)
    deploy_bridge_mode: Optional[str] = Field(default=None, max_length=32)


class ApplyPresetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: str = Field(default="three_stage_k8s", max_length=32)
    deploy_bridge_mode: Optional[str] = Field(default=None, max_length=32)
    bridge_config: Dict[str, Any] = Field(default_factory=dict)


class PromoteEnvironmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_digest: str = Field(..., min_length=10, max_length=128)
    commit_sha: str = Field(..., min_length=7, max_length=64)
    image_ref: Optional[str] = Field(default=None, max_length=400)
    source_run_id: Optional[UUID] = None
    release_id: Optional[UUID] = None
    blueprint_id: Optional[UUID] = None
    approval_grant_id: Optional[int] = Field(default=None, ge=1)
    request_approval: bool = False


class GitOpsPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    env_name: str = Field(default="prod", min_length=1, max_length=32)
    image_digest: str = Field(..., min_length=10, max_length=128)
    commit_sha: Optional[str] = Field(default=None, min_length=7, max_length=64)
    image_ref: Optional[str] = Field(default=None, max_length=400)


class GitOpsReconcileWebhookRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID
    promotion_id: UUID
    status: str = Field(..., min_length=1, max_length=32)
    health_summary: Dict[str, Any] = Field(default_factory=dict)


def _get_app_or_404(db: Session, workspace_id: UUID, app_id: UUID) -> PdlcApp:
    app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_id).first()
    if app is None:
        raise HTTPException(status_code=404, detail="PDLC app not found.")
    return app


def _requires_independent_prod_approval(db: Session, workspace_id: UUID) -> bool:
    if editions.current().independent_approval_lock != editions.LOCK_OFF:
        return True
    pol = get_approval_policy(db, workspace_id)
    rules = policy_rules(pol["policy"], org_lock=pol["org_lock"])
    return not bool(rules.get("asker_may_approve_sensitive", True))


def _askers_and_authors(grant: Optional[ApprovalGrant], source_run: Optional[WorkflowRun]) -> set[str]:
    """Who asked for the approval, or worked on the change: with a second person needed, none of them counts as one."""
    details = grant.details if grant is not None and isinstance(grant.details, dict) else {}
    authors: set[str] = set()
    for key in ("requested_by", "pr_author_user_id", "author_user_id", "blueprint_composer_user_id"):
        val = details.get(key)
        if val is not None:
            authors.update({str(val), f"user:{val}"})
    if source_run is not None:
        facts = source_run.facts if isinstance(source_run.facts, dict) else {}
        for key in ("started_by_user_id", "pr_author_user_id", "author_user_id"):
            val = facts.get(key)
            if val is not None:
                authors.update({str(val), f"user:{val}"})
        if source_run.started_by is not None:
            authors.update({str(source_run.started_by), f"user:{source_run.started_by}"})
    return authors


def _given_by_an_asker(grant: ApprovalGrant, source_run: Optional[WorkflowRun]) -> bool:
    return grant.granted_by is not None and str(grant.granted_by) in _askers_and_authors(grant, source_run)


def _is_self_approval(grant: ApprovalGrant, actor_id: int, source_run: Optional[WorkflowRun]) -> bool:
    return str(actor_id) in _askers_and_authors(grant, source_run) or _given_by_an_asker(grant, source_run)


def _assert_grant_unused(db: Session, workspace_id: UUID, grant_id: int) -> None:
    already_used = (
        db.query(PdlcEnvironmentPromotion.id)
        .filter(
            PdlcEnvironmentPromotion.workspace_id == workspace_id,
            PdlcEnvironmentPromotion.approval_grant_id == grant_id,
            PdlcEnvironmentPromotion.status != PROMOTION_STATUS_FAILED,
        )
        .first()
    )
    if already_used is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="ApprovalGrant has already been consumed by a previous promotion.",
        )


def _assert_grant_bound_and_unused(
    db: Session,
    workspace_id: UUID,
    grant: ApprovalGrant,
    app: PdlcApp,
    env: PdlcAppEnvironment,
    body: PromoteEnvironmentRequest,
    digest: str,
    commit_sha: str,
) -> None:
    allowed_subjects = {str(app.id)}
    if body.source_run_id is not None:
        allowed_subjects.add(str(body.source_run_id))
    if body.blueprint_id is not None:
        allowed_subjects.add(str(body.blueprint_id))
    if str(grant.subject_id) not in allowed_subjects:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="ApprovalGrant is not bound to this app, change run, or blueprint.")
    details = grant.details if isinstance(grant.details, Mapping) else {}
    if body.blueprint_id is not None and str(grant.subject_id) == str(body.blueprint_id) and str(details.get("app_id") or "") != str(app.id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Blueprint ApprovalGrant must bind details.app_id to the target app.")
    if details.get("blueprint_id") is not None and body.blueprint_id is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="ApprovalGrant is bound to a blueprint_id that was omitted.")
    bindings = (
        ("app_id", str(app.id)),
        ("env_name", env.env_name),
        ("image_digest", digest),
        ("commit_sha", commit_sha),
        ("blueprint_id", str(body.blueprint_id) if body.blueprint_id else None),
    )
    for key, expected in bindings:
        bound = details.get(key)
        if bound is not None and expected is not None and str(bound).lower() != expected.lower():
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"ApprovalGrant '{key}' binding does not match promotion target.")
    _assert_grant_unused(db, workspace_id, grant.id)


def _assert_source_run_matches_app(db: Session, app: PdlcApp, source_run: WorkflowRun) -> None:
    if not change_is_of_app(db, app, source_run):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Linked source_run_id does not belong to this PDLC app or repository.",
        )


def _load_locked_grant(db: Session, workspace_id: UUID, grant_id: Optional[int], env_name: str) -> ApprovalGrant:
    if grant_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Environment '{env_name}' requires an approved human ApprovalGrant (approval_grant_id).",
        )
    grant = (
        db.query(ApprovalGrant)
        .filter(
            ApprovalGrant.id == grant_id,
            ApprovalGrant.workspace_id == workspace_id,
            ApprovalGrant.subject_type.in_((SUBJECT_PDLC_PROMOTION, SUBJECT_PDLC_BLUEPRINT)),
        )
        .with_for_update()
        .first()
    )
    if grant is None or not is_authorising(grant):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="ApprovalGrant is missing, expired, revoked, or not granted for PDLC promotion.",
        )
    return grant


def _verify_scorecard_green(db: Session, workspace_id: UUID, source_run: WorkflowRun, commit_sha: str) -> None:
    scorecard = build_verification_scorecard(db, workspace_id, source_run)
    if not scorecard.get("is_verified_good"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Production promotion requires a green VerificationScorecard on the linked change run.",
        )
    if not commit_is_of_change(db, source_run, commit_sha):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=NOT_OF_THIS_CHANGE)


def _pending_request_of(
    db: Session, workspace_id: UUID, actor_id: int, app: PdlcApp, env: PdlcAppEnvironment, *, digest: str, commit_sha: str,
) -> Optional[ApprovalGrant]:
    """This person's own request for the same build in the same environment, if it still waits. Holds the environment's row until the
    end of the transaction, so that of two clicks at once the second finds what the first one made."""
    db.query(PdlcAppEnvironment.id).filter(
        PdlcAppEnvironment.id == env.id, PdlcAppEnvironment.workspace_id == workspace_id,
    ).with_for_update().one()
    details = ApprovalGrant.details
    waiting = (
        db.query(ApprovalGrant)
        .filter(
            ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.subject_type == SUBJECT_PDLC_PROMOTION,
            ApprovalGrant.subject_id == str(app.id), ApprovalGrant.status == GrantStatus.PENDING.value,
            details["env_name"].astext == env.env_name, details["image_digest"].astext == digest,
            details["commit_sha"].astext == commit_sha, details["requested_by"].astext == str(actor_id),
            details["blueprint_id"].astext.is_(None),
        )
        .order_by(ApprovalGrant.id.desc())
        .all()
    )
    return next((grant for grant in waiting if not is_lapsed(grant)), None)


def _create_pending_promotion_grant(
    db: Session,
    workspace_id: UUID,
    actor_id: int,
    app: PdlcApp,
    env: PdlcAppEnvironment,
    body: PromoteEnvironmentRequest,
    *,
    digest: str,
    commit_sha: str,
) -> Dict[str, Any]:
    asked_already = _pending_request_of(db, workspace_id, actor_id, app, env, digest=digest, commit_sha=commit_sha)
    if asked_already is not None:
        return {"status": "awaiting_approval", "approval_grant_id": asked_already.id, "promotion": None}
    grant = create_grant(
        db,
        workspace_id,
        subject_type=SUBJECT_PDLC_PROMOTION,
        subject_id=str(app.id),
        reason=f"Promote {app.name} to {env.env_name} ({commit_sha[:12]})",
        details={
            "app_id": str(app.id),
            "app_name": app.name,
            "env_name": env.env_name,
            "image_digest": digest,
            "commit_sha": commit_sha,
            "source_run_id": str(body.source_run_id) if body.source_run_id else None,
            "requested_by": actor_id,
        },
    )
    db.commit()
    return {"status": "awaiting_approval", "approval_grant_id": grant.id, "promotion": None}


def _assert_change_of_app(db: Session, app: PdlcApp, source_run: Optional[WorkflowRun]) -> None:
    if source_run is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="source_run_id with a green VerificationScorecard is required for approval-gated promotions.",
        )
    _assert_source_run_matches_app(db, app, source_run)


def _ask_for_approval(
    db: Session, workspace_id: UUID, actor_id: int, app: PdlcApp, env: PdlcAppEnvironment, body: PromoteEnvironmentRequest,
    source_run: Optional[WorkflowRun], *, digest: str, commit_sha: str,
) -> Dict[str, Any]:
    """Nobody is asked about a build that the promotion would refuse: it goes through the same checks, in the same words, first."""
    _assert_change_of_app(db, app, source_run)
    _verify_scorecard_green(db, workspace_id, source_run, commit_sha)
    try:
        verify_provenance_for_promotion(
            db, workspace_id, app, digest=digest, commit_sha=commit_sha, release_id=body.release_id,
        )
    except GitOpsBridgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return _create_pending_promotion_grant(db, workspace_id, actor_id, app, env, body, digest=digest, commit_sha=commit_sha)


def _verify_prod_promotion_gates(
    db: Session,
    ctx: RequestContext,
    actor_id: int,
    app: PdlcApp,
    env: PdlcAppEnvironment,
    body: PromoteEnvironmentRequest,
    source_run: Optional[WorkflowRun],
    digest: str,
    commit_sha: str,
) -> Optional[ApprovalGrant]:
    if not needs_approval(env):
        return None
    if not workspace_permission_granted(db, ctx, "workspace:manage"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="workspace:manage permission is required for approval-gated promotions.",
        )
    _assert_change_of_app(db, app, source_run)
    grant = _load_locked_grant(db, ctx.workspace_id, body.approval_grant_id, env.env_name)
    _assert_grant_bound_and_unused(db, ctx.workspace_id, grant, app, env, body, digest, commit_sha)
    if _requires_independent_prod_approval(db, ctx.workspace_id) and _is_self_approval(grant, actor_id, source_run):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Independent approval policy blocks self-approval of production promotions.",
        )
    _verify_scorecard_green(db, ctx.workspace_id, source_run, commit_sha)
    return grant


def _load_source_run(db: Session, workspace_id: UUID, run_id: Optional[UUID]) -> Optional[WorkflowRun]:
    if run_id is None:
        return None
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
        raise HTTPException(status_code=404, detail="Linked PDLC change run not found in this workspace.")
    return run


def _validate_scoped_release_id(db: Session, workspace_id: UUID, app_id: UUID, release_id: Optional[UUID]) -> None:
    if release_id is None:
        return
    found = (
        db.query(PdlcRelease.id)
        .filter(
            PdlcRelease.id == release_id,
            PdlcRelease.workspace_id == workspace_id,
            PdlcRelease.app_id == app_id,
        )
        .first()
    )
    if found is None:
        raise HTTPException(status_code=404, detail="Linked PDLC release not found for this app and workspace.")


def _env_response(
    db: Session, ctx: RequestContext, app: PdlcApp, rows: List[PdlcAppEnvironment],
) -> Dict[str, Any]:
    # Imported here: it reads this module's promotion rules.
    from api.pdlc_promotion_offer import promotion_offers

    offers = promotion_offers(db, ctx, app, rows)
    return {
        "app_id": str(app.id),
        "env_preset": app.env_preset,
        "deploy_bridge_mode": app.deploy_bridge_mode,
        "environments": [{**serialize_environment(r), "promotion_offer": offers[r.id]} for r in rows],
        "total": len(rows),
    }


@router.get("/apps/{app_id}/environments", dependencies=[VIEWER])
def get_pdlc_app_environments(
    app_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List ordered deployment environments for a PDLC app (read-only)."""
    app = _get_app_or_404(db, ctx.workspace_id, app_id)
    return _env_response(db, ctx, app, list_app_environments(db, ctx.workspace_id, app.id))


@router.put("/apps/{app_id}/environments", dependencies=[HUMAN, MANAGER])
def put_pdlc_app_environments(
    app_id: UUID,
    body: UpdateEnvironmentsRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Replace or update environment stages for a PDLC app (workspace:manage, audited)."""
    stage_inputs = body.environments if body.environments is not None else body.stages
    if not stage_inputs:
        raise HTTPException(status_code=400, detail="Provide a non-empty 'environments' list.")
    app = _get_app_or_404(db, ctx.workspace_id, app_id)
    try:
        rows = upsert_app_environments(
            db, ctx.workspace_id, app, [s.model_dump(exclude_none=True) for s in stage_inputs],
            deploy_bridge_mode=body.deploy_bridge_mode, actor_id=person,
        )
    except EnvironmentConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    db.commit()
    return _env_response(db, ctx, app, rows)


@router.post("/apps/{app_id}/environments/apply-preset", dependencies=[HUMAN, MANAGER])
def post_apply_env_preset(
    app_id: UUID,
    body: ApplyPresetRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Apply a built-in environment preset (``three_stage_k8s`` or ``single_stage``) to an app."""
    app = _get_app_or_404(db, ctx.workspace_id, app_id)
    try:
        rows = apply_env_preset(
            db, ctx.workspace_id, app, preset=body.preset,
            deploy_bridge_mode=body.deploy_bridge_mode, bridge_config=body.bridge_config, actor_id=person,
        )
    except EnvironmentConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    db.commit()
    return _env_response(db, ctx, app, rows)


def _load_active_env_or_404(db: Session, workspace_id: UUID, app_id: UUID, env_name: str) -> PdlcAppEnvironment:
    env = (
        db.query(PdlcAppEnvironment)
        .filter(
            PdlcAppEnvironment.workspace_id == workspace_id,
            PdlcAppEnvironment.app_id == app_id,
            PdlcAppEnvironment.env_name == env_name.strip().lower(),
            PdlcAppEnvironment.status != ENV_STATUS_ARCHIVED,
        )
        .first()
    )
    if env is None:
        raise HTTPException(status_code=404, detail=f"Environment '{env_name}' not found for app.")
    return env


def _maybe_enqueue_cluster_deploy(
    db: Session,
    workspace_id: UUID,
    person: int,
    app: PdlcApp,
    env: PdlcAppEnvironment,
    promo: PdlcEnvironmentPromotion,
    *,
    digest: str,
    full_ref: str,
    commit_sha: str,
) -> Optional[str]:
    if env.deploy_bridge_mode != BRIDGE_MODE_CLUSTER_AGENT:
        return None
    agent, _job = enqueue_promotion_deploy_job(
        db, workspace_id, app=app, env=env, promo=promo,
        image_digest=digest, image_ref=full_ref, commit_sha=commit_sha, actor_id=person,
    )
    return str(agent.id)


def _persist_promotion_and_audit(
    db: Session,
    workspace_id: UUID,
    person: int,
    app: PdlcApp,
    env: PdlcAppEnvironment,
    body: PromoteEnvironmentRequest,
    *,
    digest: str,
    full_ref: str,
    commit_sha: str,
    grant: Optional[ApprovalGrant],
    pr_result: Any,
) -> PdlcEnvironmentPromotion:
    promo = PdlcEnvironmentPromotion(
        workspace_id=workspace_id, app_id=app.id, environment_id=env.id,
        source_run_id=body.source_run_id, release_id=body.release_id, blueprint_id=body.blueprint_id,
        image_digest=digest, commit_sha=commit_sha,
        approval_grant_id=grant.id if grant is not None else None,
        gitops_pr_url=pr_result.pr_url if pr_result else None,
        gitops_pr_number=pr_result.pr_number if pr_result else None,
        status=PROMOTION_STATUS_PR_OPENED if pr_result else PROMOTION_STATUS_PENDING,
        health_summary={"overlay_path": pr_result.overlay_path} if pr_result else {},
        promoted_by=person,
    )
    db.add(promo)
    db.flush()
    cluster_agent_id = _maybe_enqueue_cluster_deploy(
        db, workspace_id, person, app, env, promo, digest=digest, full_ref=full_ref, commit_sha=commit_sha,
    )
    AuditService(db).add(
        workspace_id, person, "pdlc.promotion.started",
        resource_type="pdlc_environment_promotion", resource_id=str(promo.id),
        resource_name=f"{app.name}:{env.env_name}",
        details={
            "app_id": str(app.id), "env_name": env.env_name, "image_digest": digest,
            "commit_sha": commit_sha, "approval_grant_id": promo.approval_grant_id,
            "gitops_pr_url": promo.gitops_pr_url, "cluster_agent_id": cluster_agent_id,
            "cluster_job_id": str(promo.cluster_job_id) if promo.cluster_job_id else None,
        },
    )
    db.commit()
    db.refresh(promo)
    return promo


def _prepare_bridge_for_promotion(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    env: PdlcAppEnvironment,
    *,
    digest: str,
    full_ref: str,
    commit_sha: str,
    release_id: Optional[UUID],
) -> Any:
    verify_provenance_for_promotion(
        db, workspace_id, app, digest=digest, commit_sha=commit_sha, release_id=release_id, released_only=needs_approval(env),
    )
    if env.deploy_bridge_mode == BRIDGE_MODE_CLUSTER_AGENT:
        cfg = env.bridge_config if isinstance(env.bridge_config, Mapping) else {}
        find_online_cluster_agent(db, workspace_id, cluster_slug=cfg.get("cluster_slug"), target_namespace=env.namespace)
        return None
    if env.deploy_bridge_mode == BRIDGE_MODE_GITOPS_PR:
        return open_gitops_promotion_pr(
            db, workspace_id, app, env,
            image_digest=digest, commit_sha=commit_sha, image_ref=full_ref, release_id=release_id,
        )
    return None


@router.post("/apps/{app_id}/environments/{env_name}/promote", status_code=201, dependencies=[HUMAN, EXECUTOR])
def promote_pdlc_environment(
    app_id: UUID,
    env_name: str,
    body: PromoteEnvironmentRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Promote an attested container digest to an app environment stage (enforcing prod gates & provenance)."""
    app = _get_app_or_404(db, ctx.workspace_id, app_id)
    env = _load_active_env_or_404(db, ctx.workspace_id, app.id, env_name)
    _validate_scoped_release_id(db, ctx.workspace_id, app.id, body.release_id)
    source_run = _load_source_run(db, ctx.workspace_id, body.source_run_id)
    try:
        digest, full_ref = validate_immutable_image_ref(app, body.image_digest, body.image_ref)
        commit_sha = validate_commit_ref(body.commit_sha)
    except GitOpsBridgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if body.request_approval and not needs_approval(env):
        # Asking never deploys, also when the setting was turned off after the page was opened.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"{env.env_name} does not need an approval any more, so nobody was asked and nothing was promoted. Check again, then promote it.",
        )
    if body.approval_grant_id is None and body.request_approval:
        return _ask_for_approval(
            db, ctx.workspace_id, person, app, env, body, source_run, digest=digest, commit_sha=commit_sha,
        )
    grant = _verify_prod_promotion_gates(db, ctx, person, app, env, body, source_run, digest, commit_sha)
    try:
        pr_result = _prepare_bridge_for_promotion(
            db, ctx.workspace_id, app, env,
            digest=digest, full_ref=full_ref, commit_sha=commit_sha, release_id=body.release_id,
        )
        promo = _persist_promotion_and_audit(
            db, ctx.workspace_id, person, app, env, body,
            digest=digest, full_ref=full_ref, commit_sha=commit_sha, grant=grant, pr_result=pr_result,
        )
    except GitOpsBridgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except ClusterAgentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    return serialize_promotion(promo, env_name=env.env_name)


@router.get("/apps/{app_id}/promotions", dependencies=[VIEWER])
def list_pdlc_promotions(
    app_id: UUID,
    limit: int = Query(default=25, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List recent environment promotion records for a PDLC app (read-only)."""
    app = _get_app_or_404(db, ctx.workspace_id, app_id)
    envs_by_id = {e.id: e.env_name for e in list_app_environments(db, ctx.workspace_id, app.id, include_archived=True)}
    rows = (
        db.query(PdlcEnvironmentPromotion)
        .filter(
            PdlcEnvironmentPromotion.workspace_id == ctx.workspace_id,
            PdlcEnvironmentPromotion.app_id == app.id,
        )
        .order_by(PdlcEnvironmentPromotion.created_at.desc())
        .limit(limit)
        .all()
    )
    hidden = {} if may_answer_workspace_approvals(db, ctx) else {"approval_grant_id": None}
    return {
        "app_id": str(app.id),
        "promotions": [{**serialize_promotion(r, env_name=envs_by_id.get(r.environment_id)), **hidden} for r in rows],
        "total": len(rows),
    }


@router.post("/apps/{app_id}/gitops/preview", dependencies=[VIEWER])
def preview_gitops_overlay(
    app_id: UUID,
    body: GitOpsPreviewRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Render a zero-plaintext GitOps Kustomize overlay preview for an environment stage (read-only)."""
    app = _get_app_or_404(db, ctx.workspace_id, app_id)
    env = _load_active_env_or_404(db, ctx.workspace_id, app.id, body.env_name)
    try:
        if body.commit_sha is not None:
            validate_commit_ref(body.commit_sha)
        ws_slug = resolve_workspace_slug(db, ctx.workspace_id)
        return render_gitops_overlay(
            app, env, image_digest=body.image_digest, image_ref=body.image_ref, workspace_slug=ws_slug,
        )
    except GitOpsBridgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


def _reconcile_webhook_sync(
    db: Session,
    payload: GitOpsReconcileWebhookRequest,
    delivery_id: Optional[str],
    timestamp_header: Optional[str],
    payload_sha256: str,
) -> Dict[str, Any]:
    promo, deduplicated = reconcile_gitops_promotion(
        db,
        promotion_id=payload.promotion_id,
        workspace_id=payload.workspace_id,
        new_status=payload.status,
        health_summary=payload.health_summary,
        delivery_id=delivery_id,
        timestamp_header=timestamp_header,
        payload_sha256=payload_sha256,
    )
    if not deduplicated:
        db.commit()
        db.refresh(promo)
    return {"reconciled": True, "deduplicated": deduplicated, "promotion": serialize_promotion(promo)}


@router.post("/gitops/reconcile-webhook")
async def receive_gitops_reconcile_webhook(
    request: Request,
    x_automatos_signature_256: Optional[str] = Header(default=None, alias="X-Automatos-Signature-256"),
    x_automatos_timestamp: Optional[str] = Header(default=None, alias="X-Automatos-Timestamp"),
    x_automatos_delivery_id: Optional[str] = Header(default=None, alias="X-Automatos-Delivery-Id"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Timestamp + HMAC-SHA256 verified ArgoCD/Flux reconcile callback advancing workspace promotion status."""
    raw_body = await request.body()
    if not verify_reconcile_signature(raw_body, x_automatos_signature_256, x_automatos_timestamp):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid reconcile webhook signature or timestamp.")
    try:
        payload = GitOpsReconcileWebhookRequest.model_validate_json(raw_body)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid webhook payload: {exc}") from None
    body_sha = hashlib.sha256(raw_body).hexdigest()
    try:
        return await run_in_threadpool(
            _reconcile_webhook_sync, db, payload, x_automatos_delivery_id, x_automatos_timestamp, body_sha,
        )
    except ReconcileStateConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    except GitOpsBridgeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
