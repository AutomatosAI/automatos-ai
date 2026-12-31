"""PRD-326 Wave 1 (US-104): Unified Live Change Timeline (``change_timeline@1``) builder.

Strictly read-only aggregator combining Spec, Pull Request, AI Security Review
(``VerificationScorecard``), Companion Workflow, ``dev`` / ``stg`` / ``prod``
environment promotions, ``ApprovalGrant``, and Compound Learnings into one
plain-English timeline contract for chat cards and PDLC Studio.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.approval_grants import ApprovalGrant, GrantStatus, SUBJECT_PDLC_BLUEPRINT, SUBJECT_PDLC_PROMOTION
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_blueprints import (
    BLUEPRINT_STATUS_ACTIVE,
    BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL,
    BLUEPRINT_STATUS_FAILED,
    BLUEPRINT_STATUS_STAGED,
    PdlcAutomationBlueprint,
)
from core.models.pdlc_clusters import CLUSTER_STATUS_ONLINE, PdlcClusterAgent, PdlcClusterJob
from core.models.pdlc_compound import PdlcCompoundLearning
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    BRIDGE_MODE_GITOPS_PR,
    ENV_STATUS_ARCHIVED,
    PROMOTION_STATUS_AWAITING_APPROVAL,
    PROMOTION_STATUS_DEPLOYING,
    PROMOTION_STATUS_FAILED,
    PROMOTION_STATUS_LIVE,
    PROMOTION_STATUS_PR_OPENED,
    PROMOTION_STATUS_ROLLED_BACK,
    PROMOTION_STATUS_VERIFYING,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.models.workflow_definitions import WorkflowRun
from core.services.notification_links import notice_path
from services.pdlc.change_proof import _resolve_pull
from services.pdlc.scorecard import build_verification_scorecard

CHANGE_TIMELINE_SCHEMA_VERSION = "change_timeline@1"
PDLC_HREF = "/pdlc"
LEARNINGS_HREF = "/pdlc/compound"


def _resolve_app_for_run(db: Session, workspace_id: UUID, facts: Mapping[str, Any]) -> Optional[PdlcApp]:
    raw_app_id = facts.get("app_id")
    if raw_app_id:
        try:
            app_uuid = UUID(str(raw_app_id))
            app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_uuid).first()
            if app is not None:
                return app
        except (ValueError, TypeError):
            pass
    repo = str(facts.get("repo") or "").strip()
    if repo:
        return (
            db.query(PdlcApp)
            .filter(PdlcApp.workspace_id == workspace_id, func.lower(PdlcApp.repository) == repo.lower())
            .first()
        )
    return None


def _promo_stage_status(promo: Optional[PdlcEnvironmentPromotion]) -> str:
    if promo is None:
        return "pending"
    if promo.status == PROMOTION_STATUS_LIVE:
        return "completed"
    if promo.status in (PROMOTION_STATUS_FAILED, PROMOTION_STATUS_ROLLED_BACK):
        return "failed"
    if promo.status == PROMOTION_STATUS_AWAITING_APPROVAL:
        return "action_required"
    if promo.status in (PROMOTION_STATUS_PR_OPENED, PROMOTION_STATUS_DEPLOYING, PROMOTION_STATUS_VERIFYING):
        return "in_progress"
    return "pending"


def _promo_ref_label(env: Optional[PdlcAppEnvironment], promo: Optional[PdlcEnvironmentPromotion]) -> str:
    if promo is None:
        return "Waiting"
    health = promo.health_summary if isinstance(promo.health_summary, Mapping) else {}
    summary = str(health.get("summary") or "").strip()
    if summary:
        return summary
    if promo.status == PROMOTION_STATUS_LIVE:
        if env and env.guardrail_mode == "sandbox":
            return "Ready · emails suppressed"
        if env and env.guardrail_mode == "allowlist":
            return "Ready · allowlist verified"
        return "Live"
    if promo.status == PROMOTION_STATUS_PR_OPENED and promo.gitops_pr_number:
        return f"GitOps PR #{promo.gitops_pr_number} open"
    return promo.status.replace("_", " ").title()


def _spec_stage(run_id: str, facts: Mapping[str, Any]) -> Dict[str, Any]:
    spec_id = facts.get("spec_deliverable_id") or facts.get("spec_id")
    ceremony = str(facts.get("ceremony_tier") or "L2")
    if spec_id:
        return {
            "key": "spec",
            "label": f"Spec Locked ({ceremony})",
            "status": "completed",
            "ref": str(spec_id),
            "href": f"/pdlc/changes/{run_id}#spec",
        }
    return {"key": "spec", "label": "Spec", "status": "pending", "ref": None, "href": None}


def _pr_and_review_stages(
    run_id: str, run: WorkflowRun, facts: Mapping[str, Any], scorecard: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    pull = _resolve_pull(run, dict(facts))
    repo = str(facts.get("repo") or "").strip()
    pr_href = f"https://github.com/{repo}/pull/{pull}" if repo and pull else None
    pr_stage = {
        "key": "code_pr",
        "label": f"Pull Request #{pull}" if pull else "Pull Request",
        "status": "completed" if pull else ("in_progress" if run.state == "running" else "pending"),
        "ref": f"PR #{pull}" if pull else None,
        "href": pr_href,
    }
    verified_good = bool(scorecard.get("is_verified_good"))
    att_ok = bool((scorecard.get("review_attestation") or {}).get("verified"))
    review_status = "completed" if (verified_good or att_ok) else ("in_progress" if pull else "pending")
    review_ref = "Attested" if att_ok else ("Scorecard green" if verified_good else None)
    review_stage = {
        "key": "review",
        "label": "AI Security Review",
        "status": review_status,
        "ref": review_ref,
        "href": f"/pdlc/changes/{run_id}#scorecard",
    }
    return pr_stage, review_stage


def _load_blueprint_for_run(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    facts: Mapping[str, Any],
    prod_promo: Optional[PdlcEnvironmentPromotion],
) -> Optional[PdlcAutomationBlueprint]:
    raw_bp = facts.get("blueprint_id") or (prod_promo.blueprint_id if prod_promo else None)
    if raw_bp:
        try:
            bp = (
                db.query(PdlcAutomationBlueprint)
                .filter(
                    PdlcAutomationBlueprint.workspace_id == workspace_id,
                    PdlcAutomationBlueprint.id == UUID(str(raw_bp)),
                )
                .first()
            )
            if bp is not None:
                return bp
        except (ValueError, TypeError):
            pass
    return (
        db.query(PdlcAutomationBlueprint)
        .filter(
            PdlcAutomationBlueprint.workspace_id == workspace_id,
            PdlcAutomationBlueprint.source_run_id == run_id,
        )
        .order_by(PdlcAutomationBlueprint.created_at.desc())
        .first()
    )


def _blueprint_stage(blueprint: Optional[PdlcAutomationBlueprint], fallback_id: Any) -> Dict[str, Any]:
    if blueprint is None:
        return {
            "key": "blueprint",
            "label": "Companion Automation",
            "status": "completed" if fallback_id else "pending",
            "ref": str(fallback_id) if fallback_id else None,
            "href": None,
        }
    if blueprint.status in (BLUEPRINT_STATUS_STAGED, BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL, BLUEPRINT_STATUS_ACTIVE):
        bp_status = "completed"
    elif blueprint.status == BLUEPRINT_STATUS_FAILED:
        bp_status = "failed"
    else:
        bp_status = "in_progress"
    wf_ids = blueprint.companion_workflow_ids if isinstance(blueprint.companion_workflow_ids, Mapping) else {}
    wf_ref = wf_ids.get("prod") or wf_ids.get("stg")
    return {
        "key": "blueprint",
        "label": "Companion Automation",
        "status": bp_status,
        "ref": "0 LLM tokens · PII redacted",
        "blueprint_id": str(blueprint.id),
        "href": notice_path("workflow", str(wf_ref)) if wf_ref else f"{PDLC_HREF}#blueprints-{blueprint.app_id}",
    }


def _find_prod_approval_grant(
    db: Session,
    workspace_id: UUID,
    run_id: str,
    prod_promo: Optional[PdlcEnvironmentPromotion],
    blueprint: Optional[PdlcAutomationBlueprint] = None,
) -> Optional[ApprovalGrant]:
    grant_ids = [
        gid for gid in (
            prod_promo.approval_grant_id if prod_promo else None,
            blueprint.prod_approval_grant_id if blueprint else None,
        )
        if gid is not None
    ]
    for gid in grant_ids:
        grant = db.query(ApprovalGrant).filter(
            ApprovalGrant.id == gid,
            ApprovalGrant.workspace_id == workspace_id,
        ).first()
        if grant is not None:
            return grant
    subject_ids = [run_id] + ([str(blueprint.id)] if blueprint is not None else [])
    return (
        db.query(ApprovalGrant)
        .filter(
            ApprovalGrant.workspace_id == workspace_id,
            ApprovalGrant.subject_type.in_((SUBJECT_PDLC_PROMOTION, SUBJECT_PDLC_BLUEPRINT)),
            ApprovalGrant.subject_id.in_(subject_ids),
        )
        .order_by(ApprovalGrant.requested_at.desc())
        .first()
    )


def _overall_and_summary(
    stages: List[Dict[str, Any]], prod_promo: Optional[PdlcEnvironmentPromotion], run_status: str,
) -> Tuple[str, str]:
    if any(s["status"] == "failed" for s in stages):
        return "failed", "One stage failed and needs attention before proceeding."
    if prod_promo is not None and prod_promo.status == PROMOTION_STATUS_LIVE:
        return "live", "Verified and live in Production."
    if any(s["status"] == "action_required" for s in stages):
        return (
            "awaiting_prod_approval",
            "Tested in Dev (sandbox) and verified in Staging (allowlist). Ready for your one-click Production approval.",
        )
    if any(s["status"] == "in_progress" for s in stages) or run_status in ("running", "waiting"):
        return "in_progress", "Change is actively progressing through verification and environment rollout."
    return "pending", "Change run initialized and ready for next steps."


def _load_env_and_promo_context(
    db: Session, workspace_id: UUID, run_id: UUID, app: Optional[PdlcApp],
) -> Tuple[Dict[str, PdlcAppEnvironment], Dict[str, Optional[PdlcEnvironmentPromotion]]]:
    envs_by_name: Dict[str, PdlcAppEnvironment] = {}
    if app is not None:
        env_rows = (
            db.query(PdlcAppEnvironment)
            .filter(
                PdlcAppEnvironment.workspace_id == workspace_id,
                PdlcAppEnvironment.app_id == app.id,
                PdlcAppEnvironment.status != ENV_STATUS_ARCHIVED,
            )
            .all()
        )
        envs_by_name = {e.env_name: e for e in env_rows}
    query = db.query(PdlcEnvironmentPromotion).filter(
        PdlcEnvironmentPromotion.workspace_id == workspace_id,
        PdlcEnvironmentPromotion.source_run_id == run_id,
    )
    if app is not None:
        query = query.filter(PdlcEnvironmentPromotion.app_id == app.id)
    latest_by_env_id: Dict[UUID, PdlcEnvironmentPromotion] = {}
    for p in query.order_by(PdlcEnvironmentPromotion.created_at.desc()).all():
        latest_by_env_id.setdefault(p.environment_id, p)
    promos_by_name: Dict[str, Optional[PdlcEnvironmentPromotion]] = {
        name: latest_by_env_id.get(envs_by_name[name].id) if name in envs_by_name else None
        for name in ("dev", "stg", "prod")
    }
    return envs_by_name, promos_by_name


def _approval_stage(
    prod_grant: Optional[ApprovalGrant],
    prod_promo: Optional[PdlcEnvironmentPromotion],
    stg_promo: Optional[PdlcEnvironmentPromotion],
    blueprint_id: Any,
    blueprint: Optional[PdlcAutomationBlueprint] = None,
) -> Dict[str, Any]:
    bp_awaiting = blueprint is not None and blueprint.status in (
        BLUEPRINT_STATUS_STAGED, BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL,
    )
    if prod_grant is not None and prod_grant.status == GrantStatus.GRANTED.value:
        approval_status = "completed"
    elif (
        (prod_grant is not None and prod_grant.status == GrantStatus.PENDING.value)
        or (prod_promo is not None and prod_promo.status == PROMOTION_STATUS_AWAITING_APPROVAL)
        or (stg_promo is not None and stg_promo.status == PROMOTION_STATUS_LIVE and prod_promo is None)
        or bp_awaiting
    ):
        approval_status = "action_required"
    else:
        approval_status = "pending"
    resolved_bp = str(blueprint.id) if blueprint is not None else (str(blueprint_id) if blueprint_id else None)
    return {
        "key": "prod_approval",
        "label": "Approve automation" if resolved_bp else "Approve for production",
        "status": approval_status,
        "approval_grant_id": prod_grant.id if prod_grant is not None else None,
        "blueprint_id": resolved_bp,
    }


def _env_stage(
    key: str, label: str, env_row: Optional[PdlcAppEnvironment], promo: Optional[PdlcEnvironmentPromotion],
) -> Dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "status": _promo_stage_status(promo),
        "ref": _promo_ref_label(env_row, promo),
        "environment": key,
    }


def _learnings_stage(learnings: List[PdlcCompoundLearning], total_count: int) -> Dict[str, Any]:
    items = [
        {
            "id": str(item.id),
            "title": str(item.title),
            "kind": str(item.kind),
            "status": str(item.status),
            "href": f"/pdlc?tab=compound&learning={item.id}",
        }
        for item in learnings[:20]
    ]
    return {
        "key": "learnings",
        "label": "Compound Learnings",
        "status": "completed" if total_count > 0 else "pending",
        "count": total_count,
        "href": LEARNINGS_HREF if total_count > 0 else None,
        "items": items,
    }


def _assemble_stages(
    run_id: str,
    run: WorkflowRun,
    facts: Mapping[str, Any],
    scorecard: Mapping[str, Any],
    envs: Mapping[str, PdlcAppEnvironment],
    promos: Mapping[str, Optional[PdlcEnvironmentPromotion]],
    prod_grant: Optional[ApprovalGrant],
    learnings: List[PdlcCompoundLearning],
    learnings_count: int,
    blueprint: Optional[PdlcAutomationBlueprint] = None,
) -> List[Dict[str, Any]]:
    blueprint_id = (
        str(blueprint.id)
        if blueprint is not None
        else (facts.get("blueprint_id") or (promos["prod"].blueprint_id if promos["prod"] else None))
    )
    pr_stage, review_stage = _pr_and_review_stages(run_id, run, facts, scorecard)
    return [
        _spec_stage(run_id, facts),
        pr_stage,
        review_stage,
        _blueprint_stage(blueprint, blueprint_id),
        _env_stage("dev", "Dev (Sandbox)", envs.get("dev"), promos["dev"]),
        _env_stage("stg", "Staging (Allowlist)", envs.get("stg"), promos["stg"]),
        _approval_stage(prod_grant, promos["prod"], promos["stg"], blueprint_id, blueprint),
        _env_stage("prod", "Production (Live)", envs.get("prod"), promos["prod"]),
        _learnings_stage(learnings, learnings_count),
    ]


def _resolve_cluster_agent_id(
    db: Session,
    workspace_id: UUID,
    envs: Mapping[str, PdlcAppEnvironment],
    promos: Mapping[str, Optional[PdlcEnvironmentPromotion]],
) -> Optional[str]:
    for promo in (promos.get("prod"), promos.get("stg"), promos.get("dev")):
        if promo is None:
            continue
        health = promo.health_summary if isinstance(promo.health_summary, Mapping) else {}
        if health.get("cluster_agent_id"):
            return str(health["cluster_agent_id"])
        if promo.cluster_job_id is not None:
            job = (
                db.query(PdlcClusterJob.cluster_agent_id)
                .filter(PdlcClusterJob.workspace_id == workspace_id, PdlcClusterJob.id == promo.cluster_job_id)
                .first()
            )
            if job is not None:
                return str(job[0])
    for env_name in ("prod", "stg", "dev"):
        env = envs.get(env_name)
        cfg = env.bridge_config if (env is not None and isinstance(env.bridge_config, Mapping)) else {}
        slug = str(cfg.get("cluster_slug") or "").strip().lower()
        if slug:
            row = (
                db.query(PdlcClusterAgent.id)
                .filter(
                    PdlcClusterAgent.workspace_id == workspace_id,
                    PdlcClusterAgent.cluster_slug == slug,
                    PdlcClusterAgent.status == CLUSTER_STATUS_ONLINE,
                )
                .first()
            )
            if row is not None:
                return str(row[0])
    return None


def build_change_timeline(db: Session, workspace_id: UUID, run: WorkflowRun) -> Dict[str, Any]:
    """Build the strictly read-only ``change_timeline@1`` payload for one PDLC workflow run."""
    run_id_str = str(run.id)
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    app = _resolve_app_for_run(db, workspace_id, facts)
    scorecard = build_verification_scorecard(db, workspace_id, run)
    envs, promos = _load_env_and_promo_context(db, workspace_id, run.id, app)
    blueprint = _load_blueprint_for_run(db, workspace_id, run.id, facts, promos["prod"])
    prod_grant = _find_prod_approval_grant(db, workspace_id, run_id_str, promos["prod"], blueprint)
    learnings_query = db.query(PdlcCompoundLearning).filter(
        PdlcCompoundLearning.workspace_id == workspace_id,
        PdlcCompoundLearning.source_run_id == run.id,
    )
    learnings_count = learnings_query.count()
    learnings = learnings_query.order_by(PdlcCompoundLearning.created_at.desc()).limit(20).all()
    stages = _assemble_stages(
        run_id_str, run, facts, scorecard, envs, promos, prod_grant, learnings, learnings_count, blueprint,
    )
    overall, summary = _overall_and_summary(stages, promos["prod"], str(run.state or ""))
    latest_pr = next((p.gitops_pr_url for p in (promos["prod"], promos["stg"], promos["dev"]) if p and p.gitops_pr_url), None)
    cluster_agent_id = _resolve_cluster_agent_id(db, workspace_id, envs, promos)
    bridge_mode = app.deploy_bridge_mode if (app and app.deploy_bridge_mode) else BRIDGE_MODE_GITOPS_PR
    if cluster_agent_id and bridge_mode == BRIDGE_MODE_GITOPS_PR and not latest_pr:
        bridge_mode = BRIDGE_MODE_CLUSTER_AGENT
    updated_dt = run.ended_at or run.started_at or datetime.now(timezone.utc)
    return {
        "schema_version": CHANGE_TIMELINE_SCHEMA_VERSION,
        "run_id": run_id_str,
        "app_id": str(app.id) if app else None,
        "app_name": app.name if app else str(facts.get("repo") or "app"),
        "title": str(facts.get("title") or facts.get("ticket_title") or run.title or f"Change {run_id_str[:8]}"),
        "overall_status": overall,
        "plain_english_summary": summary,
        "stages": stages,
        "deploy_bridge": {
            "mode": bridge_mode,
            "gitops_pr_url": latest_pr,
            "cluster_agent_id": cluster_agent_id,
        },
        "updated_at": updated_dt.isoformat() if hasattr(updated_dt, "isoformat") else str(updated_dt),
    }
