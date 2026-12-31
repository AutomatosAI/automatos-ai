"""PRD-326 Wave 2A (US-202): Automation Blueprint staging & unified pre-prod approval lifecycle.

Implements:
- ``stage_blueprint``: explicit human confirmation of rendered ``stg`` preview, isolated
  ``stg`` HMAC secret minting (fingerprint-only persisted), deterministic ``stg`` workflow
  registration & activation, ``staged_by`` recording, and ``PRD-313`` audit events.
- ``approve_prod_blueprint``: strict monorepo + scorecard + immutable digest + provenance +
  ``write_approved`` Composio check + separation-of-duties (PR author, blueprint composer,
  workflow activator) + bound ``ApprovalGrant(SUBJECT_PDLC_BLUEPRINT)`` + isolated ``prod``
  secret minting + deterministic ``prod`` workflow activation + ``PdlcEnvironmentPromotion``.
"""

from __future__ import annotations

import hmac
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core import editions
from core.models.approval_grants import ApprovalGrant, SUBJECT_PDLC_BLUEPRINT
from core.models.pdlc_approvals import PDLC_APPROVAL_POLICIES
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_blueprints import (
    BLUEPRINT_STATUS_ACTIVE,
    BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL,
    BLUEPRINT_STATUS_DRAFT,
    BLUEPRINT_STATUS_STAGED,
    PdlcAutomationBlueprint,
    SECRET_DELIVERY_EXTERNAL_SECRETS,
)
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    BRIDGE_MODE_GITOPS_PR,
    ENV_STATUS_ARCHIVED,
    PROMOTION_STATUS_PENDING,
    PROMOTION_STATUS_PR_OPENED,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.services.approval_grants import create_grant, grant_grant, is_authorising
from core.workspaces.audit import AuditService
from services.pdlc.approvals import get_approval_policy, policy_rules
from services.pdlc.blueprint_composer import (
    BlueprintError,
    SECRET_ENV_KEY_DEFAULT,
    _blueprint_guardrails,
    allowlist_sha256,
    build_approval_card,
    inspect_write_connection,
    normalize_allowlist,
    normalize_redact_fields,
    render_blueprint_yaml,
    render_companion_workflow_yaml,
    slugify,
)
from services.pdlc.ha_guardrails import evaluate_app_multi_replica_advisories
from services.pdlc.change_build import NOT_OF_THIS_CHANGE, change_is_of_app, commit_is_of_change
from services.pdlc.change_proof import PDLC_WORKFLOW_NAMES
from services.pdlc.cluster_agent_service import ClusterAgentError, enqueue_promotion_deploy_job
from services.pdlc.env_presets import serialize_promotion
from services.pdlc.gitops_bridge import (
    GitOpsBridgeError,
    open_gitops_promotion_pr,
    validate_commit_ref,
    validate_immutable_image_ref,
    verify_provenance_for_promotion,
)
from services.pdlc.scorecard import _run_author_user_ids, build_verification_scorecard
from services.pdlc.secret_bridge import (
    SecretBridgeError,
    assert_no_plaintext_secrets,
    build_secret_metadata_entry,
    dispatch_secret_sync,
    mint_env_webhook_secret,
    restaging_rollout_annotation,
)
from services.workflow_engine import by_itself, confirm, people, store
from services.workflow_engine.approval_independence import stricter_org_lock
from services.workflow_engine.checks import checks_to_read

logger = logging.getLogger(__name__)


def _effective_org_lock(source_run: Optional[WorkflowRun]) -> str:
    live_lock = editions.current().independent_approval_lock
    record = source_run.record if (source_run is not None and isinstance(source_run.record, Mapping)) else {}
    snap = record.get("approval_policy_snapshot") if isinstance(record.get("approval_policy_snapshot"), Mapping) else {}
    snap_lock = snap.get("org_lock") if isinstance(snap.get("org_lock"), str) else None
    return stricter_org_lock(snap_lock, live_lock)


def _requires_independent_approval(
    db: Session, workspace_id: UUID, source_run: Optional[WorkflowRun] = None,
) -> bool:
    eff_lock = _effective_org_lock(source_run)
    if eff_lock != editions.LOCK_OFF:
        return True
    pol = get_approval_policy(db, workspace_id)
    if not bool(policy_rules(pol["policy"], org_lock=eff_lock).get("asker_may_approve_sensitive", True)):
        return True
    record = source_run.record if (source_run is not None and isinstance(source_run.record, Mapping)) else {}
    snap_policy = record.get("approval_policy")
    if isinstance(snap_policy, str) and snap_policy in PDLC_APPROVAL_POLICIES:
        return not bool(policy_rules(snap_policy, org_lock=eff_lock).get("asker_may_approve_sensitive", True))
    return False


def _blocked_self_approvers(
    db: Session,
    workspace_id: UUID,
    bp: PdlcAutomationBlueprint,
    source_run: WorkflowRun,
    grant: Optional[ApprovalGrant],
) -> Tuple[set[str], list[str]]:
    author_ids, unlinked_authors = _run_author_user_ids(db, workspace_id, source_run)
    blocked: set[str] = set()
    for uid in (*author_ids, bp.created_by, bp.staged_by):
        if uid is not None:
            blocked.update({str(uid), f"user:{uid}"})
    facts = source_run.facts if isinstance(source_run.facts, Mapping) else {}
    for key in ("started_by_user_id", "pr_author_user_id", "author_user_id"):
        if facts.get(key) is not None:
            blocked.update({str(facts[key]), f"user:{facts[key]}"})
    details = grant.details if (grant is not None and isinstance(grant.details, Mapping)) else {}
    for key in ("requested_by", "pr_author_user_id", "author_user_id", "blueprint_composer_user_id", "staged_by"):
        if details.get(key) is not None:
            blocked.update({str(details[key]), f"user:{details[key]}"})
    return blocked, unlinked_authors


def _assert_separation_of_duties(
    db: Session,
    workspace_id: UUID,
    actor_id: int,
    bp: PdlcAutomationBlueprint,
    source_run: WorkflowRun,
    grant: Optional[ApprovalGrant],
) -> None:
    if not _requires_independent_approval(db, workspace_id, source_run):
        return
    eff_lock = _effective_org_lock(source_run)
    blocked, unlinked_authors = _blocked_self_approvers(db, workspace_id, bp, source_run, grant)
    if eff_lock != editions.LOCK_OFF and unlinked_authors:
        raise BlueprintError(
            "Automatos cannot tell who made this change: a GitHub account on it is not linked to anyone here. An admin has to link it first.",
            status_code=403,
        )
    if str(actor_id) in blocked or f"user:{actor_id}" in blocked:
        raise BlueprintError(
            "This workspace wants a second person here. You made this change, or set up or staged this automation, so somebody else has "
            "to approve it.",
            status_code=403,
        )
    if grant is not None and grant.granted_by is not None and str(grant.granted_by) in blocked:
        raise BlueprintError(
            "ApprovalGrant was granted by an actor blocked under independent approval separation of duties.",
            status_code=403,
        )


def _lock_blueprint(db: Session, workspace_id: UUID, blueprint_id: UUID) -> PdlcAutomationBlueprint:
    locked = (
        db.query(PdlcAutomationBlueprint)
        .filter(
            PdlcAutomationBlueprint.id == blueprint_id,
            PdlcAutomationBlueprint.workspace_id == workspace_id,
        )
        .with_for_update()
        .first()
    )
    if locked is None:
        raise BlueprintError("Automation blueprint not found.", status_code=404)
    return locked


def _assert_stage_confirmation(
    bp: PdlcAutomationBlueprint,
    *,
    confirmed: bool,
    confirmed_connector_action: str,
    confirmed_allowlist: Sequence[str],
    confirmed_redact_fields: Sequence[str],
    confirmed_webhook_profile: str,
) -> Dict[str, Any]:
    if confirmed is not True:
        raise BlueprintError("Explicit human confirmation (confirmed=true) is required to stage.", status_code=400)
    meta = bp.secret_metadata if isinstance(bp.secret_metadata, Mapping) else {}
    stg = meta.get("stg_preview") if isinstance(meta.get("stg_preview"), Mapping) else {}
    expected_action = str(stg.get("connector_action") or "").strip().lower()
    if str(confirmed_connector_action or "").strip().lower() != expected_action:
        raise BlueprintError("confirmed_connector_action does not match the staged blueprint preview.", status_code=409)
    if str(confirmed_webhook_profile or "").strip().lower() != str(bp.webhook_profile or "").strip().lower():
        raise BlueprintError("confirmed_webhook_profile does not match the staged blueprint preview.", status_code=409)
    expected_redact = set(stg.get("redact_fields") or ())
    actual_redact = set(normalize_redact_fields(confirmed_redact_fields))
    if actual_redact != expected_redact:
        raise BlueprintError("confirmed_redact_fields does not match the staged blueprint preview.", status_code=409)
    expected_hash = str(stg.get("allowlist_sha256") or "")
    actual_hash = allowlist_sha256(normalize_allowlist(confirmed_allowlist))
    if not expected_hash or not hmac.compare_digest(expected_hash, actual_hash):
        raise BlueprintError("confirmed_allowlist does not match the staged blueprint preview.", status_code=409)
    return dict(stg)


def _confirm_version_for_activation(
    db: Session,
    workspace_id: UUID,
    def_id: UUID,
    version: WorkflowVersion,
    *,
    actor_id: int,
    allow_same_actor: bool,
) -> None:
    store.definition(db, workspace_id, def_id, lock=True)
    checks = checks_to_read(db, workspace_id)
    if not confirm.waits(version, store.body_of(version), checks):
        return
    try:
        store.let_run(db, workspace_id, def_id, version.version, actor_id)
    except confirm.CannotConfirm:
        if not allow_same_actor:
            raise
        now = datetime.now(timezone.utc)
        version.yeses = [*version.yeses, {"by": actor_id, "at": now.isoformat()}]
        version.confirmed_by = actor_id
        version.confirmed_at = now
        db.flush()


def _could_not_activate(env_name: str, exc: Exception) -> BlueprintError:
    """The workflow engine's own refusals are written for the person. Anything else (the database, a bug) goes to the log only."""
    said = f"Failed to activate {env_name} companion workflow"
    if isinstance(exc, (ValueError, LookupError, PermissionError)) and not isinstance(exc, (KeyError, IndexError)):
        return BlueprintError(f"{said}: {exc}", status_code=409)
    logger.error("%s", said, exc_info=exc)
    return BlueprintError(f"{said}. The server's log says why.", status_code=409)


def _register_and_activate_companion(
    db: Session, workspace_id: UUID, *, app: PdlcApp, bp: PdlcAutomationBlueprint,
    env_name: str, connector_action: str, redact_fields: Sequence[str],
    account_alias: Optional[str], use_composio_step: bool, secret_value: str,
    saved_by: int, activated_by: int, allow_same_actor_confirm: bool,
) -> Tuple[UUID, UUID]:
    slug = f"{slugify(app.name, limit=24)}-{env_name}-{bp.id.hex[:6]}"
    wf_yaml = render_companion_workflow_yaml(
        db, workflow_slug=slug, title=f"{app.name} {bp.trigger_event} ({env_name.upper()})",
        trigger_event=bp.trigger_event, webhook_profile=bp.webhook_profile, redact_fields=redact_fields,
        env_name=env_name, connector_action=connector_action, account_alias=account_alias,
        use_composio_step=use_composio_step,
    )
    saved = store.create(
        db, workspace_id, wf_yaml, saved_by=saved_by,
        note=f"PRD-326 companion workflow ({env_name}) for blueprint {bp.id}",
        allow_blueprint_grant=use_composio_step,
    )
    _confirm_version_for_activation(
        db, workspace_id, saved.definition_id, saved, actor_id=activated_by, allow_same_actor=allow_same_actor_confirm,
    )
    start_row, _ = by_itself.turn_on(
        db, workspace_id, saved.definition_id, by=activated_by,
        secret=secret_value, signature_profile=bp.webhook_profile,
    )
    return saved.definition_id, start_row.id


def _load_env_row(db: Session, workspace_id: UUID, app_id: UUID, env_name: str) -> Optional[PdlcAppEnvironment]:
    return (
        db.query(PdlcAppEnvironment)
        .filter(
            PdlcAppEnvironment.workspace_id == workspace_id,
            PdlcAppEnvironment.app_id == app_id,
            PdlcAppEnvironment.env_name == env_name,
            PdlcAppEnvironment.status != ENV_STATUS_ARCHIVED,
        )
        .first()
    )


def _audit_stage_events(
    db: Session, workspace_id: UUID, actor_id: int, app_id: UUID, bp_id: UUID,
    stg_def_id: UUID, stg_fp: str, delivery_mode: str,
) -> None:
    audit = AuditService(db)
    audit.add(
        workspace_id, actor_id, "pdlc.secret.minted",
        resource_type="pdlc_automation_blueprint", resource_id=str(bp_id),
        details={"env_name": "stg", "fingerprint_sha256": stg_fp, "delivery_mode": delivery_mode},
    )
    audit.add(
        workspace_id, actor_id, "pdlc.blueprint.staged",
        resource_type="pdlc_automation_blueprint", resource_id=str(bp_id),
        details={"app_id": str(app_id), "stg_workflow_id": str(stg_def_id), "fingerprint_sha256": stg_fp},
    )


def _persist_stage_state_and_audit(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, *,
    actor_id: int, stg: Mapping[str, Any], stg_def_id: UUID, stg_secret: str,
    stg_fp: str, delivery_mode: str, dispatch: Mapping[str, Any],
) -> None:
    meta = dict(bp.secret_metadata or {})
    envs_meta = dict(meta.get("envs") or {})
    envs_meta["stg"] = build_secret_metadata_entry(
        "stg", secret_env_key=SECRET_ENV_KEY_DEFAULT, fingerprint_sha256=stg_fp,
        delivery_mode=delivery_mode, dispatch=dispatch,
    )
    advisories = evaluate_app_multi_replica_advisories(db, workspace_id, app)
    meta["envs"] = envs_meta
    meta["advisories"] = advisories
    meta["guardrails"] = _blueprint_guardrails(multi_replica_advisories=advisories)
    bp.secret_metadata = meta
    bp.companion_workflow_ids = {**dict(bp.companion_workflow_ids or {}), "stg": str(stg_def_id)}
    bp.staged_by = actor_id
    bp.status = BLUEPRINT_STATUS_STAGED
    bp.blueprint_yaml, bp.digest_sha256 = render_blueprint_yaml(
        blueprint_short_id=f"bp_{bp.id.hex[:8]}", app_id=app.id, app_slug=slugify(app.name),
        spec_deliverable_id=bp.spec_deliverable_id or bp.id, trigger_event=bp.trigger_event,
        webhook_profile=bp.webhook_profile, connector_action=str(stg["connector_action"]),
        redact_fields=list(stg.get("redact_fields") or ()), secret_delivery_mode=delivery_mode,
        stg_status="active", prod_status="staged_pending_approval", prod_approval_grant_id=bp.prod_approval_grant_id,
        multi_replica_advisories=advisories,
    )
    assert_no_plaintext_secrets(bp.blueprint_yaml, (stg_secret,))
    assert_no_plaintext_secrets(bp.secret_metadata, (stg_secret,))
    _audit_stage_events(db, workspace_id, actor_id, app.id, bp.id, stg_def_id, stg_fp, delivery_mode)
    db.flush()


def stage_blueprint(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, *,
    actor_id: int, confirmed: bool, confirmed_connector_action: str,
    confirmed_allowlist: Sequence[str], confirmed_redact_fields: Sequence[str], confirmed_webhook_profile: str,
) -> Dict[str, Any]:
    """Validate explicit staging confirmation, mint isolated ``stg`` secret, and activate ``stg`` workflow."""
    bp = _lock_blueprint(db, workspace_id, bp.id)
    if bp.status not in (BLUEPRINT_STATUS_DRAFT, BLUEPRINT_STATUS_STAGED):
        raise BlueprintError(f"Blueprint in status '{bp.status}' cannot be staged.", status_code=409)
    stg = _assert_stage_confirmation(
        bp, confirmed=confirmed, confirmed_connector_action=confirmed_connector_action,
        confirmed_allowlist=confirmed_allowlist, confirmed_redact_fields=confirmed_redact_fields,
        confirmed_webhook_profile=confirmed_webhook_profile,
    )
    stg_secret, stg_fp = mint_env_webhook_secret(bp.webhook_profile)
    delivery_mode = str((bp.secret_metadata or {}).get("secret_delivery_mode") or SECRET_DELIVERY_EXTERNAL_SECRETS)
    stg_env = _load_env_row(db, workspace_id, app.id, "stg")
    rollout_ann = restaging_rollout_annotation(db, workspace_id, app.id, stg_env, delivery_mode, stg_fp)
    try:
        dispatch = dispatch_secret_sync(
            delivery_mode, workspace_slug=str(workspace_id)[:12], app_slug=slugify(app.name), env_name="stg",
            secret_env_key=SECRET_ENV_KEY_DEFAULT, secret_value=stg_secret,
            bridge_config=stg_env.bridge_config if stg_env else None,
            db=db, workspace_id=workspace_id, target_namespace=stg_env.namespace if stg_env else None,
            actor_id=actor_id, rollout_restart_annotation=rollout_ann,
        )
    except SecretBridgeError as exc:
        raise BlueprintError(str(exc), status_code=422) from None
    try:
        stg_def_id, stg_start_id = _register_and_activate_companion(
            db, workspace_id, app=app, bp=bp, env_name="stg", connector_action=str(stg["connector_action"]),
            redact_fields=list(stg.get("redact_fields") or ()), account_alias=None, use_composio_step=False,
            secret_value=stg_secret, saved_by=actor_id, activated_by=actor_id, allow_same_actor_confirm=True,
        )
    except Exception as exc:  # noqa: BLE001 — map workflow engine errors cleanly
        raise _could_not_activate("staging", exc) from None
    _persist_stage_state_and_audit(
        db, workspace_id, app, bp, actor_id=actor_id, stg=stg, stg_def_id=stg_def_id,
        stg_secret=stg_secret, stg_fp=stg_fp, delivery_mode=delivery_mode, dispatch=dispatch,
    )
    return {
        "stg_workflow_id": str(stg_def_id), "stg_webhook_start_id": str(stg_start_id),
        "secret_fingerprint_sha256": stg_fp, "approval_card": build_approval_card(db, workspace_id, app, bp),
    }


def _load_and_verify_source_run(
    db: Session, workspace_id: UUID, app: PdlcApp, run_id: Optional[UUID],
) -> WorkflowRun:
    if run_id is None:
        raise BlueprintError("source_run_id with a green VerificationScorecard is required for prod approval.", status_code=400)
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
        raise BlueprintError("Linked PDLC change run not found in this workspace.", status_code=404)
    if not change_is_of_app(db, app, run):
        raise BlueprintError("Linked source_run_id does not belong to this PDLC app.", status_code=403)
    if not build_verification_scorecard(db, workspace_id, run).get("is_verified_good"):
        raise BlueprintError("Production approval requires a green VerificationScorecard on source_run_id.", status_code=409)
    return run


def _assert_grant_actor_and_bindings(
    db: Session, workspace_id: UUID, grant: ApprovalGrant, base_details: Mapping[str, Any],
) -> None:
    raw_by = str(grant.granted_by or "").strip()
    granter_str = raw_by[5:] if raw_by.startswith("user:") else raw_by
    if not granter_str.isdigit():
        raise BlueprintError("ApprovalGrant granted_by must identify a workspace manager.", status_code=403)
    granter_id = int(granter_str)
    if not people.People(people.members_of(db, workspace_id), {}).may(granter_id, "workspace:manage"):
        raise BlueprintError("ApprovalGrant granter lacks workspace:manage permission.", status_code=403)
    existing = grant.details if isinstance(grant.details, Mapping) else {}
    for key in ("app_id", "blueprint_id", "env_name", "image_digest", "commit_sha", "connector_action"):
        prior = existing.get(key)
        expected = base_details.get(key)
        if prior is not None and expected is not None and str(prior).strip().lower() != str(expected).strip().lower():
            raise BlueprintError(f"ApprovalGrant '{key}' binding does not match target blueprint.", status_code=403)


def _lock_existing_grant(
    db: Session, workspace_id: UUID, bp: PdlcAutomationBlueprint, approval_grant_id: int, base_details: Mapping[str, Any],
) -> ApprovalGrant:
    grant = (
        db.query(ApprovalGrant)
        .filter(
            ApprovalGrant.id == approval_grant_id,
            ApprovalGrant.workspace_id == workspace_id,
            ApprovalGrant.subject_type == SUBJECT_PDLC_BLUEPRINT,
        )
        .with_for_update()
        .first()
    )
    if grant is None or not is_authorising(grant) or str(grant.subject_id) != str(bp.id):
        raise BlueprintError("ApprovalGrant is missing, expired, revoked, or not bound to this blueprint.", status_code=403)
    used = (
        db.query(PdlcAutomationBlueprint.id)
        .filter(
            PdlcAutomationBlueprint.workspace_id == workspace_id,
            PdlcAutomationBlueprint.prod_approval_grant_id == grant.id,
            PdlcAutomationBlueprint.id != bp.id,
        )
        .first()
    )
    if used is not None:
        raise BlueprintError("ApprovalGrant is already bound to another blueprint.", status_code=409)
    _assert_grant_actor_and_bindings(db, workspace_id, grant, base_details)
    grant.details = {**dict(grant.details or {}), **base_details}
    db.flush()
    return grant


def _lock_or_issue_grant(
    db: Session, workspace_id: UUID, *, actor_id: int, app: PdlcApp, bp: PdlcAutomationBlueprint,
    approval_grant_id: Optional[int], connector_action: str, app_upper: str,
    account_alias: Optional[str], digest: str, commit_sha: str,
) -> ApprovalGrant:
    base_details = {
        "app_id": str(app.id), "blueprint_id": str(bp.id), "env_name": "prod",
        "image_digest": digest, "commit_sha": commit_sha, "connector_action": connector_action,
        "app_name": app_upper, "account_alias": account_alias,
    }
    if approval_grant_id is not None:
        return _lock_existing_grant(db, workspace_id, bp, approval_grant_id, base_details)
    grant = create_grant(
        db, workspace_id, subject_type=SUBJECT_PDLC_BLUEPRINT, subject_id=str(bp.id),
        reason=f"Unified pre-prod approval for blueprint {bp.id} ({app.name}).", details=base_details,
    )
    grant_grant(grant, granted_by=f"user:{actor_id}", by_blueprint_approve=True)
    db.flush()
    return grant


def _create_prod_promotion(
    db: Session, workspace_id: UUID, *, actor_id: int, app: PdlcApp, prod_env: PdlcAppEnvironment,
    bp: PdlcAutomationBlueprint, source_run: WorkflowRun, grant: ApprovalGrant,
    digest: str, full_ref: str, commit_sha: str, release_id: Optional[UUID],
) -> PdlcEnvironmentPromotion:
    pr_result = None
    has_gitops_repo = isinstance(prod_env.bridge_config, Mapping) and bool(
        str(prod_env.bridge_config.get("gitops_repository") or "").strip()
    )
    if prod_env.deploy_bridge_mode == BRIDGE_MODE_GITOPS_PR and has_gitops_repo:
        try:
            pr_result = open_gitops_promotion_pr(
                db, workspace_id, app, prod_env,
                image_digest=digest, commit_sha=commit_sha, image_ref=full_ref, release_id=release_id,
            )
        except GitOpsBridgeError as exc:
            raise BlueprintError(str(exc), status_code=422) from None
    promo = PdlcEnvironmentPromotion(
        workspace_id=workspace_id, app_id=app.id, environment_id=prod_env.id,
        source_run_id=source_run.id, release_id=release_id, blueprint_id=bp.id,
        image_digest=digest, commit_sha=commit_sha, approval_grant_id=grant.id,
        gitops_pr_url=pr_result.pr_url if pr_result else None,
        gitops_pr_number=pr_result.pr_number if pr_result else None,
        status=PROMOTION_STATUS_PR_OPENED if pr_result else PROMOTION_STATUS_PENDING,
        health_summary={"blueprint_id": str(bp.id)}, promoted_by=actor_id,
    )
    db.add(promo)
    db.flush()
    if prod_env.deploy_bridge_mode == BRIDGE_MODE_CLUSTER_AGENT:
        try:
            enqueue_promotion_deploy_job(
                db, workspace_id, app=app, env=prod_env, promo=promo,
                image_digest=digest, image_ref=full_ref, commit_sha=commit_sha, actor_id=actor_id,
            )
        except ClusterAgentError as exc:
            raise BlueprintError(str(exc), status_code=exc.status_code) from None
    return promo


def _verify_prod_prerequisites(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    bp: PdlcAutomationBlueprint,
    *,
    actor_id: int,
    image_digest: str,
    commit_sha: str,
    image_ref: Optional[str],
    source_run_id: Optional[UUID],
    release_id: Optional[UUID],
    approval_grant_id: Optional[int],
) -> Tuple[WorkflowRun, PdlcAppEnvironment, Any, str, str, str, str, list[str]]:
    if bp.status not in (BLUEPRINT_STATUS_STAGED, BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL, BLUEPRINT_STATUS_ACTIVE):
        raise BlueprintError(f"Blueprint must be staged or active before prod approval (current status: '{bp.status}').", status_code=409)
    run = _load_and_verify_source_run(db, workspace_id, app, source_run_id or bp.source_run_id)
    try:
        digest, full_ref = validate_immutable_image_ref(app, image_digest, image_ref)
        clean_sha = validate_commit_ref(commit_sha)
        if not commit_is_of_change(db, run, clean_sha):
            raise BlueprintError(NOT_OF_THIS_CHANGE, status_code=409)
        verify_provenance_for_promotion(db, workspace_id, app, digest=digest, commit_sha=clean_sha, release_id=release_id)
    except GitOpsBridgeError as exc:
        raise BlueprintError(str(exc), status_code=422) from None
    stg = (bp.secret_metadata or {}).get("stg_preview") or {}
    connector_action = str(stg.get("connector_action") or "composio.gmail.gmail_send_email")
    redact_fields = list(stg.get("redact_fields") or ())
    conn_check = inspect_write_connection(db, workspace_id, connector_action)
    if not conn_check.has_write_tier:
        raise BlueprintError(
            f"Workspace requires an active write_approved connection for {conn_check.app_upper} before prod approval.",
            status_code=409,
            extra={"connect_app_card": conn_check.connect_app_card},
        )
    prod_env = _load_env_row(db, workspace_id, app.id, "prod")
    if prod_env is None:
        raise BlueprintError("No active 'prod' environment configured for this PDLC app.", status_code=409)
    pre_grant = (
        db.query(ApprovalGrant)
        .filter(ApprovalGrant.id == approval_grant_id, ApprovalGrant.workspace_id == workspace_id)
        .first()
        if approval_grant_id is not None
        else None
    )
    _assert_separation_of_duties(db, workspace_id, actor_id, bp, run, pre_grant)
    return run, prod_env, conn_check, digest, full_ref, clean_sha, connector_action, redact_fields


def _mint_distinct_prod_secret(bp: PdlcAutomationBlueprint) -> Tuple[str, str]:
    prod_secret, prod_fp = mint_env_webhook_secret(bp.webhook_profile)
    envs_meta = (bp.secret_metadata or {}).get("envs") or {}
    stg_fp = str((envs_meta.get("stg") or {}).get("fingerprint_sha256") or "")
    if stg_fp and hmac.compare_digest(stg_fp, prod_fp):
        prod_secret, prod_fp = mint_env_webhook_secret(bp.webhook_profile)
    return prod_secret, prod_fp


def _audit_prod_events(
    db: Session, workspace_id: UUID, actor_id: int, app: PdlcApp, bp: PdlcAutomationBlueprint,
    promo: PdlcEnvironmentPromotion, prod_def_id: UUID, grant_id: int, prod_fp: str,
    delivery_mode: str, digest: str,
) -> None:
    audit = AuditService(db)
    audit.add(
        workspace_id, actor_id, "pdlc.secret.minted",
        resource_type="pdlc_automation_blueprint", resource_id=str(bp.id),
        details={"env_name": "prod", "fingerprint_sha256": prod_fp, "delivery_mode": delivery_mode},
    )
    audit.add(
        workspace_id, actor_id, "pdlc.blueprint.prod_approved",
        resource_type="pdlc_automation_blueprint", resource_id=str(bp.id),
        details={"app_id": str(app.id), "prod_workflow_id": str(prod_def_id), "approval_grant_id": grant_id},
    )
    audit.add(
        workspace_id, actor_id, "pdlc.promotion.started",
        resource_type="pdlc_environment_promotion", resource_id=str(promo.id),
        resource_name=f"{app.name}:prod",
        details={"app_id": str(app.id), "env_name": "prod", "image_digest": digest, "blueprint_id": str(bp.id)},
    )


def _finalize_prod_state_and_audit(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, *,
    actor_id: int, run: WorkflowRun, grant: ApprovalGrant, promo: PdlcEnvironmentPromotion,
    prod_def_id: UUID, prod_secret: str, prod_fp: str, delivery_mode: str,
    dispatch: Mapping[str, Any], connector_action: str, redact_fields: Sequence[str], digest: str,
) -> None:
    meta = dict(bp.secret_metadata or {})
    envs_meta = dict(meta.get("envs") or {})
    envs_meta["prod"] = build_secret_metadata_entry(
        "prod", secret_env_key=SECRET_ENV_KEY_DEFAULT, fingerprint_sha256=prod_fp,
        delivery_mode=delivery_mode, dispatch=dispatch,
    )
    advisories = evaluate_app_multi_replica_advisories(db, workspace_id, app)
    meta["envs"] = envs_meta
    meta["advisories"] = advisories
    meta["guardrails"] = _blueprint_guardrails(multi_replica_advisories=advisories)
    wf_ids = {**dict(bp.companion_workflow_ids or {}), "prod": str(prod_def_id)}
    grant.details = {**dict(grant.details or {}), "prod_workflow_id": str(prod_def_id)}
    bp.secret_metadata = meta
    bp.companion_workflow_ids = wf_ids
    bp.source_run_id = run.id
    bp.prod_approval_grant_id = grant.id
    bp.status = BLUEPRINT_STATUS_ACTIVE
    bp.blueprint_yaml, bp.digest_sha256 = render_blueprint_yaml(
        blueprint_short_id=f"bp_{bp.id.hex[:8]}", app_id=app.id, app_slug=slugify(app.name),
        spec_deliverable_id=bp.spec_deliverable_id or bp.id, trigger_event=bp.trigger_event,
        webhook_profile=bp.webhook_profile, connector_action=connector_action, redact_fields=redact_fields,
        secret_delivery_mode=delivery_mode, stg_status="active", prod_status="active", prod_approval_grant_id=grant.id,
        multi_replica_advisories=advisories,
    )
    assert_no_plaintext_secrets(bp.blueprint_yaml, (prod_secret,))
    assert_no_plaintext_secrets(bp.secret_metadata, (prod_secret,))
    _audit_prod_events(db, workspace_id, actor_id, app, bp, promo, prod_def_id, grant.id, prod_fp, delivery_mode, digest)
    db.flush()


def _activate_prod_companion(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, prod_env: PdlcAppEnvironment, *,
    source_run: WorkflowRun, actor_id: int, connector_action: str, redact_fields: Sequence[str],
    account_alias: Optional[str],
) -> Tuple[UUID, UUID, str, str, str, Dict[str, Any]]:
    prod_secret, prod_fp = _mint_distinct_prod_secret(bp)
    delivery_mode = str((bp.secret_metadata or {}).get("secret_delivery_mode") or SECRET_DELIVERY_EXTERNAL_SECRETS)
    try:
        dispatch = dispatch_secret_sync(
            delivery_mode, workspace_slug=str(workspace_id)[:12], app_slug=slugify(app.name), env_name="prod",
            secret_env_key=SECRET_ENV_KEY_DEFAULT, secret_value=prod_secret, bridge_config=prod_env.bridge_config,
            db=db, workspace_id=workspace_id, target_namespace=prod_env.namespace, actor_id=actor_id,
        )
    except SecretBridgeError as exc:
        raise BlueprintError(str(exc), status_code=422) from None
    try:
        prod_def_id, prod_start_id = _register_and_activate_companion(
            db, workspace_id, app=app, bp=bp, env_name="prod", connector_action=connector_action,
            redact_fields=redact_fields, account_alias=account_alias, use_composio_step=True,
            secret_value=prod_secret, saved_by=bp.created_by or actor_id, activated_by=actor_id,
            allow_same_actor_confirm=not _requires_independent_approval(db, workspace_id, source_run),
        )
    except Exception as exc:  # noqa: BLE001 — map workflow engine errors cleanly
        raise _could_not_activate("prod", exc) from None
    return prod_def_id, prod_start_id, prod_secret, prod_fp, delivery_mode, dispatch


def _load_live_prod_workflow(db: Session, workspace_id: UUID, bp: PdlcAutomationBlueprint) -> UUID:
    raw_prod_wf = str((bp.companion_workflow_ids or {}).get("prod") or "").strip()
    if not raw_prod_wf:
        raise BlueprintError("Active blueprint is missing its live prod companion workflow ID.", status_code=409)
    prod_wf_uuid = UUID(raw_prod_wf)
    existing_def = (
        db.query(WorkflowDefinition)
        .filter(WorkflowDefinition.id == prod_wf_uuid, WorkflowDefinition.workspace_id == workspace_id)
        .first()
    )
    if existing_def is None:
        raise BlueprintError("Live prod companion workflow not found in this workspace.", status_code=409)
    return prod_wf_uuid


def _renew_active_prod_grant(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, *,
    actor_id: int, run: WorkflowRun, grant: ApprovalGrant, conn_check: Any,
    connector_action: str, redact_fields: Sequence[str], digest: str,
) -> Dict[str, Any]:
    prod_wf_uuid = _load_live_prod_workflow(db, workspace_id, bp)
    prev_grant_id = bp.prod_approval_grant_id
    grant.details = {**dict(grant.details or {}), "prod_workflow_id": str(prod_wf_uuid)}
    bp.prod_approval_grant_id = grant.id
    bp.source_run_id = run.id
    delivery_mode = str((bp.secret_metadata or {}).get("secret_delivery_mode") or SECRET_DELIVERY_EXTERNAL_SECRETS)
    bp.blueprint_yaml, bp.digest_sha256 = render_blueprint_yaml(
        blueprint_short_id=f"bp_{bp.id.hex[:8]}", app_id=app.id, app_slug=slugify(app.name),
        spec_deliverable_id=bp.spec_deliverable_id or bp.id, trigger_event=bp.trigger_event,
        webhook_profile=bp.webhook_profile, connector_action=connector_action, redact_fields=redact_fields,
        secret_delivery_mode=delivery_mode, stg_status="active", prod_status="active", prod_approval_grant_id=grant.id,
    )
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.blueprint.grant_renewed",
        resource_type="pdlc_automation_blueprint", resource_id=str(bp.id),
        details={
            "app_id": str(app.id), "prod_workflow_id": str(prod_wf_uuid),
            "previous_grant_id": prev_grant_id, "approval_grant_id": grant.id, "image_digest": digest,
        },
    )
    db.flush()
    active_start = by_itself.on(db, prod_wf_uuid)
    latest_promo = (
        db.query(PdlcEnvironmentPromotion)
        .filter(PdlcEnvironmentPromotion.workspace_id == workspace_id, PdlcEnvironmentPromotion.blueprint_id == bp.id)
        .order_by(PdlcEnvironmentPromotion.created_at.desc())
        .first()
    )
    prod_fp = str(((bp.secret_metadata or {}).get("envs") or {}).get("prod", {}).get("fingerprint_sha256") or "")
    return {
        "prod_workflow_id": str(prod_wf_uuid), "prod_webhook_start_id": str(active_start.id) if active_start else None,
        "approval_grant_id": grant.id, "renewed": True,
        "promotion": serialize_promotion(latest_promo, env_name="prod") if latest_promo else None,
        "secret_fingerprint_sha256": prod_fp,
        "approval_card": build_approval_card(db, workspace_id, app, bp, conn_check=conn_check),
    }


def approve_prod_blueprint(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, *,
    actor_id: int, image_digest: str, commit_sha: str, image_ref: Optional[str] = None,
    source_run_id: Optional[UUID] = None, release_id: Optional[UUID] = None, approval_grant_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Atomically approve blueprint for prod (or renew grant when already active)."""
    bp = _lock_blueprint(db, workspace_id, bp.id)
    run, prod_env, conn_check, digest, full_ref, clean_sha, connector_action, redact_fields = _verify_prod_prerequisites(
        db, workspace_id, app, bp, actor_id=actor_id, image_digest=image_digest, commit_sha=commit_sha,
        image_ref=image_ref, source_run_id=source_run_id, release_id=release_id, approval_grant_id=approval_grant_id,
    )
    grant = _lock_or_issue_grant(
        db, workspace_id, actor_id=actor_id, app=app, bp=bp, approval_grant_id=approval_grant_id,
        connector_action=connector_action, app_upper=conn_check.app_upper,
        account_alias=conn_check.account_alias, digest=digest, commit_sha=clean_sha,
    )
    if bp.status == BLUEPRINT_STATUS_ACTIVE:
        return _renew_active_prod_grant(
            db, workspace_id, app, bp, actor_id=actor_id, run=run, grant=grant,
            conn_check=conn_check, connector_action=connector_action, redact_fields=redact_fields, digest=digest,
        )
    prod_def_id, prod_start_id, prod_secret, prod_fp, delivery_mode, dispatch = _activate_prod_companion(
        db, workspace_id, app, bp, prod_env, source_run=run, actor_id=actor_id,
        connector_action=connector_action, redact_fields=redact_fields, account_alias=conn_check.account_alias,
    )
    promo = _create_prod_promotion(
        db, workspace_id, actor_id=actor_id, app=app, prod_env=prod_env, bp=bp,
        source_run=run, grant=grant, digest=digest, full_ref=full_ref, commit_sha=clean_sha, release_id=release_id,
    )
    _finalize_prod_state_and_audit(
        db, workspace_id, app, bp, actor_id=actor_id, run=run, grant=grant, promo=promo,
        prod_def_id=prod_def_id, prod_secret=prod_secret, prod_fp=prod_fp, delivery_mode=delivery_mode,
        dispatch=dispatch, connector_action=connector_action, redact_fields=redact_fields, digest=digest,
    )
    return {
        "prod_workflow_id": str(prod_def_id), "prod_webhook_start_id": str(prod_start_id),
        "approval_grant_id": grant.id, "renewed": False,
        "promotion": serialize_promotion(promo, env_name="prod"),
        "secret_fingerprint_sha256": prod_fp,
        "approval_card": build_approval_card(db, workspace_id, app, bp, conn_check=conn_check),
    }
