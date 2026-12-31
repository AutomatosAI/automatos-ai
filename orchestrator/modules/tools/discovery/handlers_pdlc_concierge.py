"""PRD-326 Wave 1 (US-101): Handlers for Auto PDLC Concierge & Composio sync tools."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy import inspect as sa_inspect, text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.models.core import User
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_blueprints import PdlcAutomationBlueprint, SECRET_DELIVERY_EXTERNAL_SECRETS
from core.models.pdlc_environments import BRIDGE_MODE_GITOPS_PR, PdlcEnvironmentPromotion
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.workspaces.audit import AuditService
from modules.policy.roles import workspace_has_permission
from modules.tools.discovery.admin_refusals import admin_refusal
from modules.tools.discovery.handlers_model_keys import _for_a_person_who_may_not
from modules.tools.discovery.owner_only import CLICKED_BY
from modules.tools.execution.blueprint_approval_card import APPROVAL_CARD_KEY
from modules.tools.execution.change_timeline_card import TIMELINE_KEY
from services.deploy_targets.protocol import VALID_DEPLOY_TARGET_KINDS
from services.deploy_targets.registry import (
    list_provider_descriptors,
    list_workspace_deploy_targets,
)
from services.pdlc.blueprint_composer import (
    BlueprintError,
    build_approval_card,
    compose_blueprint,
    serialize_blueprint,
    without_approval_id,
)
from services.pdlc.change_proof import PDLC_WORKFLOW_NAMES, _resolve_pull
from services.pdlc.change_words import Viewer
from services.pdlc.cluster_agent_service import list_cluster_agents
from services.pdlc.env_presets import list_app_environments, serialize_environment, serialize_promotion
from services.pdlc.home import home
from services.pdlc.living_spec import (
    MAX_INLINE_LIVING_SPEC_BYTES,
    SpecCompileError,
    TicketContext,
    WorkspaceWorkerUnavailableError,
    caller_can_read_message,
    compile_living_spec,
    living_spec_file_path,
    register_living_spec_deliverable,
    render_living_spec,
    validate_traceability,
    write_living_spec_file,
)
from services.pdlc.readiness_translator import build_app_human_checks
from services.pdlc.scorecard import build_verification_scorecard
from services.pdlc.ticket_to_merge import resolve_workspace_ticket, start_ticket_to_merge_run
from services.pdlc.timeline import build_change_timeline
from services.workflow_engine import people

logger = logging.getLogger(__name__)

Params = Dict[str, Any]
Answer = Dict[str, Any]


def _actor_id_from_params(params: Mapping[str, Any]) -> Optional[int]:
    clicked = params.get(CLICKED_BY)
    if isinstance(clicked, int) and not isinstance(clicked, bool) and clicked > 0:
        return clicked
    if isinstance(clicked, str) and clicked.startswith("user:") and clicked[5:].isdigit():
        return int(clicked[5:])
    driving = params.get("_driving_user_id")
    if isinstance(driving, int) and not isinstance(driving, bool) and driving > 0:
        return driving
    return None


def _has_workspace_perm(db: Session, workspace_id: UUID, params: Mapping[str, Any], permission: str) -> bool:
    actor_id = _actor_id_from_params(params)
    if actor_id is None:
        return bool(getattr(editions.current(), "anonymous_operator", False))
    roles = people.members_of(db, workspace_id, actor_id).roles.get(actor_id, set())
    return any(workspace_has_permission(role, permission) for role in roles)


def _bridge_is_configured(app: PdlcApp, envs: List[Any]) -> bool:
    mode = str(app.deploy_bridge_mode or BRIDGE_MODE_GITOPS_PR)
    if mode == "custom_executor":
        return bool((app.release_executor_name or "").strip())
    key = "cluster_slug" if mode == "cluster_agent" else "gitops_repository"
    return any(isinstance(e.bridge_config, Mapping) and str(e.bridge_config.get(key) or "").strip() for e in envs)


def _list_apps_sync(db: Session, workspace_id: UUID) -> Answer:
    apps = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id).order_by(PdlcApp.name.asc()).all()
    items: List[Dict[str, Any]] = []
    for app in apps:
        envs = list_app_environments(db, workspace_id, app.id)
        mode = str(app.deploy_bridge_mode or BRIDGE_MODE_GITOPS_PR)
        items.append({
            "id": str(app.id),
            "name": app.name,
            "repository": app.repository,
            "default_branch": app.default_branch,
            "level": app.level,
            "env_preset": app.env_preset,
            "deploy_bridge_mode": mode,
            "environments": [
                {"env_name": e.env_name, "guardrail_mode": e.guardrail_mode, "status": e.status}
                for e in envs
            ],
            "human_checks": build_app_human_checks(
                level=app.level,
                deploy_bridge_mode=mode,
                image_repository=app.image_repository,
                has_environments=bool(envs),
                bridge_configured=_bridge_is_configured(app, envs),
            ),
        })
    return {"success": True, "items": items, "total": len(items)}


async def pdlc_list_apps(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """List workspace PDLC apps with readiness status, env preset summary, and bridge mode."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:read"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:read permission required."}
    return await run_in_threadpool(_list_apps_sync, db, workspace_id)


def _get_app_sync(db: Session, workspace_id: UUID, app_uuid: UUID) -> Answer:
    app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_uuid).first()
    if app is None:
        return {"success": False, "error": "PDLC app not found in this workspace."}
    envs = list_app_environments(db, workspace_id, app.id)
    releases = (
        db.query(PdlcRelease)
        .filter(PdlcRelease.workspace_id == workspace_id, PdlcRelease.app_id == app.id)
        .order_by(PdlcRelease.created_at.desc())
        .limit(5)
        .all()
    )
    promos = (
        db.query(PdlcEnvironmentPromotion)
        .filter(PdlcEnvironmentPromotion.workspace_id == workspace_id, PdlcEnvironmentPromotion.app_id == app.id)
        .order_by(PdlcEnvironmentPromotion.created_at.desc())
        .limit(10)
        .all()
    )
    mode = str(app.deploy_bridge_mode or BRIDGE_MODE_GITOPS_PR)
    env_names = {e.id: e.env_name for e in envs}
    return {
        "success": True,
        "app": {
            "id": str(app.id), "name": app.name, "repository": app.repository,
            "folder": app.folder, "default_branch": app.default_branch, "level": app.level,
            "env_preset": app.env_preset, "deploy_bridge_mode": mode,
            "image_repository": app.image_repository, "provenance_mode": app.provenance_mode,
            "main_baseline": app.main_baseline,
        },
        "environments": [serialize_environment(e) for e in envs],
        "recent_releases": [
            {"id": str(r.id), "status": r.status, "image_digest": r.image_digest, "commit_sha": r.commit_sha}
            for r in releases
        ],
        "recent_promotions": [serialize_promotion(p, env_name=env_names.get(p.environment_id)) for p in promos],
        "human_checks": build_app_human_checks(
            level=app.level, deploy_bridge_mode=mode, image_repository=app.image_repository,
            has_environments=bool(envs), bridge_configured=_bridge_is_configured(app, envs),
        ),
    }


async def pdlc_get_app(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Return full PDLC app config, env promotion chain, baseline, releases, and human_checks."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:read"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:read permission required."}
    try:
        app_uuid = UUID(str(params.get("app_id") or "").strip())
    except (ValueError, TypeError):
        return {"success": False, "error": "Provide a valid UUID for 'app_id'."}
    return await run_in_threadpool(_get_app_sync, db, workspace_id, app_uuid)


def _build_actor_context(db: Session, workspace_id: UUID, actor_id: int) -> Optional[RequestContext]:
    user = db.query(User).filter(User.id == actor_id).first()
    if user is None:
        return None
    return RequestContext(
        workspace_id=workspace_id,
        user=UserContext(
            id=str(user.clerk_user_id or user.id),
            clerk_user_id=user.clerk_user_id,
            email=user.email,
        ),
        auth_type="clerk",
    )


def _load_locked_card(db: Session, workspace_id: UUID, params: Params, actor_id: Optional[int]) -> Optional[Dict[str, Any]]:
    direct = params.get("card")
    if isinstance(direct, dict):
        return direct
    raw_msg = str(params.get("source_message_id") or "").strip()
    if not raw_msg or actor_id is None:
        return None
    from services.chat_interviews import InterviewNotFound, card_on, reply_in_workspace

    try:
        msg_uuid = UUID(raw_msg)
    except (ValueError, TypeError):
        return None
    try:
        msg = reply_in_workspace(db, workspace_id, msg_uuid)
    except InterviewNotFound:
        return None
    ctx = _build_actor_context(db, workspace_id, actor_id)
    if ctx is None or not caller_can_read_message(db, ctx, msg, actor_id):
        return None
    card = card_on(msg, params.get("source_card_id"))
    return dict(card) if isinstance(card, Mapping) else None


def _resolve_optional_app(db: Session, workspace_id: UUID, raw_app_id: Any) -> tuple[Optional[PdlcApp], Optional[str]]:
    if not raw_app_id:
        return None, None
    try:
        app_uuid = UUID(str(raw_app_id))
    except (ValueError, TypeError):
        return None, "Invalid 'app_id' UUID."
    app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_uuid).first()
    return app, None


async def _write_spec_or_inline(workspace_id: UUID, spec: Any) -> tuple[Optional[str], str, Optional[str], Optional[str]]:
    try:
        path = await write_living_spec_file(workspace_id, spec, raise_on_unavailable=True)
        return path, "workspace", None, None
    except WorkspaceWorkerUnavailableError:
        rendered = render_living_spec(spec)
        if len(rendered.encode("utf-8")) > MAX_INLINE_LIVING_SPEC_BYTES:
            return None, "inline", None, "Compiled Living Spec exceeds inline storage limit."
        return living_spec_file_path(spec.spec_id, spec.version), "inline", rendered, None


def _register_and_audit_spec(
    db: Session, workspace_id: UUID, spec: Any, path: str, actor_id: Optional[int],
    storage_type: str, inline_md: Optional[str],
) -> Optional[str]:
    deliv_id = register_living_spec_deliverable(
        db, workspace_id, spec, path, user_id=actor_id, source_type="living_spec",
        storage_type=storage_type, inline_markdown=inline_md,
    )
    if deliv_id:
        AuditService(db).add(
            workspace_id, actor_id, "pdlc.spec.compiled",
            resource_type="living_spec", resource_id=str(deliv_id),
            details={"spec_id": spec.spec_id, "ceremony_tier": spec.ceremony_tier, "digest_sha256": spec.digest_sha256},
        )
        db.commit()
    return deliv_id


async def pdlc_compile_spec(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Compile a locked PRD-306 grill_me_card@1 into an L2 living_spec@1 Deliverable (GDPR-safe)."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:create"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:create permission required."}
    actor_id = _actor_id_from_params(params)
    card = await run_in_threadpool(_load_locked_card, db, workspace_id, params, actor_id)
    if card is None or not card.get("locked"):
        return {"success": False, "error": "Provide a human-locked grill_me_card@1 via 'card' or 'source_message_id'."}
    app, app_err = await run_in_threadpool(_resolve_optional_app, db, workspace_id, params.get("app_id"))
    if app_err:
        return {"success": False, "error": app_err}
    ctx = TicketContext(
        ticket_id=1,
        title=str(params.get("title") or card.get("title") or "Feature Specification").strip(),
        repo=app.repository if app else "workspace/local",
        base_branch=app.default_branch if app else "main",
        risk_tier=str(params.get("risk_tier") or "standard"),
    )
    try:
        spec = compile_living_spec(card, ctx, ceremony_tier=str(params.get("ceremony_tier") or "L2").strip().upper())
    except SpecCompileError as exc:
        return {"success": False, "error": str(exc)}
    path, storage_type, inline_md, write_err = await _write_spec_or_inline(workspace_id, spec)
    if write_err or not path:
        return {"success": False, "error": write_err or "Failed to write compiled Living Spec."}
    deliv_id = await run_in_threadpool(
        _register_and_audit_spec, db, workspace_id, spec, path, actor_id, storage_type, inline_md,
    )
    if not deliv_id:
        return {"success": False, "error": "Failed to register compiled Living Spec Deliverable."}
    return {
        "success": True,
        "deliverable_id": str(deliv_id),
        "spec_id": spec.spec_id,
        "ceremony_tier": spec.ceremony_tier,
        "digest_sha256": spec.digest_sha256,
        "traceability": validate_traceability(spec).to_dict(),
    }


def _validate_start_change_links(
    db: Session, workspace_id: UUID, params: Params,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    clean_spec: Optional[str] = None
    if params.get("spec_deliverable_id") is not None:
        try:
            clean_spec = str(UUID(str(params["spec_deliverable_id"]).strip()))
        except (ValueError, TypeError):
            return None, None, "Invalid UUID for 'spec_deliverable_id'."
        if db.bind is not None and sa_inspect(db.bind).has_table("deliverables"):
            found = db.execute(
                text(
                    "SELECT id FROM deliverables "
                    "WHERE id = :did AND workspace_id = :ws_id AND deleted_at IS NULL"
                ),
                {"did": clean_spec, "ws_id": str(workspace_id)},
            ).fetchone()
            if found is None:
                return None, None, "spec_deliverable_id not found in this workspace."
    clean_bp: Optional[str] = None
    if params.get("blueprint_id") is not None:
        try:
            clean_bp = str(UUID(str(params["blueprint_id"]).strip()))
        except (ValueError, TypeError):
            return None, None, "Invalid UUID for 'blueprint_id'."
    return clean_spec, clean_bp, None


def _start_change_sync(db: Session, workspace_id: UUID, params: Params, actor_id: int) -> Answer:
    try:
        app_uuid = UUID(str(params.get("app_id") or "").strip())
        ticket_id = int(params.get("ticket_id"))
    except (ValueError, TypeError):
        return {"success": False, "error": "Provide a valid UUID 'app_id' and integer 'ticket_id'."}
    clean_spec, clean_bp, link_err = _validate_start_change_links(db, workspace_id, params)
    if link_err:
        return {"success": False, "error": link_err}
    app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_uuid).first()
    if app is None:
        return {"success": False, "error": "PDLC app not found in this workspace."}
    ticket = resolve_workspace_ticket(db, workspace_id, ticket_id)
    if ticket is None:
        return {"success": False, "error": "Ticket not found in this workspace."}
    try:
        run = start_ticket_to_merge_run(
            db, workspace_id, actor_id=actor_id, created_by=f"user:{actor_id}", app=app, ticket=ticket,
        )
    except Exception as exc:  # noqa: BLE001 — surface structured workflow/policy failure cleanly
        logger.warning("[pdlc-concierge] start_change failed: %s", exc)
        return {"success": False, "error": str(exc)}
    facts = dict(run.facts or {}) if isinstance(run.facts, Mapping) else {}
    facts["app_id"] = str(app.id)
    if clean_spec:
        facts["spec_deliverable_id"] = clean_spec
    if clean_bp:
        facts["blueprint_id"] = clean_bp
    if params.get("title"):
        facts["title"] = str(params["title"]).strip()[:240]
    run.facts = facts
    db.flush()
    timeline = build_change_timeline(db, workspace_id, run)
    db.commit()
    return {"success": True, "run_id": str(run.id), "timeline": timeline, "frontend_data": {TIMELINE_KEY: timeline}}


async def pdlc_start_change(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Start a governed take-ticket-to-merge change run and attach a live change_timeline@1 card."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:create"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:create permission required."}
    actor_id = _actor_id_from_params(params)
    if actor_id is None:
        return {"success": False, "error": "A signed-in person is required to start a governed PDLC change run."}
    return await run_in_threadpool(_start_change_sync, db, workspace_id, params, actor_id)


def _list_changes_sync(db: Session, workspace_id: UUID, limit: int) -> Answer:
    runs = (
        db.query(WorkflowRun)
        .join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id)
        .filter(
            WorkflowRun.workspace_id == workspace_id,
            WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES),
        )
        .order_by(WorkflowRun.started_at.desc())
        .limit(limit)
        .all()
    )
    items: List[Dict[str, Any]] = []
    for run in runs:
        facts = run.facts if isinstance(run.facts, Mapping) else {}
        timeline = build_change_timeline(db, workspace_id, run)
        scorecard = build_verification_scorecard(db, workspace_id, run)
        env_badges = {
            s["environment"]: s["status"]
            for s in timeline["stages"]
            if s.get("environment") in ("dev", "stg", "prod")
        }
        items.append({
            "run_id": str(run.id),
            "app_name": timeline["app_name"],
            "title": timeline["title"],
            "overall_status": timeline["overall_status"],
            "pr_number": _resolve_pull(run, dict(facts)),
            "scorecard_verified_good": bool(scorecard.get("is_verified_good")),
            "env_badges": env_badges,
            "updated_at": timeline["updated_at"],
        })
    return {"success": True, "items": items, "total": len(items)}


async def pdlc_list_changes(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """List recent workspace PDLC change runs with timeline stage, PR, scorecard, and env badges."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:read"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:read permission required."}
    raw_limit = params.get("limit", 20)
    limit = max(1, min(int(raw_limit) if isinstance(raw_limit, int) and not isinstance(raw_limit, bool) else 20, 50))
    return await run_in_threadpool(_list_changes_sync, db, workspace_id, limit)


async def pdlc_home(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Read-only front page of PDLC in words, for the person who asks."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:read"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:read permission required."}
    may_run = await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:execute")
    may_edit = await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:update")
    viewer = Viewer(_actor_id_from_params(params), may_run=may_run, may_edit=may_edit)
    return {"success": True, **await run_in_threadpool(home, db, workspace_id, viewer)}


def _sync_composio_sync(db: Session, workspace_id: UUID, actor_id: Optional[int]) -> Answer:
    from api.composio import get_composio_client
    from api.composio_connection_state import sync_dashboard_connections
    from core.composio.client import composio_available, composio_unavailable_reason
    from core.composio.entity_manager import EntityManager

    if not composio_available():
        return {"success": False, "error": composio_unavailable_reason()}
    client = get_composio_client()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_or_create_entity(workspace_id)
    result = sync_dashboard_connections(entity_manager, client, entity, workspace_id)
    AuditService(db).add(
        workspace_id, actor_id, "composio.connections.synced",
        resource_type="composio_connection", resource_id=str(workspace_id),
        details={
            "synced_count": len(result.get("synced") or []),
            "skipped": int(result.get("skipped") or 0),
            "total_active": int(result.get("total_active") or 0),
        },
    )
    db.commit()
    return {"success": True, **result}


async def sync_composio_connections(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Admin-only insert-only Composio dashboard connection sync with read_only scope_tier + audit."""
    if await run_in_threadpool(_for_a_person_who_may_not, db, workspace_id, params) or not await run_in_threadpool(
        _has_workspace_perm, db, workspace_id, params, "workspace:manage"
    ):
        return {"success": False, "error_code": "not_allowed", "error": admin_refusal("platform_sync_composio_connections")}
    actor_id = _actor_id_from_params(params)
    try:
        return await run_in_threadpool(_sync_composio_sync, db, workspace_id, actor_id)
    except Exception as exc:  # noqa: BLE001 — surface clear failure to Auto
        logger.exception("[pdlc-concierge] Composio connection sync failed for ws=%s", workspace_id)
        return {"success": False, "error": f"Composio sync failed: {exc}"}


def _compose_blueprint_sync(db: Session, workspace_id: UUID, params: Params, actor_id: int) -> Answer:
    try:
        app_uuid = UUID(str(params.get("app_id") or "").strip())
        spec_uuid = UUID(str(params.get("spec_deliverable_id") or "").strip())
        raw_run = params.get("source_run_id")
        run_uuid = UUID(str(raw_run).strip()) if raw_run else None
    except (ValueError, TypeError):
        return {"success": False, "error": "Provide valid UUIDs for 'app_id' and 'spec_deliverable_id'."}
    app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_uuid).first()
    if app is None:
        return {"success": False, "error": "PDLC app not found in this workspace."}
    try:
        allowlist = params.get("allowlist") if params.get("allowlist") is not None else params.get("stg_allowlist")
        composed = compose_blueprint(
            db, workspace_id, app=app, spec_deliverable_id=spec_uuid, source_run_id=run_uuid,
            trigger_event=str(params.get("trigger_event") or ""),
            webhook_profile=str(params.get("webhook_profile") or "ddef_hmac"),
            connector_action=str(params.get("connector_action") or ""),
            redact_fields=list(params.get("redact_fields") or []),
            stg_allowlist=list(allowlist or []),
            secret_delivery_mode=str(params.get("secret_delivery_mode") or SECRET_DELIVERY_EXTERNAL_SECRETS),
            actor_id=actor_id, extra_inputs=params,
        )
    except BlueprintError as exc:
        return {"success": False, "error": str(exc)}
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.blueprint.composed",
        resource_type="pdlc_automation_blueprint", resource_id=str(composed.blueprint.id),
        details={"app_id": str(app.id), "trigger_event": composed.blueprint.trigger_event},
    )
    db.commit()
    fd: Dict[str, Any] = {APPROVAL_CARD_KEY: composed.approval_card}
    if composed.connect_app_card is not None:
        fd["connect_app_card"] = composed.connect_app_card
    return {
        "success": True,
        "blueprint": serialize_blueprint(composed.blueprint),
        "connect_app_card": composed.connect_app_card,
        "stg_preview": composed.stg_preview,
        "approval_card": composed.approval_card,
        "frontend_data": fd,
    }


async def pdlc_compose_blueprint(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Compose a sanitized automation_blueprint@1 strictly from a locked living_spec@1."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:create"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:create permission required."}
    actor_id = _actor_id_from_params(params)
    if actor_id is None:
        return {"success": False, "error": "A signed-in person is required to compose an Automation Blueprint."}
    return await run_in_threadpool(_compose_blueprint_sync, db, workspace_id, params, actor_id)


def _get_blueprint_sync(db: Session, workspace_id: UUID, bp_uuid: UUID) -> Answer:
    bp = (
        db.query(PdlcAutomationBlueprint)
        .filter(PdlcAutomationBlueprint.workspace_id == workspace_id, PdlcAutomationBlueprint.id == bp_uuid)
        .first()
    )
    if bp is None:
        return {"success": False, "error": "Automation Blueprint not found in this workspace."}
    app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == bp.app_id).first()
    if app is None:
        return {"success": False, "error": "Linked PDLC app not found in this workspace."}
    # Without the approval's id: a chat is read by people who may not answer approvals.
    card = {**build_approval_card(db, workspace_id, app, bp), "approval_grant_id": None}
    return {
        "success": True,
        "blueprint": without_approval_id(serialize_blueprint(bp)),
        "approval_card": card,
        "frontend_data": {APPROVAL_CARD_KEY: card},
    }


async def pdlc_get_blueprint(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Read-only lookup of a workspace Automation Blueprint and its approval card."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:read"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:read permission required."}
    try:
        bp_uuid = UUID(str(params.get("blueprint_id") or "").strip())
    except (ValueError, TypeError):
        return {"success": False, "error": "Provide a valid UUID for 'blueprint_id'."}
    return await run_in_threadpool(_get_blueprint_sync, db, workspace_id, bp_uuid)


async def pdlc_list_clusters(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Read-only list of workspace outbound Cluster Agents, heartbeat status, and allowed namespaces."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:read"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:read permission required."}
    clusters = await run_in_threadpool(list_cluster_agents, db, workspace_id)
    return {"success": True, "clusters": clusters, "total": len(clusters)}


async def pdlc_list_deploy_targets(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Read-only unified list of workspace deploy targets (cloud hosting + Cluster Agents)."""
    if not await run_in_threadpool(_has_workspace_perm, db, workspace_id, params, "playbooks:read"):
        return {"success": False, "error_code": "not_allowed", "error": "playbooks:read permission required."}
    raw_kind = str(params.get("kind") or "").strip().lower() or None
    if raw_kind is not None and raw_kind not in VALID_DEPLOY_TARGET_KINDS:
        return {"success": False, "error": "kind must be 'cloud_hosting' or 'cluster_agent'."}
    raw_provider = str(params.get("provider") or "").strip().lower() or None
    targets = await run_in_threadpool(
        list_workspace_deploy_targets,
        db,
        workspace_id,
        provider=raw_provider,
        kind=raw_kind,
    )
    providers = list_provider_descriptors()
    return {
        "success": True,
        "targets": [t.to_dict() for t in targets],
        "providers": [p.to_dict() for p in providers],
        "total": len(targets),
    }


PDLC_CONCIERGE_HANDLERS = {
    "platform_pdlc_list_apps": pdlc_list_apps,
    "platform_pdlc_get_app": pdlc_get_app,
    "platform_pdlc_compile_spec": pdlc_compile_spec,
    "platform_pdlc_start_change": pdlc_start_change,
    "platform_pdlc_list_changes": pdlc_list_changes,
    "platform_pdlc_home": pdlc_home,
    "platform_sync_composio_connections": sync_composio_connections,
    "platform_pdlc_compose_blueprint": pdlc_compose_blueprint,
    "platform_pdlc_get_blueprint": pdlc_get_blueprint,
    "platform_pdlc_list_clusters": pdlc_list_clusters,
    "platform_pdlc_list_deploy_targets": pdlc_list_deploy_targets,
}

__all__ = [
    "PDLC_CONCIERGE_HANDLERS",
    "pdlc_compile_spec",
    "pdlc_compose_blueprint",
    "pdlc_get_app",
    "pdlc_get_blueprint",
    "pdlc_home",
    "pdlc_list_apps",
    "pdlc_list_changes",
    "pdlc_list_clusters",
    "pdlc_list_deploy_targets",
    "pdlc_start_change",
    "sync_composio_connections",
]
