"""Server-driven multi-goal prerequisite evaluator (PRD-322 Wave 3 + PRD-326 Wave 1 US-101).

Pure read-only inspection over persisted workspace state (zero DB mutations, zero secrets).
Reload-idempotent across all four canonical goals:
  - ``publish_site``       (LLM key -> GitHub -> Firebase Hosting -> Site PDLC app -> workflow)
  - ``add_feature``        (LLM key -> GitHub -> PDLC app -> Locked living_spec@1)
  - ``connect_automation`` (LLM key -> Composio connection & write scope_tier -> Companion workflow)
  - ``deploy_service``     (GitHub -> Container registry GHCR + attestations -> Env preset -> Deploy Bridge)
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import func, inspect as sa_inspect, text
from sqlalchemy.orm import Session
import yaml

from core import editions
from core.composio.scope_tiers import SCOPE_TIER_STANDARD, SCOPE_TIER_WRITE_APPROVED
from core.llm import providers as llm_registry
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.core import UserApiKey
from core.models.credentials import Credential, CredentialType
from core.models.pdlc_apps import PdlcApp, PROVENANCE_MODES
from core.models.pdlc_clusters import CLUSTER_STATUS_ONLINE, PdlcClusterAgent
from core.models.pdlc_environments import PdlcAppEnvironment
from core.models.workflow_definitions import WorkflowDefinition
from modules.tools.execution.key_card import key_card_part
from modules.tools.execution.setup_card import setup_card_part
from services import provider_access
from services.deploy_targets.registry import list_hosting_provider_ids
from services.workflow_engine import drafts as wf_drafts

GOAL_PUBLISH_SITE = "publish_site"
GOAL_ADD_FEATURE = "add_feature"
GOAL_CONNECT_AUTOMATION = "connect_automation"
GOAL_DEPLOY_SERVICE = "deploy_service"
SUPPORTED_GOALS = (
    GOAL_PUBLISH_SITE,
    GOAL_ADD_FEATURE,
    GOAL_CONNECT_AUTOMATION,
    GOAL_DEPLOY_SERVICE,
)
WORKFLOW_DRAFT_SITE = "draft-site-to-deploy"

_GOAL_ALIASES: Mapping[str, str] = {
    "publish_site": GOAL_PUBLISH_SITE,
    "publish-site": GOAL_PUBLISH_SITE,
    "zero_to_site": GOAL_PUBLISH_SITE,
    "zero-to-site": GOAL_PUBLISH_SITE,
    "draft_site": GOAL_PUBLISH_SITE,
    "draft-site": GOAL_PUBLISH_SITE,
    "website": GOAL_PUBLISH_SITE,
    "site": GOAL_PUBLISH_SITE,
    "add_feature": GOAL_ADD_FEATURE,
    "add-feature": GOAL_ADD_FEATURE,
    "build_feature": GOAL_ADD_FEATURE,
    "new_feature": GOAL_ADD_FEATURE,
    "connect_automation": GOAL_CONNECT_AUTOMATION,
    "connect-automation": GOAL_CONNECT_AUTOMATION,
    "setup_automation": GOAL_CONNECT_AUTOMATION,
    "automation": GOAL_CONNECT_AUTOMATION,
    "deploy_service": GOAL_DEPLOY_SERVICE,
    "deploy-service": GOAL_DEPLOY_SERVICE,
    "deploy_app": GOAL_DEPLOY_SERVICE,
    "service_deploy": GOAL_DEPLOY_SERVICE,
}

_SITE_TARGET_WORDS = frozenset({"site", "website"})
_SITE_PUBLISH_WORDS = frozenset({"publish", "publishing", "deploy", "deploying", "launch", "draft", "firebase"})
_NON_PUBLISH_WORDS = frozenset({"audit", "pentest", "scan", "delete", "remove", "teardown", "destroy"})
_WRITE_TIERS = frozenset({SCOPE_TIER_WRITE_APPROVED, SCOPE_TIER_STANDARD, "full_write"})
_DIRECT_PAYS = frozenset({
    provider_access.PAYS_OWN_KEY,
    provider_access.PAYS_INSTALL_KEY,
    provider_access.PAYS_OWN_SERVER,
})


def normalize_goal(raw: Optional[str]) -> str:
    """Normalize a goal identifier; raises ``ValueError`` for unsupported goals."""
    stripped = str(raw or "").strip()
    cleaned = (stripped or GOAL_PUBLISH_SITE).lower().replace(" ", "_")
    canonical = _GOAL_ALIASES.get(cleaned)
    if canonical is not None:
        return canonical
    words = set(re.findall(r"[a-z0-9]+", cleaned))
    if (words & _SITE_TARGET_WORDS) and (words & _SITE_PUBLISH_WORDS) and not (words & _NON_PUBLISH_WORDS):
        return GOAL_PUBLISH_SITE
    supported = ", ".join(SUPPORTED_GOALS)
    raise ValueError(f"Unsupported onboarding goal '{raw}'. Supported goals: {supported}.")


def _check_llm_key(db: Session, workspace_id: UUID) -> Tuple[bool, Dict[str, Any], Optional[Dict[str, Any]]]:
    rows = (
        db.query(UserApiKey.provider)
        .filter(UserApiKey.workspace_id == workspace_id, UserApiKey.is_active.is_(True))
        .all()
    )
    byok_providers = sorted({str(r[0]).strip().lower() for r in rows if r and r[0]})
    if byok_providers:
        return True, {"providers": byok_providers, "byok_configured": True}, None
    keys_allowed = bool(llm_registry.workspace_keys_allowed())
    access = provider_access.workspace_provider_access(db, workspace_id)
    direct = sorted(
        slug
        for slug, state in access.items()
        if getattr(state, "is_callable", False)
        and (not keys_allowed or getattr(state, "pays", None) in _DIRECT_PAYS)
    )
    if direct:
        return True, {"providers": direct, "byok_configured": False, "install_managed": True}, None
    card = key_card_part({
        "provider": "openrouter",
        "label": "OpenRouter",
        "needs_address": False,
        "reason": "Add an AI provider key so Auto can power your workflow.",
    })
    return False, {"providers": [], "byok_configured": False}, card


def _check_github(db: Session, workspace_id: UUID) -> Tuple[bool, Dict[str, Any], Optional[Dict[str, Any]], str]:
    caps = editions.current()
    gh_app = (
        db.query(Credential.id, Credential.name, Credential.test_status)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
            CredentialType.name == "github_app",
        )
        .order_by(Credential.updated_at.desc(), Credential.id.desc())
        .first()
    )
    if gh_app is not None and str(gh_app.test_status or "").lower() != "expired":
        return True, {"mode": "github_app", "credential_id": int(gh_app.id), "name": str(gh_app.name)}, None, ""
    if caps.calls_composio:
        conn = (
            db.query(ComposioConnection.id, ComposioConnection.alias)
            .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
            .filter(
                ComposioEntity.workspace_id == workspace_id,
                ComposioConnection.app_name == "GITHUB",
                func.lower(ComposioConnection.status) == "active",
            )
            .order_by(ComposioConnection.id.desc())
            .first()
        )
        if conn is not None:
            return True, {"mode": "composio", "alias": str(conn.alias or "default")}, None, ""
        card = {"type": "connect_app@1", "app_name": "GITHUB", "display_name": "GitHub"}
        return False, {"mode": None, "preferred_mode": "composio"}, card, "platform_connect_app"
    card = setup_card_part({
        "credential_type": "github_app",
        "reason": "Connect a GitHub App so Automatos can create a private repo and open pull requests.",
    })
    return False, {"mode": None, "preferred_mode": "github_app"}, card, "platform_show_setup_card"


def _check_deploy_target(db: Session, workspace_id: UUID) -> Tuple[bool, Dict[str, Any], Optional[Dict[str, Any]]]:
    provider_ids = list_hosting_provider_ids()
    rows = (
        db.query(Credential.id, Credential.name, Credential.test_status, CredentialType.name)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
            CredentialType.name.in_(provider_ids),
        )
        .order_by(Credential.updated_at.desc(), Credential.id.desc())
        .all()
    )
    active = [
        {"id": int(r[0]), "name": str(r[1]), "provider": str(r[3])}
        for r in rows
        if str(r[2] or "").lower() != "expired"
    ]
    if active:
        connected_providers = sorted({t["provider"] for t in active})
        return True, {
            "provider": active[0]["provider"],
            "providers": connected_providers,
            "targets": active,
        }, None
    default_provider = "google_firebase_hosting" if "google_firebase_hosting" in provider_ids else (provider_ids[0] if provider_ids else "google_firebase_hosting")
    card = setup_card_part({
        "credential_type": default_provider,
        "reason": "Connect a cloud hosting deploy target (e.g. free Google Firebase Hosting $0 Spark tier) for preview and live deploys.",
    })
    return False, {
        "provider": default_provider,
        "available_providers": list(provider_ids),
        "targets": [],
    }, card


def _check_pdlc_site_app(
    db: Session, workspace_id: UUID, active_target_ids: set[int]
) -> Tuple[bool, Dict[str, Any]]:
    apps = (
        db.query(PdlcApp)
        .filter(PdlcApp.workspace_id == workspace_id)
        .order_by(PdlcApp.created_at.desc())
        .all()
    )
    site_apps: List[Dict[str, Any]] = []
    for app in apps:
        cfg = app.detected_config if isinstance(app.detected_config, Mapping) else {}
        cred_id = cfg.get("deploy_credential_id")
        if (
            cfg.get("sandbox_mode") == "none"
            and isinstance(cred_id, int)
            and not isinstance(cred_id, bool)
            and cred_id in active_target_ids
        ):
            site_apps.append({
                "id": str(app.id),
                "name": str(app.name),
                "repository": str(app.repository),
                "default_branch": str(app.default_branch or "main"),
                "deploy_credential_id": cred_id,
            })
    return bool(site_apps), {"site_apps": site_apps, "total_pdlc_apps": len(apps)}


def _draft_matches_name(source: Optional[str], expected_name: str) -> bool:
    if not source:
        return False
    try:
        parsed = yaml.safe_load(source)
    except yaml.YAMLError:
        return False
    return isinstance(parsed, Mapping) and str(parsed.get("name") or "").strip() == expected_name


def _check_workflow(db: Session, workspace_id: UUID) -> Tuple[bool, Dict[str, Any]]:
    row = (
        db.query(WorkflowDefinition.id, WorkflowDefinition.name)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == WORKFLOW_DRAFT_SITE,
            WorkflowDefinition.archived_at.is_(None),
        )
        .first()
    )
    if row is not None:
        return True, {"workflow_name": WORKFLOW_DRAFT_SITE, "installed": True, "workflow_id": str(row.id)}
    open_draft = next(
        (d for d in wf_drafts.drafts(db, workspace_id) if _draft_matches_name(d.source, WORKFLOW_DRAFT_SITE)),
        None,
    )
    details: Dict[str, Any] = {"workflow_name": WORKFLOW_DRAFT_SITE, "installed": False}
    if open_draft is not None:
        details["open_draft_id"] = str(open_draft.id)
    return False, details


def _step_entry(step_id: str, label: str, ok: bool, details: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": step_id, "label": label, "status": "done" if ok else "missing", "details": details}


def _pick_publish_site_next(
    *,
    llm_ok: bool, llm_card: Optional[Dict[str, Any]],
    gh_ok: bool, gh_card: Optional[Dict[str, Any]], gh_action: str,
    deploy_ok: bool, deploy_card: Optional[Dict[str, Any]],
    app_ok: bool, wf_ok: bool,
) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    if not llm_ok:
        return "llm_key", llm_card, "platform_show_key_card"
    if not gh_ok:
        return "github", gh_card, gh_action or "platform_connect_app"
    if not deploy_ok:
        return "deploy_target", deploy_card, "platform_show_setup_card"
    if not app_ok:
        return "pdlc_app", None, "platform_bootstrap_site_pdlc"
    if not wf_ok:
        return "workflow", None, "platform_draft_workflow"
    return None, None, "platform_offer_workflow_start"


def _eval_publish_site(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    llm_ok, llm_details, llm_card = _check_llm_key(db, workspace_id)
    gh_ok, gh_details, gh_card, gh_action = _check_github(db, workspace_id)
    deploy_ok, deploy_details, deploy_card = _check_deploy_target(db, workspace_id)
    active_target_ids = {int(t["id"]) for t in deploy_details.get("targets", [])}
    app_ok, app_details = _check_pdlc_site_app(db, workspace_id, active_target_ids)
    wf_ok, wf_details = _check_workflow(db, workspace_id)

    steps = [
        _step_entry("llm_key", "AI model key", llm_ok, llm_details),
        _step_entry("github", "GitHub connection", gh_ok, gh_details),
        _step_entry("deploy_target", "Firebase Hosting deploy target", deploy_ok, deploy_details),
        _step_entry("pdlc_app", "Site repository & PDLC app", app_ok, app_details),
        _step_entry("workflow", "Draft-site-to-deploy workflow", wf_ok, wf_details),
    ]
    next_step, next_card, rec = _pick_publish_site_next(
        llm_ok=llm_ok, llm_card=llm_card, gh_ok=gh_ok, gh_card=gh_card, gh_action=gh_action,
        deploy_ok=deploy_ok, deploy_card=deploy_card, app_ok=app_ok, wf_ok=wf_ok,
    )
    return {
        "goal": GOAL_PUBLISH_SITE,
        "ready": llm_ok and gh_ok and deploy_ok and app_ok,
        "workflow_installed": wf_ok,
        "workflow_name": WORKFLOW_DRAFT_SITE,
        "completed_count": sum(1 for s in steps if s["status"] == "done"),
        "total_steps": len(steps),
        "steps": steps,
        "next_step": next_step,
        "next_card": next_card,
        "recommended_action": rec,
    }


def _check_sandbox_runner_advisory(db: Session, workspace_id: UUID) -> Optional[Dict[str, Any]]:
    """Surface plain-English readiness guidance on SaaS when neither a sandbox runner nor a cluster sandbox exists."""
    from services.pdlc.workflow_sandbox import has_configured_sandbox_runner

    if not editions.current().hosts_automatos_cloud:
        return None
    if has_configured_sandbox_runner():
        return None
    agents = (
        db.query(PdlcClusterAgent)
        .filter(
            PdlcClusterAgent.workspace_id == workspace_id,
            PdlcClusterAgent.status == CLUSTER_STATUS_ONLINE,
            PdlcClusterAgent.revoked_at.is_(None),
        )
        .all()
    )
    has_cluster_sandbox = any(
        bool(str(a.sandbox_namespace or "").strip())
        and str(a.sandbox_namespace or "").strip().lower() not in {str(n).lower() for n in (a.allowed_namespaces or [])}
        for a in agents
    )
    if has_cluster_sandbox:
        return None
    return {
        "code": "sandbox_runner_missing",
        "severity": "warning",
        "title": "Configure an isolated test sandbox",
        "plain_english": (
            "Automated code checks need an isolated sandbox runner on Automatos SaaS. "
            "Configure SANDBOX_RUNNER_URL or connect an online Cluster Agent with a dedicated "
            "sandbox_namespace (such as automatos-sandbox) so checks run safely off the host."
        ),
        "setup_card_hint": "cluster_agent",
    }


def _eval_add_feature(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    llm_ok, llm_details, llm_card = _check_llm_key(db, workspace_id)
    gh_ok, gh_details, gh_card, gh_action = _check_github(db, workspace_id)
    apps = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id).order_by(PdlcApp.name.asc()).all()
    app_ok = bool(apps)
    app_details = {"apps": [{"id": str(a.id), "name": a.name, "repository": a.repository} for a in apps[:10]]}
    specs = []
    if db.bind is not None and sa_inspect(db.bind).has_table("deliverables"):
        specs = db.execute(
            text(
                "SELECT id, title FROM deliverables "
                "WHERE workspace_id = :ws_id AND artifact_type = 'living_spec' AND deleted_at IS NULL "
                "ORDER BY created_at DESC LIMIT 5"
            ),
            {"ws_id": str(workspace_id)},
        ).fetchall()
    spec_ok = bool(specs)
    spec_details = {"living_specs": [{"id": str(s[0]), "title": str(s[1] or "")} for s in specs]}
    steps = [
        _step_entry("llm_key", "AI model key", llm_ok, llm_details),
        _step_entry("github", "GitHub connection", gh_ok, gh_details),
        _step_entry("pdlc_app", "Target PDLC app registered", app_ok, app_details),
        _step_entry("living_spec", "Locked Living Spec (L2)", spec_ok, spec_details),
    ]
    next_step, next_card, rec = None, None, "platform_pdlc_start_change"
    if not llm_ok:
        next_step, next_card, rec = "llm_key", llm_card, "platform_show_key_card"
    elif not gh_ok:
        next_step, next_card, rec = "github", gh_card, gh_action or "platform_connect_app"
    elif not app_ok:
        next_step, next_card, rec = "pdlc_app", setup_card_part({
            "credential_type": "github_app",
            "reason": "Connect and register your target app repository in PDLC Studio first.",
        }), "platform_pdlc_list_apps"
    elif not spec_ok:
        next_step, next_card, rec = "living_spec", None, "platform_ask_interview"
    sandbox_advisory = _check_sandbox_runner_advisory(db, workspace_id)
    return {
        "goal": GOAL_ADD_FEATURE,
        "ready": llm_ok and gh_ok and app_ok and spec_ok,
        "completed_count": sum(1 for s in steps if s["status"] == "done"),
        "total_steps": len(steps),
        "steps": steps,
        "next_step": next_step,
        "next_card": next_card,
        "recommended_action": rec,
        "readiness_advisories": [sandbox_advisory] if sandbox_advisory else [],
    }


def _check_composio_automation_conn(
    db: Session, workspace_id: UUID, *, target_app: Optional[str], requires_write: bool,
) -> Tuple[bool, Dict[str, Any], Optional[Dict[str, Any]], str]:
    app_upper = str(target_app or "GMAIL").strip().upper()
    rows = (
        db.query(ComposioConnection.id, ComposioConnection.app_name, ComposioConnection.alias, ComposioConnection.scope_tier)
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .filter(
            ComposioEntity.workspace_id == workspace_id,
            func.lower(ComposioConnection.status) == "active",
        )
        .all()
    )
    matching = [r for r in rows if str(r.app_name or "").upper() == app_upper]
    tiers = sorted({str(r.scope_tier or "read_only").lower() for r in matching})
    if app_upper == "SHOPIFY" and not matching:
        return (
            False,
            {"app_name": "SHOPIFY", "connected": False, "setup_card_hint": "shopify_pcd_guide"},
            {
                "type": "connect_app@1",
                "app_name": "SHOPIFY",
                "display_name": "Shopify",
                "setup_card_hint": "shopify_pcd_guide",
            },
            "platform_connect_app",
        )
    if not matching:
        card: Dict[str, Any] = {"type": "connect_app@1", "app_name": app_upper, "display_name": app_upper.title()}
        if requires_write:
            card["scope_tier"] = SCOPE_TIER_WRITE_APPROVED
        return False, {"app_name": app_upper, "connected": False, "tiers": []}, card, "platform_connect_app"
    if requires_write and not any(t in _WRITE_TIERS for t in tiers):
        upgrade_card = {
            "type": "connect_app@1",
            "app_name": app_upper,
            "display_name": app_upper.title(),
            "scope_tier": SCOPE_TIER_WRITE_APPROVED,
            "forceReauth": True,
            "reason": f"Upgrade {app_upper.title()} from read_only to write_approved to allow write automation actions.",
        }
        return (
            False,
            {"app_name": app_upper, "connected": True, "tiers": tiers, "upgrade_required": True},
            upgrade_card,
            "platform_connect_app",
        )
    return True, {"app_name": app_upper, "connected": True, "tiers": tiers}, None, ""


def _eval_connect_automation(
    db: Session, workspace_id: UUID, *, target_app: Optional[str], requires_write: bool,
) -> Dict[str, Any]:
    llm_ok, llm_details, llm_card = _check_llm_key(db, workspace_id)
    conn_ok, conn_details, conn_card, conn_action = _check_composio_automation_conn(
        db, workspace_id, target_app=target_app, requires_write=requires_write,
    )
    wf_count = (
        db.query(WorkflowDefinition.id)
        .filter(WorkflowDefinition.workspace_id == workspace_id, WorkflowDefinition.archived_at.is_(None))
        .count()
    )
    wf_ok = wf_count > 0
    steps = [
        _step_entry("llm_key", "AI model key", llm_ok, llm_details),
        _step_entry("composio_connection", "App connection & write scope", conn_ok, conn_details),
        _step_entry("companion_workflow", "Companion automation workflow", wf_ok, {"workflow_count": wf_count}),
    ]
    next_step, next_card, rec = None, None, "platform_offer_workflow_start"
    if not llm_ok:
        next_step, next_card, rec = "llm_key", llm_card, "platform_show_key_card"
    elif not conn_ok:
        next_step, next_card, rec = "composio_connection", conn_card, conn_action or "platform_connect_app"
    elif not wf_ok:
        next_step, next_card, rec = "companion_workflow", None, "platform_draft_workflow"
    return {
        "goal": GOAL_CONNECT_AUTOMATION,
        "ready": llm_ok and conn_ok and wf_ok,
        "completed_count": sum(1 for s in steps if s["status"] == "done"),
        "total_steps": len(steps),
        "steps": steps,
        "next_step": next_step,
        "next_card": next_card,
        "recommended_action": rec,
    }


def _is_ghcr_repository(image_repository: Optional[str]) -> bool:
    """Return True when ``image_repository`` is an OCI reference hosted on ``ghcr.io``."""
    raw = (image_repository or "").strip().lower()
    if not raw or "://" in raw or "?" in raw or "#" in raw or "@" in raw:
        return False
    parts = raw.split("/")
    return len(parts) >= 3 and parts[0] == "ghcr.io" and all(bool(p.strip()) for p in parts[:3])


def _eval_deploy_service(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    gh_ok, gh_details, gh_card, gh_action = _check_github(db, workspace_id)
    apps = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id).all()
    reg_apps = [
        a for a in apps
        if _is_ghcr_repository(a.image_repository)
        and a.provenance_mode in PROVENANCE_MODES
    ]
    reg_ok = bool(reg_apps)
    envs = db.query(PdlcAppEnvironment).filter(PdlcAppEnvironment.workspace_id == workspace_id).all()
    env_ok = bool(envs)
    bridge_ok = any(
        isinstance(e.bridge_config, Mapping)
        and (
            str(e.bridge_config.get("gitops_repository") or "").strip()
            or str(e.bridge_config.get("cluster_slug") or "").strip()
        )
        for e in envs
    )
    steps = [
        _step_entry("github", "GitHub App / Actions", gh_ok, gh_details),
        _step_entry("container_registry", "Container registry (ghcr.io) & attestations", reg_ok, {
            "attested_apps": [str(a.id) for a in reg_apps],
        }),
        _step_entry("env_preset", "Environment preset (dev/stg/prod)", env_ok, {"environment_count": len(envs)}),
        _step_entry("deploy_bridge", "Deploy Bridge (gitops_pr or cluster_agent)", bridge_ok, {
            "bridge_configured": bridge_ok,
        }),
    ]
    next_step, next_card, rec = None, None, "platform_pdlc_list_apps"
    if not gh_ok:
        next_step, next_card, rec = "github", gh_card, gh_action or "platform_connect_app"
    elif not reg_ok:
        next_step, next_card, rec = "container_registry", None, "platform_pdlc_get_app"
    elif not env_ok:
        next_step, next_card, rec = "env_preset", None, "platform_pdlc_get_app"
    elif not bridge_ok:
        next_step, next_card, rec = "deploy_bridge", None, "platform_pdlc_get_app"
    sandbox_advisory = _check_sandbox_runner_advisory(db, workspace_id)
    return {
        "goal": GOAL_DEPLOY_SERVICE,
        "ready": gh_ok and reg_ok and env_ok and bridge_ok,
        "completed_count": sum(1 for s in steps if s["status"] == "done"),
        "total_steps": len(steps),
        "steps": steps,
        "next_step": next_step,
        "next_card": next_card,
        "recommended_action": rec,
        "readiness_advisories": [sandbox_advisory] if sandbox_advisory else [],
    }


def check_goal_prerequisites(
    db: Session,
    workspace_id: UUID,
    goal: str = GOAL_PUBLISH_SITE,
    *,
    target_app: Optional[str] = None,
    requires_write: bool = True,
) -> Dict[str, Any]:
    """Evaluate workspace prerequisites for ``publish_site``, ``add_feature``, ``connect_automation``, or ``deploy_service``."""
    canonical_goal = normalize_goal(goal)
    if canonical_goal == GOAL_PUBLISH_SITE:
        return _eval_publish_site(db, workspace_id)
    if canonical_goal == GOAL_ADD_FEATURE:
        return _eval_add_feature(db, workspace_id)
    if canonical_goal == GOAL_CONNECT_AUTOMATION:
        return _eval_connect_automation(db, workspace_id, target_app=target_app, requires_write=requires_write)
    return _eval_deploy_service(db, workspace_id)


__all__ = [
    "GOAL_ADD_FEATURE",
    "GOAL_CONNECT_AUTOMATION",
    "GOAL_DEPLOY_SERVICE",
    "GOAL_PUBLISH_SITE",
    "SUPPORTED_GOALS",
    "WORKFLOW_DRAFT_SITE",
    "check_goal_prerequisites",
    "normalize_goal",
]
