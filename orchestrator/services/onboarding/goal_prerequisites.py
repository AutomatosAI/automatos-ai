"""Server-driven goal prerequisite evaluator for Zero-to-Site onboarding (PRD-322 Wave 3 US-301).

Pure read-only inspection over persisted workspace state (zero DB mutations, zero secrets).
Reload-idempotent: calling ``check_goal_prerequisites`` on any turn returns the exact next
missing server-pinned A2UI card (``model_key@1``, ``connect_app@1``, or ``setup_connection@1``)
or signals that the workspace is ready to bootstrap / launch ``draft-site-to-deploy``.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session
import yaml

from core import editions
from core.llm import providers as llm_registry
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.core import UserApiKey
from core.models.credentials import Credential, CredentialType
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowDefinition
from modules.tools.execution.key_card import key_card_part
from modules.tools.execution.setup_card import setup_card_part
from services import provider_access
from services.workflow_engine import drafts as wf_drafts

GOAL_PUBLISH_SITE = "publish_site"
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
}


_SITE_TARGET_WORDS = frozenset({"site", "website"})
_SITE_PUBLISH_WORDS = frozenset({"publish", "publishing", "deploy", "deploying", "launch", "draft", "firebase"})
_NON_PUBLISH_WORDS = frozenset({"audit", "pentest", "scan", "delete", "remove", "teardown", "destroy"})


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
    raise ValueError(f"Unsupported onboarding goal '{raw}'. Supported goals: {GOAL_PUBLISH_SITE}.")


_DIRECT_PAYS = frozenset({
    provider_access.PAYS_OWN_KEY,
    provider_access.PAYS_INSTALL_KEY,
    provider_access.PAYS_OWN_SERVER,
})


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
        "reason": "Add an AI provider key so Auto can power your site workflow.",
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
        from sqlalchemy import func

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
    rows = (
        db.query(Credential.id, Credential.name, Credential.test_status)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
            CredentialType.name == "google_firebase_hosting",
        )
        .order_by(Credential.updated_at.desc(), Credential.id.desc())
        .all()
    )
    active = [
        {"id": int(r.id), "name": str(r.name)}
        for r in rows
        if str(r.test_status or "").lower() != "expired"
    ]
    if active:
        return True, {"provider": "google_firebase_hosting", "targets": active}, None
    card = setup_card_part({
        "credential_type": "google_firebase_hosting",
        "reason": "Connect free Google Firebase Hosting ($0 Spark tier) for preview and live deploys.",
    })
    return False, {"provider": "google_firebase_hosting", "targets": []}, card


def _check_pdlc_app(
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


def check_goal_prerequisites(
    db: Session, workspace_id: UUID, goal: str = GOAL_PUBLISH_SITE
) -> Dict[str, Any]:
    """Evaluate all Zero-to-Site prerequisites from DB state and return the next missing A2UI card."""
    canonical_goal = normalize_goal(goal)
    llm_ok, llm_details, llm_card = _check_llm_key(db, workspace_id)
    gh_ok, gh_details, gh_card, gh_action = _check_github(db, workspace_id)
    deploy_ok, deploy_details, deploy_card = _check_deploy_target(db, workspace_id)
    active_target_ids = {int(t["id"]) for t in deploy_details.get("targets", [])}
    app_ok, app_details = _check_pdlc_app(db, workspace_id, active_target_ids)
    wf_ok, wf_details = _check_workflow(db, workspace_id)

    steps = [
        _step_entry("llm_key", "AI model key", llm_ok, llm_details),
        _step_entry("github", "GitHub connection", gh_ok, gh_details),
        _step_entry("deploy_target", "Firebase Hosting deploy target", deploy_ok, deploy_details),
        _step_entry("pdlc_app", "Site repository & PDLC app", app_ok, app_details),
        _step_entry("workflow", "Draft-site-to-deploy workflow", wf_ok, wf_details),
    ]
    next_step, next_card, recommended_action = _pick_next_action(
        llm_ok=llm_ok, llm_card=llm_card,
        gh_ok=gh_ok, gh_card=gh_card, gh_action=gh_action,
        deploy_ok=deploy_ok, deploy_card=deploy_card,
        app_ok=app_ok, wf_ok=wf_ok,
    )
    completed = sum(1 for s in steps if s["status"] == "done")
    return {
        "goal": canonical_goal,
        "ready": llm_ok and gh_ok and deploy_ok and app_ok,
        "workflow_installed": wf_ok,
        "workflow_name": WORKFLOW_DRAFT_SITE,
        "completed_count": completed,
        "total_steps": len(steps),
        "steps": steps,
        "next_step": next_step,
        "next_card": next_card,
        "recommended_action": recommended_action,
    }


def _pick_next_action(
    *,
    llm_ok: bool,
    llm_card: Optional[Dict[str, Any]],
    gh_ok: bool,
    gh_card: Optional[Dict[str, Any]],
    gh_action: str,
    deploy_ok: bool,
    deploy_card: Optional[Dict[str, Any]],
    app_ok: bool,
    wf_ok: bool,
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


__all__ = [
    "GOAL_PUBLISH_SITE",
    "WORKFLOW_DRAFT_SITE",
    "check_goal_prerequisites",
    "normalize_goal",
]
