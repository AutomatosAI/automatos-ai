"""PRD-322 Wave 3 (US-304): Handlers for ``platform_check_site_setup`` and ``platform_bootstrap_site_pdlc``."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from uuid import UUID, uuid4

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.policy.roles import workspace_has_permission
from modules.tools.discovery.admin_refusals import admin_refusal
from modules.tools.discovery.handlers_model_keys import _for_a_person_who_may_not
from modules.tools.discovery.owner_only import CLICKED_BY
from modules.tools.execution.key_card import key_shaped_parameter
from modules.tools.execution.workflow_card import CARD_KEY, DRAFT
from services.onboarding.goal_prerequisites import GOAL_PUBLISH_SITE, check_goal_prerequisites
from services.pdlc.site_checks import SITE_BRANCH_PREFIX
from services.pdlc.zero_to_site import (
    DRAFT_SITE_WORKFLOW_NAME,
    ZeroToSiteError,
    bootstrap_zero_to_site_pdlc,
)
from services.workflow_engine import people

logger = logging.getLogger(__name__)

CHECK_SITE_SETUP = "platform_check_site_setup"
BOOTSTRAP_SITE_PDLC = "platform_bootstrap_site_pdlc"
_SECRET_REFUSAL = (
    "I can't accept keys, tokens, or secrets in chat parameters. "
    "Use the inline setup card to save credentials directly into your encrypted workspace vault."
)


def _actor_id_from_params(params: Dict[str, Any]) -> Optional[int]:
    clicked = params.get(CLICKED_BY)
    if isinstance(clicked, int) and not isinstance(clicked, bool) and clicked > 0:
        return clicked
    if isinstance(clicked, str) and clicked.startswith("user:") and clicked[5:].isdigit():
        return int(clicked[5:])
    driving = params.get("_driving_user_id")
    if isinstance(driving, int) and not isinstance(driving, bool) and driving > 0:
        return driving
    return None


def _person_cannot_manage(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> bool:
    if _for_a_person_who_may_not(db, workspace_id, params):
        return True
    actor_id = _actor_id_from_params(params)
    if actor_id is None:
        return False
    roles = people.members_of(db, workspace_id, actor_id).roles.get(actor_id, set())
    return not any(workspace_has_permission(role, "workspace:manage") for role in roles)


async def check_site_setup(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Read-only prerequisite evaluator for Zero-to-Site setup."""
    if key_shaped_parameter(params) is not None:
        logger.warning("[zero-to-site] refused check_site_setup with secret-shaped parameter in %s", workspace_id)
        return {"success": False, "error_code": "secret_in_chat", "error": _SECRET_REFUSAL}
    raw_goal = params.get("goal") or GOAL_PUBLISH_SITE
    target_app = params.get("target_app")
    requires_write = bool(params.get("requires_write", True))
    try:
        status = await run_in_threadpool(
            check_goal_prerequisites,
            db,
            workspace_id,
            str(raw_goal),
            target_app=str(target_app) if target_app else None,
            requires_write=requires_write,
        )
    except ValueError as exc:
        return {"success": False, "error": str(exc)}
    may_not_manage = await run_in_threadpool(_person_cannot_manage, db, workspace_id, params)
    if may_not_manage:
        status = {**status, "next_card": None, "admin_required_for_setup": True}
    return {
        "success": True,
        **status,
        "message": _summarize_setup_status(status),
    }


def _summarize_setup_status(status: Dict[str, Any]) -> str:
    done = int(status.get("completed_count") or 0)
    total = int(status.get("total_steps") or 5)
    next_step = status.get("next_step")
    if not next_step:
        return (
            f"All {total} Zero-to-Site prerequisites are ready. Offer platform_offer_workflow_start for "
            f"'{DRAFT_SITE_WORKFLOW_NAME}' so the user can launch their draft site run."
        )
    if status.get("next_card"):
        return (
            f"Zero-to-Site progress: {done}/{total} ready. Next step: {next_step}. "
            "The inline setup card is attached below — never ask the user to paste secrets into chat."
        )
    rec = status.get("recommended_action") or "platform_bootstrap_site_pdlc"
    return f"Zero-to-Site progress: {done}/{total} ready. Next step: {next_step} (recommended action: {rec})."


def _parse_credential_id(raw: Any) -> Optional[int]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    try:
        parsed = int(str(raw))
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _build_bootstrap_response(result: Dict[str, Any]) -> Dict[str, Any]:
    slug_suffix = uuid4().hex[:8]
    suggested_facts = {
        "repo": result["repository"],
        "branch": f"{SITE_BRANCH_PREFIX}{slug_suffix}",
        "base": result["default_branch"],
        "credential-id": result["deploy_credential_id"],
        "channel-id": f"preview-{slug_suffix}",
        "site-title": result["app_name"],
        "site-summary": f"Draft website for {result['app_name']}",
        "public-dir": ".",
    }
    draft_id = result.get("workflow_draft_id")
    installed = bool(result.get("workflow_installed"))
    response: Dict[str, Any] = {
        "success": True,
        **result,
        "next_action": "platform_offer_workflow_start" if installed else "save_workflow_draft",
        "workflow_start_offer": {"workflow_name": DRAFT_SITE_WORKFLOW_NAME, "facts": suggested_facts},
        "message": (
            f"Bootstrapped Zero-to-Site PDLC app '{result['app_name']}' for {result['repository']} "
            f"(approval posture: {result['approval_posture']['mode']}). "
            + (
                f"Offer platform_offer_workflow_start for '{DRAFT_SITE_WORKFLOW_NAME}' so the user can launch their draft site run."
                if installed
                else f"A draft for '{DRAFT_SITE_WORKFLOW_NAME}' is attached below — nothing was saved or started automatically. "
                     "Once the user clicks Save, offer platform_offer_workflow_start with these facts."
            )
        ),
    }
    if draft_id and not installed:
        response["frontend_data"] = {CARD_KEY: {"kind": DRAFT, "id": draft_id}}
    return response


async def bootstrap_site_pdlc(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Admin-gated Zero-to-Site bootstrap (runs after human confirmation click via OWNER_ONLY_ACTIONS)."""
    if key_shaped_parameter(params) is not None:
        logger.warning("[zero-to-site] refused bootstrap_site_pdlc with secret-shaped parameter in %s", workspace_id)
        return {"success": False, "error_code": "secret_in_chat", "error": _SECRET_REFUSAL}
    if await run_in_threadpool(_person_cannot_manage, db, workspace_id, params):
        return {"success": False, "error_code": "not_allowed", "error": admin_refusal(BOOTSTRAP_SITE_PDLC)}
    actor_id = _actor_id_from_params(params)
    if actor_id is None:
        return {"success": False, "error": "A signed-in workspace admin is required to bootstrap Zero-to-Site PDLC."}
    cred_id = _parse_credential_id(params.get("deploy_credential_id"))
    if cred_id is None:
        return {"success": False, "error": "deploy_credential_id must be a positive integer."}
    try:
        result = await bootstrap_zero_to_site_pdlc(
            db, workspace_id, actor_id=actor_id, deploy_credential_id=cred_id,
            repository=params.get("repository"), create_repo_name=params.get("create_repo_name"),
            org=params.get("org"), app_name=params.get("app_name"),
            default_branch=str(params.get("default_branch") or "main"), description=params.get("description"),
        )
    except ZeroToSiteError as exc:
        return {"success": False, "error": str(exc)}
    return _build_bootstrap_response(result)


__all__ = [
    "BOOTSTRAP_SITE_PDLC",
    "CHECK_SITE_SETUP",
    "bootstrap_site_pdlc",
    "check_site_setup",
]
