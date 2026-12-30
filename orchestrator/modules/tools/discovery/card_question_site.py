"""PRD-322 US-304: Confirmation card details for ``platform_bootstrap_site_pdlc``."""
from __future__ import annotations

from typing import Any, Dict, List

from core.models.credentials import Credential, CredentialType
from modules.tools.discovery.card_question_text import said_line
from services.deploy_targets.registry import is_hosting_provider
from services.pdlc.zero_to_site import read_site_approval_posture


def _credential_label(db: Any, workspace_id: Any, raw_id: Any) -> str:
    try:
        cred_id = int(raw_id)
    except (TypeError, ValueError):
        return str(raw_id or "unspecified")
    if db is None or workspace_id is None:
        return f"#{cred_id}"
    row = (
        db.query(Credential.name, CredentialType.name)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.id == cred_id,
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
        )
        .first()
    )
    if row is None or not is_hosting_provider(row[1]):
        return f"#{cred_id} (not an active hosting deploy target credential)"
    return f"{row[0]} (#{cred_id}, {row[1]})"


def bootstrap_site_lines(db: Any, workspace_id: Any, _action: str, params: Dict[str, Any]) -> List[str]:
    """Detail lines shown on the admin confirmation card before bootstrapping a Zero-to-Site PDLC app."""
    lines: List[str] = []
    if params.get("create_repo_name"):
        org = str(params.get("org") or "").strip()
        repo_target = f"{org}/{params['create_repo_name']}" if org else str(params["create_repo_name"])
        lines.append(said_line("new private repository", repo_target))
    elif params.get("repository"):
        lines.append(said_line("repository", params.get("repository")))
    if params.get("app_name"):
        lines.append(said_line("app name", params.get("app_name")))
    lines.append(said_line("hosting deploy target", _credential_label(db, workspace_id, params.get("deploy_credential_id"))))
    lines.append(said_line("sandbox mode", "none (static site only; container workflows blocked)"))
    if db is not None and workspace_id is not None:
        posture = read_site_approval_posture(db, workspace_id)
        lines.append(said_line(
            "live approval posture",
            f"{posture['mode']} (policy: {posture['policy']}, members: {posture['active_members']}, org lock: {posture['org_lock']})",
        ))
    return lines


def pdlc_start_change_lines(db: Any, workspace_id: Any, _action: str, params: Dict[str, Any]) -> List[str]:
    """Detail lines shown on the confirmation card before launching a governed PDLC change run."""
    lines: List[str] = []
    if params.get("app_id"):
        lines.append(said_line("app id", params.get("app_id")))
    if params.get("ticket_id") is not None:
        lines.append(said_line("ticket", f"#{params.get('ticket_id')}"))
    if params.get("title"):
        lines.append(said_line("change title", params.get("title")))
    if params.get("spec_deliverable_id"):
        lines.append(said_line("living spec", params.get("spec_deliverable_id")))
    lines.append(said_line("workflow", "take-ticket-to-merge (requires PR review & approval gates)"))
    return lines


def pdlc_compose_blueprint_lines(db: Any, workspace_id: Any, _action: str, params: Dict[str, Any]) -> List[str]:
    """Detail lines shown on the confirmation card before composing an automation blueprint."""
    lines: List[str] = []
    if params.get("app_id"):
        lines.append(said_line("app id", params.get("app_id")))
    if params.get("trigger_event"):
        lines.append(said_line("trigger event", params.get("trigger_event")))
    if params.get("connector_action"):
        lines.append(said_line("connector action", params.get("connector_action")))
    if params.get("webhook_profile"):
        lines.append(said_line("webhook profile", params.get("webhook_profile")))
    lines.append(said_line("safety", "draft only — requires human staging preview and pre-prod approval"))
    return lines


__all__ = ["bootstrap_site_lines", "pdlc_compose_blueprint_lines", "pdlc_start_change_lines"]
