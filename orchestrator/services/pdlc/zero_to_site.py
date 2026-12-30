"""Admin-gated Zero-to-Site repository bootstrap & zero-YAML PdlcApp registration (PRD-322 Wave 3 US-302).

Invariants:
- Requires a real person (``actor_id``) holding ``workspace:manage``.
- New repositories created via Automatos are hard-pinned ``private=True`` server-side.
- ``deploy_credential_id`` is strictly validated against ``(workspace_id, is_active=True, registered hosting provider)``.
- Case-insensitive, monorepo-safe lookup refuses to overwrite or downgrade any existing ``PdlcApp`` on the repo.
- NEVER mutates workspace-wide ``PdlcApprovalSetting`` (PRD-322 D5).
- NEVER silently saves, confirms, or starts any workflow (PRD-320 Rule 1): creates a reviewable ``WorkflowDraft``
  when ``draft-site-to-deploy`` is not yet saved so the admin clicks Save explicitly.
- All synchronous SQLAlchemy DB work is offloaded off the asyncio event loop via ``asyncio.to_thread``.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core import editions
from core.models.credentials import Credential, CredentialType
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowDefinition
from core.workspaces.audit import AuditService
from modules.policy.roles import workspace_has_permission
from services.deploy_targets.registry import is_hosting_provider, list_hosting_provider_ids
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.native_github import NativeGitHubExecutor
from services.pdlc.app_yaml import AppYamlError, validate_app_name, validate_branch_name
from services.pdlc.approvals import get_approval_policy
from services.workflow_engine import drafts, people
from services.workflow_engine.checks import github as gh_checks
from services.workflow_engine.checks.base import CheckFailed, NoAnswer

DRAFT_SITE_WORKFLOW_NAME = "draft-site-to-deploy"
DRAFT_SITE_WORKFLOW_TITLE = "Draft site to deploy"
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_ORG_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_CREATE_USER_REPO = "GITHUB_CREATE_A_REPOSITORY_FOR_THE_AUTHENTICATED_USER"
_CREATE_ORG_REPO = "GITHUB_CREATE_AN_ORGANIZATION_REPOSITORY"
_GET_REPO = "GITHUB_GET_A_REPOSITORY"
_PLATFORM_AGENT_ID = 0


class ZeroToSiteError(RuntimeError):
    """Raised when Zero-to-Site bootstrap validation or GitHub provisioning fails."""


def draft_site_workflow_yaml() -> str:
    """Return the built-in ``draft-site-to-deploy.yaml`` source."""
    return Path(__file__).with_name("draft-site-to-deploy.yaml").read_text(encoding="utf-8")


def validate_new_repo_name(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned or not _REPO_NAME_RE.fullmatch(cleaned) or ".." in cleaned or cleaned.endswith(".git"):
        raise ZeroToSiteError("Repository name must be 1-100 letters, digits, '.', '_' or '-' without '..'.")
    return cleaned


def validate_org_name(raw: Optional[str]) -> Optional[str]:
    if raw is None or not str(raw).strip():
        return None
    cleaned = str(raw).strip()
    if not _ORG_NAME_RE.fullmatch(cleaned) or "--" in cleaned:
        raise ZeroToSiteError("GitHub organization name must be 1-39 letters, digits, or single hyphens.")
    return cleaned


def validate_hosting_deploy_credential(
    db: Session, workspace_id: UUID, credential_id: int
) -> Tuple[Credential, str]:
    """Verify ``credential_id`` is an active, non-expired registered hosting credential in ``workspace_id``."""
    if isinstance(credential_id, bool) or not isinstance(credential_id, int) or credential_id < 1:
        raise ZeroToSiteError("deploy_credential_id must be a positive integer.")
    row = (
        db.query(Credential, CredentialType.name)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.id == credential_id,
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
        )
        .first()
    )
    if row is None or not is_hosting_provider(row[1]):
        supported = ", ".join(list_hosting_provider_ids()) or "google_firebase_hosting"
        raise ZeroToSiteError(f"Active hosting deploy credential ({supported}) not found in this workspace.")
    cred, provider_id = row[0], str(row[1])
    if str(getattr(cred, "test_status", "") or "").lower() == "expired":
        raise ZeroToSiteError("Selected hosting deploy credential is expired; reconnect it first.")
    return cred, provider_id


def validate_firebase_deploy_credential(db: Session, workspace_id: UUID, credential_id: int) -> Credential:
    """Backwards-compatible alias verifying any active registered hosting deploy credential."""
    cred, _ = validate_hosting_deploy_credential(db, workspace_id, credential_id)
    return cred


def _require_admin_person(db: Session, workspace_id: UUID, actor_id: Optional[int]) -> int:
    if actor_id is None or isinstance(actor_id, bool) or int(actor_id) < 1:
        raise ZeroToSiteError("A signed-in workspace admin is required to bootstrap Zero-to-Site PDLC.")
    uid = int(actor_id)
    members = people.members_of(db, workspace_id, uid)
    roles = members.roles.get(uid, set())
    if not any(workspace_has_permission(role, "workspace:manage") for role in roles):
        raise ZeroToSiteError("Permission denied: workspace:manage is required to bootstrap Zero-to-Site PDLC.")
    return uid


def read_site_approval_posture(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    """Read-only evaluation of current solo vs independent approval posture (never mutates settings)."""
    info = get_approval_policy(db, workspace_id)
    policy = str(info["policy"])
    org_lock = str(info["org_lock"])
    members = people.members_of(db, workspace_id)
    active_members = len(members.roles)
    is_solo = policy == "flexible" and active_members <= 1 and org_lock == editions.LOCK_OFF
    return {
        "policy": policy,
        "active_members": active_members,
        "org_lock": org_lock,
        "mode": "solo" if is_solo else "independent",
    }


def _extract_repo_payload(result: Mapping[str, Any]) -> Mapping[str, Any]:
    data = result.get("data")
    if isinstance(data, Mapping) and isinstance(data.get("data"), Mapping):
        data = data["data"]
    return data if isinstance(data, Mapping) else {}


def _build_create_repo_call(
    *, is_native: bool, clean_name: str, clean_org: Optional[str], clean_desc: str
) -> Tuple[str, Dict[str, Any]]:
    if is_native and not clean_org:
        raise ZeroToSiteError(
            "Creating a repository with a native GitHub App requires a GitHub organization "
            "name (with Administration: Write permission), or choose an existing repository."
        )
    base_params: Dict[str, Any] = {
        "name": clean_name, "private": True, "auto_init": True, "description": clean_desc,
    }
    if clean_org:
        return _CREATE_ORG_REPO, {"org": clean_org, **base_params}
    return _CREATE_USER_REPO, base_params


async def create_private_site_repository(
    workspace_id: UUID,
    *,
    repo_name: str,
    org: Optional[str] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a brand-new private GitHub repository (server-pinned ``private=True``, ``auto_init=True``)."""
    clean_name = validate_new_repo_name(repo_name)
    clean_org = validate_org_name(org)
    clean_desc = str(description or "Draft website managed by Automatos PDLC").strip()[:250]
    try:
        async with gh_checks._executor(workspace_id) as executor:
            action, params = _build_create_repo_call(
                is_native=isinstance(executor, NativeGitHubExecutor),
                clean_name=clean_name, clean_org=clean_org, clean_desc=clean_desc,
            )
            result = await executor.execute(
                action=action, params=params, agent_id=_PLATFORM_AGENT_ID,
                workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
            )
    except (CheckFailed, NoAnswer) as exc:
        raise ZeroToSiteError(f"GitHub connection unavailable: {exc}") from None

    if not isinstance(result, Mapping) or not result.get("success"):
        err = str((result or {}).get("error") or "GitHub refused repository creation")[:250]
        raise ZeroToSiteError(f"Could not create private repository '{clean_name}': {err}")
    payload = _extract_repo_payload(result)
    full_name = str(payload.get("full_name") or "").strip()
    if not full_name:
        raise ZeroToSiteError("GitHub created the repository without returning full_name.")
    try:
        slug = validate_repo_slug(full_name)
    except GitGrantError as exc:
        raise ZeroToSiteError(str(exc)) from None
    default_branch = str(payload.get("default_branch") or "main").strip() or "main"
    return {
        "repository": slug,
        "default_branch": validate_branch_name(default_branch, field="default_branch"),
        "private": True,
        "html_url": str(payload.get("html_url") or f"https://github.com/{slug}"),
    }


async def _verify_existing_repository(workspace_id: UUID, repository: str, default_branch: str) -> Tuple[str, str]:
    try:
        slug = validate_repo_slug(repository)
        clean_branch = validate_branch_name(default_branch or "main", field="default_branch")
    except (GitGrantError, AppYamlError) as exc:
        raise ZeroToSiteError(str(exc)) from None
    owner, repo = slug.split("/", 1)
    try:
        async with gh_checks.reading(workspace_id) as ask:
            repo_data = await ask(_GET_REPO, {"owner": owner, "repo": repo})
    except (CheckFailed, NoAnswer) as exc:
        raise ZeroToSiteError(f"Could not access repository '{slug}' on GitHub: {exc}") from None
    canonical = str(repo_data.get("full_name") or slug).strip() or slug
    try:
        canonical_slug = validate_repo_slug(canonical)
    except GitGrantError:
        canonical_slug = slug
    live_default = str(repo_data.get("default_branch") or clean_branch).strip() or clean_branch
    return canonical_slug, validate_branch_name(live_default, field="default_branch")


def _build_zero_to_site_app_row(
    workspace_id: UUID, *, actor_id: int, repository: str, default_branch: str, app_name: str,
    deploy_credential_id: int, deploy_provider: str = "google_firebase_hosting",
) -> PdlcApp:
    return PdlcApp(
        workspace_id=workspace_id, name=validate_app_name(app_name, field="name"), repository=repository,
        folder=".", default_branch=default_branch, setup_command=None, check_command=None, sandbox_image=None,
        merge_enabled=False, allow_forks=False,
        detected_config={
            "sandbox_mode": "none", "deploy_credential_id": deploy_credential_id,
            "deploy_provider": deploy_provider, "zero_to_site": True,
        },
        created_by=actor_id, updated_by=actor_id,
    )


def _register_or_verify_site_app(
    db: Session, workspace_id: UUID, *, actor_id: int, repository: str,
    default_branch: str, app_name: str, deploy_credential_id: int,
    deploy_provider: str = "google_firebase_hosting",
) -> Tuple[PdlcApp, bool]:
    rows = (
        db.query(PdlcApp)
        .filter(
            PdlcApp.workspace_id == workspace_id,
            func.lower(PdlcApp.repository) == repository.lower(),
        )
        .order_by(PdlcApp.folder.asc(), PdlcApp.id.asc())
        .all()
    )
    if rows:
        for existing in rows:
            cfg = existing.detected_config if isinstance(existing.detected_config, Mapping) else {}
            if cfg.get("sandbox_mode") != "none":
                raise ZeroToSiteError(
                    f"PDLC app '{existing.name}' already exists for '{repository}'; "
                    "refusing to overwrite or downgrade an existing PDLC app."
                )
        root = next((r for r in rows if r.folder == "."), None)
        if root is not None:
            cfg = root.detected_config if isinstance(root.detected_config, Mapping) else {}
            if cfg.get("deploy_credential_id") == deploy_credential_id:
                return root, False
            raise ZeroToSiteError(
                f"PDLC app '{root.name}' already exists for '{repository}'; "
                "refusing to overwrite or downgrade an existing PDLC app."
            )
    row = _build_zero_to_site_app_row(
        workspace_id, actor_id=actor_id, repository=repository,
        default_branch=default_branch, app_name=app_name,
        deploy_credential_id=deploy_credential_id, deploy_provider=deploy_provider,
    )
    try:
        with db.begin_nested():
            db.add(row)
            db.flush()
    except IntegrityError:
        raise ZeroToSiteError(f"A PDLC app for '{repository}' already exists in this workspace.") from None
    return row, True


def _ensure_draft_site_draft(db: Session, workspace_id: UUID, *, actor_id: int) -> Tuple[bool, Optional[str]]:
    """Return ``(workflow_installed, draft_id)``; creates a reviewable ``WorkflowDraft`` (never saves) if absent."""
    saved = (
        db.query(WorkflowDefinition.id)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == DRAFT_SITE_WORKFLOW_NAME,
            WorkflowDefinition.archived_at.is_(None),
        )
        .first()
    )
    if saved is not None:
        return True, None
    made = drafts.make(
        db,
        workspace_id,
        draft_site_workflow_yaml(),
        made_for=actor_id,
        by_auto=True,
        note="Built-in Zero-to-Site PDLC workflow (PRD-322): review and click Save to enable.",
    )
    return False, str(made.id)


def _preflight_bootstrap_sync(
    db: Session, workspace_id: UUID, *, actor_id: int, deploy_credential_id: int,
    repository: Optional[str], create_repo_name: Optional[str], app_name: Optional[str], default_branch: str,
) -> Tuple[int, int, str, str, str]:
    uid = _require_admin_person(db, workspace_id, actor_id)
    cred, deploy_provider = validate_hosting_deploy_credential(db, workspace_id, deploy_credential_id)
    if bool(repository) == bool(create_repo_name):
        raise ZeroToSiteError("Provide either an existing 'repository' (owner/name) OR 'create_repo_name', not both.")
    try:
        clean_branch = validate_branch_name(default_branch or "main", field="default_branch")
        if app_name is not None and str(app_name).strip():
            validate_app_name(app_name, field="app_name")
    except AppYamlError as exc:
        raise ZeroToSiteError(str(exc)) from None
    cred_id, cred_name = int(cred.id), str(cred.name)
    archived = (
        db.query(WorkflowDefinition.id)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == DRAFT_SITE_WORKFLOW_NAME,
            WorkflowDefinition.archived_at.isnot(None),
        )
        .first()
    )
    if archived is not None:
        raise ZeroToSiteError(
            "The 'draft-site-to-deploy' workflow is archived in this workspace. "
            "Restore it on the Workflows page before bootstrapping."
        )
    db.commit()  # Release DB transaction before outbound GitHub I/O.
    return uid, cred_id, cred_name, deploy_provider, clean_branch


def _finalize_bootstrap_sync(
    db: Session, workspace_id: UUID, *, uid: int, slug: str, branch: str, repo_html_url: str,
    resolved_name: str, cred_id: int, cred_name: str, deploy_provider: str, created_repo: bool,
) -> Dict[str, Any]:
    app, created_app = _register_or_verify_site_app(
        db, workspace_id, actor_id=uid, repository=slug, default_branch=branch,
        app_name=resolved_name, deploy_credential_id=cred_id, deploy_provider=deploy_provider,
    )
    effective_branch = str(app.default_branch or branch).strip() or branch
    posture = read_site_approval_posture(db, workspace_id)
    wf_installed, wf_draft_id = _ensure_draft_site_draft(db, workspace_id, actor_id=uid)
    AuditService(db).add(
        workspace_id, uid, "pdlc_site:bootstrapped", resource_type="pdlc_app",
        resource_id=str(app.id), resource_name=app.name,
        details={
            "repository": slug, "default_branch": effective_branch, "created_repo": created_repo,
            "created_app": created_app, "sandbox_mode": "none",
            "deploy_credential_id": cred_id, "deploy_provider": deploy_provider,
            "approval_posture": posture,
            "workflow_installed": wf_installed, "workflow_draft_id": wf_draft_id,
        },
    )
    db.commit()
    db.refresh(app)
    return {
        "app_id": str(app.id), "app_name": str(app.name), "repository": slug, "repo_url": repo_html_url,
        "default_branch": effective_branch, "sandbox_mode": "none", "deploy_credential_id": cred_id,
        "deploy_credential_name": cred_name, "deploy_provider": deploy_provider,
        "created_repo": created_repo, "created_app": created_app,
        "approval_posture": posture, "workflow_name": DRAFT_SITE_WORKFLOW_NAME,
        "workflow_installed": wf_installed, "workflow_draft_id": wf_draft_id,
    }


async def _resolve_target_repo(
    workspace_id: UUID, *, repository: Optional[str], create_repo_name: Optional[str],
    org: Optional[str], default_branch: str, description: Optional[str],
) -> Tuple[str, str, str, bool]:
    if create_repo_name:
        info = await create_private_site_repository(
            workspace_id, repo_name=create_repo_name, org=org, description=description,
        )
        return info["repository"], info["default_branch"], info["html_url"], True
    slug, branch = await _verify_existing_repository(workspace_id, str(repository), default_branch)
    return slug, branch, f"https://github.com/{slug}", False


async def bootstrap_zero_to_site_pdlc(
    db: Session, workspace_id: UUID, *, actor_id: int, deploy_credential_id: int,
    repository: Optional[str] = None, create_repo_name: Optional[str] = None,
    org: Optional[str] = None, app_name: Optional[str] = None,
    default_branch: str = "main", description: Optional[str] = None,
) -> Dict[str, Any]:
    """Admin-gated Zero-to-Site bootstrap: pick/create private repo + register zero-YAML PdlcApp + draft workflow."""
    uid, cred_id, cred_name, deploy_provider, clean_branch = await asyncio.to_thread(
        _preflight_bootstrap_sync,
        db, workspace_id, actor_id=actor_id, deploy_credential_id=deploy_credential_id,
        repository=repository, create_repo_name=create_repo_name, app_name=app_name, default_branch=default_branch,
    )
    slug, branch, repo_html_url, created_repo = await _resolve_target_repo(
        workspace_id, repository=repository, create_repo_name=create_repo_name,
        org=org, default_branch=clean_branch, description=description,
    )
    resolved_name = (app_name or "").strip() or slug.split("/")[-1][:120]
    return await asyncio.to_thread(
        _finalize_bootstrap_sync,
        db, workspace_id, uid=uid, slug=slug, branch=branch, repo_html_url=repo_html_url,
        resolved_name=resolved_name, cred_id=cred_id, cred_name=cred_name,
        deploy_provider=deploy_provider, created_repo=created_repo,
    )


__all__ = [
    "DRAFT_SITE_WORKFLOW_NAME",
    "DRAFT_SITE_WORKFLOW_TITLE",
    "ZeroToSiteError",
    "bootstrap_zero_to_site_pdlc",
    "create_private_site_repository",
    "draft_site_workflow_yaml",
    "read_site_approval_posture",
    "validate_firebase_deploy_credential",
    "validate_hosting_deploy_credential",
    "validate_new_repo_name",
    "validate_org_name",
]
