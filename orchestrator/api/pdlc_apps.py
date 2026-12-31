"""PDLC Apps API routes: connect, detect, configure, and audit apps (PRD-321 US-101, D4)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core import editions
from core.auth.a_person import the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.models.pdlc_apps import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_RELEASE_WINDOW_SECONDS,
    MAX_TIMEOUT_SECONDS,
    PDLC_LEVEL_CHECKABLE,
    PDLC_LEVEL_TRACEABLE,
    PROVENANCE_MODE_GITHUB_ATTESTATIONS,
    PdlcApp,
)
from core.models.sandbox_sessions import OWNER_KIND_APP_BASELINE, STATUS_ACTIVE, SandboxSession
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditService
from core.workspaces.models import WorkspaceMember
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc import refusals
from services.pdlc.alert_rules import alert_config_fingerprint, execute_alert_rules_check
from services.pdlc.app_check import AppCheckRunningError, execute_app_check
from services.pdlc.baseline_collector import baseline_run_lock, record_baseline_and_audit, schedule_baseline_collection
from services.pdlc.app_yaml import (
    AppYamlError, validate_app_name, validate_branch_name, validate_build_command,
    validate_command_string, validate_image_ref, validate_provenance_mode,
    validate_relative_repo_path, validate_release_paths, validate_release_window_seconds,
    validate_safe_field_text, validate_sandbox_mode, validate_sensitive_paths,
    validate_service_labels, validate_trusted_workflow_ref,
)
from services.pdlc.build_provenance import ProvenanceVerificationError, normalize_cosign_public_key_pem
from services.pdlc.detect import DetectionError, detect_app_from_github
from services.pdlc.env_presets import seed_default_environments_for_app
from services.pdlc.github_checks import check_branch_protection
from services.pdlc.github_words import in_words
from services.pdlc.release_state import (
    ReleaseNotFoundError, build_traceability_artifact_checks, verify_releasable_readiness,
)
from services.sandbox.protocol import SandboxError, SandboxPolicyError, validate_commit_sha, validate_package_mirror_url
from services.workflow_engine.checks.base import CheckFailed, NoAnswer
from services.workflow_engine.checks.github_pr import _fetch_branch_head_raw

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/pdlc/apps", tags=["pdlc-apps"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EDITOR_CREATE = Depends(require_workspace_permission("playbooks:create"))
EDITOR_UPDATE = Depends(require_workspace_permission("playbooks:update"))
ADMIN = Depends(require_workspace_permission("workspace:manage"))

ADMIN_ONLY_FIELDS = frozenset({
    "setup_command",
    "check_command",
    "sandbox_image",
    "timeout_seconds",
    "package_mirror_url",
    "allow_public_registries",
    "allow_forks",
    "sensitive_paths",
    "merge_enabled",
    "container_build_enabled",
    "dockerfile_path",
    "container_build_context",
    "container_build_command",
    "image_repository",
    "provenance_mode",
    "cosign_public_key_pem",
    "trusted_workflow_ref",
    "release_executor_name",
    "release_template_name",
    "release_digest_field",
    "release_resource",
    "release_paths",
    "release_pass_if",
    "release_window_seconds",
    "runbook_path",
    "alert_rules_path",
    "alert_test_command",
    "service_labels",
    "sandbox_mode",
    "deploy_credential_id",
})
_PRIVILEGED_DETECTED_CONFIG_KEYS = frozenset({"sandbox_mode", "deploy_credential_id"})


class PdlcAppCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    repository: str = Field(..., min_length=3, max_length=200)
    folder: str = Field(default=".", max_length=200)
    default_branch: str = Field(default="main", min_length=1, max_length=120)
    setup_command: Optional[str] = Field(default=None, max_length=2000)
    check_command: Optional[str] = Field(default=None, max_length=2000)
    junit_report_path: Optional[str] = Field(default=None, max_length=300)
    sandbox_image: Optional[str] = Field(default=None, max_length=300)
    timeout_seconds: Optional[int] = Field(default=None, ge=1, le=MAX_TIMEOUT_SECONDS)
    owner_user_id: Optional[int] = None
    allow_forks: Optional[bool] = None
    package_mirror_url: Optional[str] = Field(default=None, max_length=500)
    allow_public_registries: Optional[bool] = None
    merge_enabled: Optional[bool] = None
    container_build_enabled: Optional[bool] = None
    dockerfile_path: Optional[str] = Field(default=None, max_length=300)
    container_build_context: Optional[str] = Field(default=None, max_length=300)
    container_build_command: Optional[str] = Field(default=None, max_length=500)
    image_repository: Optional[str] = Field(default=None, max_length=300)
    provenance_mode: Optional[str] = Field(default=None, max_length=32)
    cosign_public_key_pem: Optional[str] = Field(default=None, max_length=16384)
    trusted_workflow_ref: Optional[str] = Field(default=None, max_length=300)
    release_executor_name: Optional[str] = Field(default=None, max_length=256)
    release_template_name: Optional[str] = Field(default=None, max_length=120)
    release_digest_field: Optional[str] = Field(default=None, max_length=120)
    release_resource: Optional[str] = Field(default=None, max_length=300)
    release_paths: Optional[List[str]] = None
    release_pass_if: Optional[str] = Field(default=None, max_length=300)
    release_window_seconds: Optional[int] = Field(default=None, ge=1, le=MAX_RELEASE_WINDOW_SECONDS)
    runbook_path: Optional[str] = Field(default=None, max_length=300)
    alert_rules_path: Optional[str] = Field(default=None, max_length=300)
    alert_test_command: Optional[str] = Field(default=None, max_length=500)
    service_labels: Optional[List[str]] = None
    sensitive_paths: Optional[List[str]] = None
    detected_config: Optional[Dict[str, Any]] = None


class PdlcAppUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    default_branch: Optional[str] = Field(default=None, min_length=1, max_length=120)
    setup_command: Optional[str] = Field(default=None, max_length=2000)
    check_command: Optional[str] = Field(default=None, max_length=2000)
    junit_report_path: Optional[str] = Field(default=None, max_length=300)
    sandbox_image: Optional[str] = Field(default=None, max_length=300)
    timeout_seconds: Optional[int] = Field(default=None, ge=1, le=MAX_TIMEOUT_SECONDS)
    owner_user_id: Optional[int] = None
    allow_forks: Optional[bool] = None
    package_mirror_url: Optional[str] = Field(default=None, max_length=500)
    allow_public_registries: Optional[bool] = None
    merge_enabled: Optional[bool] = None
    container_build_enabled: Optional[bool] = None
    dockerfile_path: Optional[str] = Field(default=None, max_length=300)
    container_build_context: Optional[str] = Field(default=None, max_length=300)
    container_build_command: Optional[str] = Field(default=None, max_length=500)
    image_repository: Optional[str] = Field(default=None, max_length=300)
    provenance_mode: Optional[str] = Field(default=None, max_length=32)
    cosign_public_key_pem: Optional[str] = Field(default=None, max_length=16384)
    trusted_workflow_ref: Optional[str] = Field(default=None, max_length=300)
    release_executor_name: Optional[str] = Field(default=None, max_length=256)
    release_template_name: Optional[str] = Field(default=None, max_length=120)
    release_digest_field: Optional[str] = Field(default=None, max_length=120)
    release_resource: Optional[str] = Field(default=None, max_length=300)
    release_paths: Optional[List[str]] = None
    release_pass_if: Optional[str] = Field(default=None, max_length=300)
    release_window_seconds: Optional[int] = Field(default=None, ge=1, le=MAX_RELEASE_WINDOW_SECONDS)
    runbook_path: Optional[str] = Field(default=None, max_length=300)
    alert_rules_path: Optional[str] = Field(default=None, max_length=300)
    alert_test_command: Optional[str] = Field(default=None, max_length=500)
    service_labels: Optional[List[str]] = None
    sensitive_paths: Optional[List[str]] = None


class PdlcAppDetectRequest(BaseModel):
    repository: str = Field(..., min_length=3, max_length=200)
    branch: str = Field(default="main", min_length=1, max_length=120)
    folder: str = Field(default=".", max_length=200)


class PdlcAppBaselineRequest(BaseModel):
    commit: Optional[str] = Field(default=None, min_length=40, max_length=40)  # None: the newest of the default branch
    run_id: Optional[UUID] = None


class PdlcAppVerifyTraceableRequest(BaseModel):
    commit: Optional[str] = Field(default=None, min_length=40, max_length=40)
    run_id: Optional[UUID] = None


_NON_NULLABLE_UPDATE_FIELDS = frozenset({
    "name",
    "default_branch",
    "timeout_seconds",
    "allow_forks",
    "allow_public_registries",
    "merge_enabled",
    "container_build_enabled",
    "provenance_mode",
    "release_paths",
    "service_labels",
    "sensitive_paths",
})


def _validate_mirror_url(raw: Optional[str]) -> Optional[str]:
    if raw is None or not str(raw).strip():
        return None
    try:
        return validate_package_mirror_url(str(raw))
    except SandboxPolicyError as exc:
        raise HTTPException(status_code=400, detail=refusals.setting(exc, "package_mirror_url")) from None


def _validate_owner_member(db: Session, workspace_id: UUID, owner_user_id: Optional[int]) -> Optional[int]:
    if owner_user_id is None:
        return None
    member = (
        db.query(WorkspaceMember.id)
        .filter(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == owner_user_id,
            WorkspaceMember.is_active.is_(True),
        )
        .first()
    )
    if member is not None:
        return owner_user_id
    ws_owner = db.query(Workspace.owner_id).filter(Workspace.id == workspace_id).scalar()
    if ws_owner is not None and int(ws_owner) == int(owner_user_id):
        return owner_user_id
    raise HTTPException(status_code=400, detail="The owner of an app has to be someone in this workspace. Pick someone else.")


def _validate_app_fields(values: Dict[str, Any], *, is_update: bool = False) -> Dict[str, Any]:
    cleaned = dict(values)
    if is_update:
        for key in _NON_NULLABLE_UPDATE_FIELDS:
            if key in cleaned and cleaned[key] is None:
                raise HTTPException(status_code=422, detail=f"{key} cannot be null.")
    try:
        _validate_text_fields(cleaned)
    except GitGrantError:
        raise HTTPException(status_code=400, detail=refusals.NOT_A_REPOSITORY) from None
    except (AppYamlError, ProvenanceVerificationError) as exc:
        raise HTTPException(status_code=400, detail=refusals.setting(exc)) from None
    if "package_mirror_url" in cleaned:
        cleaned["package_mirror_url"] = _validate_mirror_url(cleaned["package_mirror_url"])
    return cleaned


def _validate_build_fields(cleaned: Dict[str, Any]) -> None:
    if cleaned.get("dockerfile_path") is not None:
        cleaned["dockerfile_path"] = validate_relative_repo_path(
            cleaned["dockerfile_path"], field="dockerfile_path", allow_dot=False,
        )
    if cleaned.get("container_build_context") is not None:
        cleaned["container_build_context"] = validate_relative_repo_path(
            cleaned["container_build_context"], field="container_build_context", allow_dot=True,
        )
    if "container_build_command" in cleaned:
        cleaned["container_build_command"] = validate_build_command(
            cleaned["container_build_command"], field="container_build_command",
        )


def _validate_release_fields(cleaned: Dict[str, Any]) -> None:
    if "image_repository" in cleaned:
        cleaned["image_repository"] = validate_image_ref(cleaned["image_repository"], field="image_repository")
    if cleaned.get("provenance_mode") is not None:
        cleaned["provenance_mode"] = validate_provenance_mode(cleaned["provenance_mode"], field="provenance_mode")
    if "cosign_public_key_pem" in cleaned:
        cleaned["cosign_public_key_pem"] = normalize_cosign_public_key_pem(cleaned["cosign_public_key_pem"])
    if "trusted_workflow_ref" in cleaned:
        cleaned["trusted_workflow_ref"] = validate_trusted_workflow_ref(
            cleaned["trusted_workflow_ref"], field="trusted_workflow_ref",
        )
    for field_name, max_len in (
        ("release_executor_name", 256),
        ("release_template_name", 120),
        ("release_digest_field", 120),
        ("release_resource", 300),
        ("release_pass_if", 300),
    ):
        if field_name in cleaned:
            cleaned[field_name] = validate_safe_field_text(cleaned[field_name], field=field_name, max_len=max_len)
    if cleaned.get("release_paths") is not None:
        cleaned["release_paths"] = list(validate_release_paths(cleaned["release_paths"], field="release_paths"))
    if "release_window_seconds" in cleaned:
        cleaned["release_window_seconds"] = validate_release_window_seconds(
            cleaned["release_window_seconds"], field="release_window_seconds",
        )


def _validate_obs_fields(cleaned: Dict[str, Any]) -> None:
    if cleaned.get("runbook_path") is not None:
        cleaned["runbook_path"] = validate_relative_repo_path(cleaned["runbook_path"], field="runbook_path", allow_dot=False)
    if cleaned.get("alert_rules_path") is not None:
        cleaned["alert_rules_path"] = validate_relative_repo_path(
            cleaned["alert_rules_path"], field="alert_rules_path", allow_dot=False,
        )
    if "alert_test_command" in cleaned:
        cleaned["alert_test_command"] = validate_build_command(cleaned["alert_test_command"], field="alert_test_command")
    if cleaned.get("service_labels") is not None:
        cleaned["service_labels"] = list(validate_service_labels(cleaned["service_labels"], field="service_labels"))


def _validate_text_fields(cleaned: Dict[str, Any]) -> None:
    if cleaned.get("name") is not None:
        cleaned["name"] = validate_app_name(cleaned["name"], field="name")
    if cleaned.get("repository") is not None:
        cleaned["repository"] = validate_repo_slug(cleaned["repository"])
    if cleaned.get("folder") is not None:
        cleaned["folder"] = validate_relative_repo_path(cleaned["folder"], field="folder", allow_dot=True)
    if cleaned.get("default_branch") is not None:
        cleaned["default_branch"] = validate_branch_name(cleaned["default_branch"], field="default_branch")
    if cleaned.get("junit_report_path") is not None:
        cleaned["junit_report_path"] = validate_relative_repo_path(cleaned["junit_report_path"], field="junit_report_path")
    if "sandbox_image" in cleaned:
        cleaned["sandbox_image"] = validate_image_ref(cleaned["sandbox_image"], field="sandbox_image")
    if "setup_command" in cleaned:
        cleaned["setup_command"] = validate_command_string(cleaned["setup_command"], field="setup_command")
    if "check_command" in cleaned:
        cleaned["check_command"] = validate_command_string(cleaned["check_command"], field="check_command")
    _validate_build_fields(cleaned)
    _validate_release_fields(cleaned)
    _validate_obs_fields(cleaned)
    if cleaned.get("sensitive_paths") is not None:
        cleaned["sensitive_paths"] = list(validate_sensitive_paths(cleaned["sensitive_paths"]))


def _enforce_policy(db: Session, ctx: RequestContext, fields: Dict[str, Any]) -> bool:
    """Verify Enterprise D4/D6 rules and admin permission for privileged fields; returns True if admin fields present."""
    caps = editions.current()
    if fields.get("allow_public_registries") is True and not caps.allows_public_package_registries:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This copy of Automatos does not let apps fetch packages from the internet. Give the address of your own package mirror instead.",
        )
    if fields.get("merge_enabled") is True and not caps.core_pr_merge:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Merging from here is switched off on this server. Whoever looks after the server can switch it on (ENTERPRISE_CORE_PR_MERGE_ENABLED).",
        )
    has_admin_field = any(k in ADMIN_ONLY_FIELDS for k in fields)
    if has_admin_field and not workspace_permission_granted(db, ctx, "workspace:manage"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=refusals.ONLY_ADMINS,
        )
    return has_admin_field


def _serialize_app(row: PdlcApp) -> Dict[str, Any]:
    return {
        "id": str(row.id),
        "workspace_id": str(row.workspace_id),
        "name": row.name,
        "repository": row.repository,
        "folder": row.folder,
        "default_branch": row.default_branch,
        "setup_command": row.setup_command,
        "check_command": row.check_command,
        "junit_report_path": row.junit_report_path,
        "sandbox_image": row.sandbox_image,
        "timeout_seconds": row.timeout_seconds,
        "owner_user_id": row.owner_user_id,
        "level": row.level,
        "allow_forks": bool(row.allow_forks),
        "package_mirror_url": row.package_mirror_url,
        "allow_public_registries": bool(row.allow_public_registries),
        "merge_enabled": bool(row.merge_enabled),
        "container_build_enabled": bool(row.container_build_enabled),
        "dockerfile_path": row.dockerfile_path,
        "container_build_context": row.container_build_context,
        "container_build_command": row.container_build_command,
        "image_repository": row.image_repository,
        "provenance_mode": row.provenance_mode,
        "cosign_public_key_pem": row.cosign_public_key_pem,
        "trusted_workflow_ref": row.trusted_workflow_ref,
        "release_executor_name": row.release_executor_name,
        "release_template_name": row.release_template_name,
        "release_digest_field": row.release_digest_field,
        "release_resource": row.release_resource,
        "release_paths": list(row.release_paths or []),
        "release_pass_if": row.release_pass_if,
        "release_window_seconds": row.release_window_seconds,
        "runbook_path": row.runbook_path,
        "alert_rules_path": row.alert_rules_path,
        "alert_test_command": row.alert_test_command,
        "service_labels": list(row.service_labels or []),
        "sensitive_paths": list(row.sensitive_paths or []),
        "main_baseline": row.main_baseline,
        "detected_config": row.detected_config,
        "env_preset": getattr(row, "env_preset", None),
        "deploy_bridge_mode": getattr(row, "deploy_bridge_mode", None),
        "created_by": row.created_by,
        "updated_by": row.updated_by,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _get_app_or_404(db: Session, workspace_id: UUID, app_id: UUID) -> PdlcApp:
    row = db.query(PdlcApp).filter(PdlcApp.id == app_id, PdlcApp.workspace_id == workspace_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail=refusals.NO_APP)
    return row


@router.get("", dependencies=[VIEWER])
def list_pdlc_apps(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List connected PDLC apps in the caller's workspace."""
    rows = db.query(PdlcApp).filter(PdlcApp.workspace_id == ctx.workspace_id).order_by(PdlcApp.name.asc()).all()
    return {"items": [_serialize_app(r) for r in rows], "total": len(rows)}


@router.get("/{app_id}", dependencies=[VIEWER])
def get_pdlc_app(
    app_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Fetch a single PDLC app in the caller's workspace."""
    return _serialize_app(_get_app_or_404(db, ctx.workspace_id, app_id))


def _build_pdlc_app_row(
    workspace_id: UUID, cleaned: Dict[str, Any], owner_user_id: Optional[int], actor_id: Optional[int],
) -> PdlcApp:
    return PdlcApp(
        workspace_id=workspace_id,
        name=cleaned["name"],
        repository=cleaned["repository"],
        folder=cleaned.get("folder") or ".",
        default_branch=cleaned.get("default_branch") or "main",
        setup_command=cleaned.get("setup_command"),
        check_command=cleaned.get("check_command"),
        junit_report_path=cleaned.get("junit_report_path"),
        sandbox_image=cleaned.get("sandbox_image"),
        timeout_seconds=cleaned.get("timeout_seconds") or DEFAULT_TIMEOUT_SECONDS,
        owner_user_id=owner_user_id,
        allow_forks=bool(cleaned.get("allow_forks", False)),
        package_mirror_url=cleaned.get("package_mirror_url"),
        allow_public_registries=bool(cleaned.get("allow_public_registries", False)),
        merge_enabled=bool(cleaned.get("merge_enabled", False)),
        container_build_enabled=bool(cleaned.get("container_build_enabled", False)),
        dockerfile_path=cleaned.get("dockerfile_path"),
        container_build_context=cleaned.get("container_build_context"),
        container_build_command=cleaned.get("container_build_command"),
        image_repository=cleaned.get("image_repository"),
        provenance_mode=cleaned.get("provenance_mode") or PROVENANCE_MODE_GITHUB_ATTESTATIONS,
        cosign_public_key_pem=cleaned.get("cosign_public_key_pem"),
        trusted_workflow_ref=cleaned.get("trusted_workflow_ref"),
        release_executor_name=cleaned.get("release_executor_name"),
        release_template_name=cleaned.get("release_template_name"),
        release_digest_field=cleaned.get("release_digest_field"),
        release_resource=cleaned.get("release_resource"),
        release_paths=cleaned.get("release_paths") or [],
        release_pass_if=cleaned.get("release_pass_if"),
        release_window_seconds=cleaned.get("release_window_seconds"),
        runbook_path=cleaned.get("runbook_path"),
        alert_rules_path=cleaned.get("alert_rules_path"),
        alert_test_command=cleaned.get("alert_test_command"),
        service_labels=cleaned.get("service_labels") or [],
        sensitive_paths=cleaned.get("sensitive_paths") or [],
        detected_config=cleaned.get("detected_config"),
        created_by=actor_id,
        updated_by=actor_id,
    )


def _extract_privileged_detected_config(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if k in _PRIVILEGED_DETECTED_CONFIG_KEYS and v is not None}


def _validate_detected_config(db: Session, workspace_id: UUID, raw: Any) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="We can't use what was found in the repository. Look at the repository again.")
    cleaned = dict(raw)
    if "sandbox_mode" in cleaned and cleaned["sandbox_mode"] is not None:
        try:
            cleaned["sandbox_mode"] = validate_sandbox_mode(cleaned["sandbox_mode"])
        except AppYamlError as exc:
            raise HTTPException(status_code=400, detail=refusals.setting(exc, "sandbox_mode")) from None
    if "deploy_credential_id" in cleaned and cleaned["deploy_credential_id"] is not None:
        from services.pdlc.zero_to_site import ZeroToSiteError, validate_firebase_deploy_credential

        raw_cid = cleaned["deploy_credential_id"]
        if isinstance(raw_cid, bool) or not isinstance(raw_cid, int):
            raise HTTPException(status_code=400, detail="We don't know that sign-in for hosting. Pick one from the list.")
        try:
            cred = validate_firebase_deploy_credential(db, workspace_id, raw_cid)
        except ZeroToSiteError as exc:
            logger.info("[pdlc] a sign-in for hosting was refused: %s", exc)
            raise HTTPException(status_code=400, detail="We can't use that sign-in for hosting. Pick another one, or make a new one under Settings, then Credentials.") from None
        cleaned["deploy_credential_id"] = int(cred.id)
    return cleaned


@router.post("", status_code=201, dependencies=[EDITOR_CREATE])
def create_pdlc_app(
    body: PdlcAppCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Connect a repository/folder as a PDLC app. Admin permission required for custom commands/image/mirror/lists."""
    provided = body.model_dump(exclude_unset=True)
    privileged = {k: v for k, v in provided.items() if k in ADMIN_ONLY_FIELDS and v is not None}
    privileged.update(_extract_privileged_detected_config(provided.get("detected_config")))
    is_admin_change = _enforce_policy(db, ctx, privileged)
    cleaned = _validate_app_fields(provided)
    if "detected_config" in cleaned:
        cleaned["detected_config"] = _validate_detected_config(db, ctx.workspace_id, cleaned["detected_config"])
    owner_user_id = _validate_owner_member(db, ctx.workspace_id, cleaned.get("owner_user_id"))
    actor_id = the_person(db, ctx)
    row = _build_pdlc_app_row(ctx.workspace_id, cleaned, owner_user_id, actor_id)
    try:
        with db.begin_nested():
            db.add(row)
            db.flush()
    except IntegrityError:
        raise HTTPException(status_code=409, detail="This folder of the repository is connected already. You find it on the Apps page.") from None
    seed_default_environments_for_app(db, ctx.workspace_id, row)
    if is_admin_change:
        AuditService(db).add(
            ctx.workspace_id, actor_id, "pdlc_app:created",
            resource_type="pdlc_app", resource_id=str(row.id), resource_name=row.name,
            details={"repository": row.repository, "folder": row.folder, "admin_fields": sorted(privileged)},
        )
    db.commit()
    db.refresh(row)
    return _serialize_app(row)


@router.patch("/{app_id}", dependencies=[EDITOR_UPDATE])
def update_pdlc_app(
    app_id: UUID,
    body: PdlcAppUpdate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Update a PDLC app. Admin permission and audit row required for privileged fields."""
    row = _get_app_or_404(db, ctx.workspace_id, app_id)
    provided = body.model_dump(exclude_unset=True)
    is_admin_change = _enforce_policy(db, ctx, provided)
    cleaned = _validate_app_fields(provided, is_update=True)
    if "owner_user_id" in cleaned:
        cleaned["owner_user_id"] = _validate_owner_member(db, ctx.workspace_id, cleaned["owner_user_id"])
    before = {k: getattr(row, k) for k in cleaned if k in ADMIN_ONLY_FIELDS}
    for key, value in cleaned.items():
        setattr(row, key, value)
    actor_id = the_person(db, ctx)
    row.updated_by = actor_id
    db.flush()
    if is_admin_change:
        after = {k: getattr(row, k) for k in before}
        AuditService(db).add(
            ctx.workspace_id, actor_id, "pdlc_app:updated",
            resource_type="pdlc_app", resource_id=str(row.id), resource_name=row.name,
            details={"before": before, "after": after},
        )
    db.commit()
    db.refresh(row)
    return _serialize_app(row)


@router.delete("/{app_id}", dependencies=[ADMIN])
def delete_pdlc_app(
    app_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Delete a PDLC app (workspace admin only, audited)."""
    row = _get_app_or_404(db, ctx.workspace_id, app_id)
    actor_id = the_person(db, ctx)
    details = {"repository": row.repository, "folder": row.folder}
    name = row.name
    db.delete(row)
    AuditService(db).add(
        ctx.workspace_id, actor_id, "pdlc_app:deleted",
        resource_type="pdlc_app", resource_id=str(app_id), resource_name=name, details=details,
    )
    db.commit()
    return {"deleted": True, "id": str(app_id)}


@router.post("/detect", dependencies=[EDITOR_CREATE])
async def detect_pdlc_app(
    body: PdlcAppDetectRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Detect app setup/check commands from the repository's protected branch."""
    try:
        repo = validate_repo_slug(body.repository)
        branch = validate_branch_name(body.branch, field="branch")
        folder = validate_relative_repo_path(body.folder, field="folder", allow_dot=True)
    except GitGrantError:
        raise HTTPException(status_code=400, detail=refusals.NOT_A_REPOSITORY) from None
    except AppYamlError as exc:
        raise HTTPException(status_code=400, detail=refusals.setting(exc)) from None
    try:
        detected = await detect_app_from_github(
            ctx.workspace_id, repository=repo, branch=branch, folder=folder,
        )
    except DetectionError as exc:
        logger.warning("[pdlc] nothing could be found in %s: %s", repo, exc)
        raise HTTPException(status_code=422, detail=exc.said) from None
    except AppYamlError as exc:
        raise HTTPException(status_code=422, detail=refusals.settings_file(exc)) from None
    return detected.to_dict()


@router.get("/{app_id}/protection", dependencies=[VIEWER])
async def get_pdlc_app_protection(
    app_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Inspect GitHub branch protection & rulesets for the app's default branch (PRD-321 US-108)."""
    row = _get_app_or_404(db, ctx.workspace_id, app_id)
    repo, branch = row.repository, row.default_branch
    result = await check_branch_protection(ctx.workspace_id, repo, branch)
    return {"app_id": str(app_id), **result}


@router.get("/{app_id}/baseline/{run_id}", dependencies=[VIEWER])
def get_pdlc_app_baseline_status(
    app_id: UUID,
    run_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read-only status check for an in-flight baseline run (resume/record via POST /baseline with run_id)."""
    row = _get_app_or_404(db, ctx.workspace_id, app_id)
    active = (
        db.query(SandboxSession)
        .filter(
            SandboxSession.workspace_id == ctx.workspace_id,
            SandboxSession.workflow_run_id == run_id,
            SandboxSession.owner_kind == OWNER_KIND_APP_BASELINE,
            SandboxSession.status == STATUS_ACTIVE,
        )
        .first()
    )
    return {
        "app_id": str(app_id),
        "run_id": str(run_id),
        "status": "running" if active is not None else "idle",
        "commit": active.checked_commit if active is not None else None,
        "level": row.level,
        "baseline": row.main_baseline,
    }


@router.post("/{app_id}/baseline", dependencies=[EDITOR_UPDATE])
async def run_pdlc_app_baseline(
    app_id: UUID,
    body: PdlcAppBaselineRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Start or resume polling a baseline check on the app's default branch, audit, and promote on counted pass."""
    row, actor_id = _get_app_or_404(db, ctx.workspace_id, app_id), the_person(db, ctx)
    repository, branch, run_id = str(row.repository), str(row.default_branch), body.run_id or uuid4()
    if body.run_id is not None and body.commit is None:
        raise HTTPException(status_code=422, detail="We don't know which version this check is about. Start a new check on the app's own page.")
    db.commit()  # No session is held while GitHub is asked.
    commit = await _resolve_traceable_commit(ctx.workspace_id, repository, branch, body.commit)
    async with baseline_run_lock(run_id):
        if body.run_id is not None:
            db.refresh(row)
            existing = row.main_baseline if isinstance(row.main_baseline, dict) else {}
            if existing.get("run_id") == str(run_id) and existing.get("commit") == commit:
                return {"status": "completed", "run_id": str(run_id), "commit": commit, "app": _serialize_app(row), "baseline": existing}
        try:
            result = await execute_app_check(
                db, workspace_id=ctx.workspace_id, run_id=run_id, app_ref=str(row.id),
                commit=commit, owner_kind=OWNER_KIND_APP_BASELINE,
            )
        except AppCheckRunningError:
            schedule_baseline_collection(
                workspace_id=ctx.workspace_id, app_id=row.id, run_id=run_id, commit=commit,
                actor_id=actor_id, owner_kind=OWNER_KIND_APP_BASELINE,
                max_wait_seconds=float((row.timeout_seconds or DEFAULT_TIMEOUT_SECONDS) + 60),
            )
            return {"status": "running", "run_id": str(run_id), "app_id": str(app_id), "commit": commit}
        baseline = record_baseline_and_audit(
            db, workspace_id=ctx.workspace_id, row=row, commit=commit,
            result=result, actor_id=actor_id, run_id=run_id,
        )
        db.commit()
        db.refresh(row)
    return {"status": "completed", "run_id": str(run_id), "commit": commit, "app": _serialize_app(row), "check": result, "baseline": baseline}


async def _resolve_traceable_commit(
    workspace_id: UUID, repository: str, default_branch: str, raw_commit: Optional[str],
) -> str:
    if raw_commit:
        try:
            return validate_commit_sha(raw_commit)
        except SandboxError:
            raise HTTPException(status_code=400, detail="We don't know that version of the app. Start a new check on the app's own page.") from None
    owner, repo_name = repository.split("/", 1)
    try:
        exists, head_sha = await _fetch_branch_head_raw(workspace_id, owner, repo_name, default_branch)
    except (CheckFailed, NoAnswer) as exc:
        raise HTTPException(status_code=422, detail=in_words(exc)) from None
    if not exists or not head_sha:
        raise HTTPException(status_code=422, detail=f"GitHub has no branch '{default_branch}' in this repository. Change it in the app's settings.")
    return head_sha


def _lock_and_check_traceable_app(
    db: Session,
    ctx: RequestContext,
    app_id: UUID,
    expected_fingerprint: str,
    result: Dict[str, Any],
) -> PdlcApp:
    row = (
        db.query(PdlcApp)
        .filter(PdlcApp.id == app_id, PdlcApp.workspace_id == ctx.workspace_id)
        .with_for_update()
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail=refusals.NO_APP)
    current_fp = alert_config_fingerprint(row)
    result_fp = str(result.get("config_fingerprint") or "")
    if current_fp != expected_fingerprint or (result_fp and result_fp != current_fp):
        db.commit()
        raise HTTPException(
            status_code=409,
            detail="App observability configuration changed during verification; re-run verify-traceable.",
        )
    return row


def _record_traceable_verification(
    db: Session,
    ctx: RequestContext,
    app_id: UUID,
    commit: str,
    expected_fingerprint: str,
    result: Dict[str, Any],
) -> tuple[PdlcApp, bool, bool]:
    row = _lock_and_check_traceable_app(db, ctx, app_id, expected_fingerprint, result)
    still_configured = bool((row.runbook_path or "").strip()) and bool((row.alert_rules_path or "").strip())
    verified = (
        still_configured
        and bool(result.get("passed"))
        and not bool(result.get("skipped"))
        and bool(result.get("runbook_found"))
    )
    level_before = row.level
    if verified and row.level == PDLC_LEVEL_CHECKABLE:
        row.level = PDLC_LEVEL_TRACEABLE
    AuditService(db).add(
        ctx.workspace_id,
        the_person(db, ctx),
        "pdlc_app:traceable_verified",
        resource_type="pdlc_app",
        resource_id=str(row.id),
        resource_name=row.name,
        details={
            "commit": commit,
            "verified": verified,
            "outcome": result.get("outcome"),
            "rules_checked": result.get("rules_checked"),
            "tests_run": result.get("tests_run"),
            "runbook_found": result.get("runbook_found"),
            "level_before": level_before,
            "level_after": row.level,
        },
    )
    db.commit()
    db.refresh(row)
    return row, verified, row.level != level_before


@router.post("/{app_id}/verify-traceable", dependencies=[ADMIN])
async def verify_pdlc_app_traceable(
    app_id: UUID,
    body: Optional[PdlcAppVerifyTraceableRequest] = None,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Verify runbook + alert rules on the default branch and promote ``checkable`` -> ``traceable`` (PRD-321 US-304)."""
    row = _get_app_or_404(db, ctx.workspace_id, app_id)
    if not (row.runbook_path or "").strip() or not (row.alert_rules_path or "").strip():
        raise HTTPException(
            status_code=400,
            detail="Both runbook_path and alert_rules_path must be configured before verifying traceable status.",
        )
    app_ref, repository, default_branch = str(row.id), str(row.repository), str(row.default_branch)
    expected_fp = alert_config_fingerprint(row)
    # Release the initial read transaction before any GitHub or sandbox I/O.
    db.commit()
    req = body or PdlcAppVerifyTraceableRequest()
    commit = await _resolve_traceable_commit(ctx.workspace_id, repository, default_branch, req.commit)
    run_id = req.run_id or uuid4()
    try:
        result = await execute_alert_rules_check(
            db,
            workspace_id=ctx.workspace_id,
            run_id=run_id,
            app_ref=app_ref,
            commit=commit,
            require_configured=True,
            verify_runbook=True,
            owner_kind=OWNER_KIND_APP_BASELINE,
        )
    except AppCheckRunningError:
        return {"status": "running", "run_id": str(run_id), "app_id": str(app_id), "commit": commit}
    locked_row, verified, promoted = _record_traceable_verification(db, ctx, app_id, commit, expected_fp, result)
    return {
        "status": "completed", "run_id": str(run_id), "verified": verified, "promoted": promoted,
        "app": _serialize_app(locked_row), "check": result,
        "traceability_checks": build_traceability_artifact_checks(locked_row, result),
    }


@router.post("/{app_id}/verify-releasable", dependencies=[ADMIN])
def verify_pdlc_app_releasable(
    app_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Verify signed-build + PRD-316 Executor readiness and promote ``checkable``/``traceable`` -> ``releasable``."""
    try:
        res = verify_releasable_readiness(db, ctx.workspace_id, app_id=app_id, actor_id=the_person(db, ctx))
    except ReleaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    db.commit()
    row = res["app_row"]
    db.refresh(row)
    return {
        "verified": res["verified"],
        "promoted": res["promoted"],
        "deploy_bridge_mode": res.get("deploy_bridge_mode"),
        "reasons": res["reasons"],
        "human_checks": res.get("human_checks", []),
        "checks": res["checks"],
        "app": _serialize_app(row),
    }
