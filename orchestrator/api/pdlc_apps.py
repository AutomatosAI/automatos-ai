"""PDLC Apps API routes: connect, detect, configure, and audit apps (PRD-321 US-101, D4)."""

from __future__ import annotations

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
from core.models.pdlc_apps import DEFAULT_TIMEOUT_SECONDS, MAX_TIMEOUT_SECONDS, PdlcApp
from core.models.sandbox_sessions import OWNER_KIND_APP_BASELINE, STATUS_ACTIVE, SandboxSession
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditService
from core.workspaces.models import WorkspaceMember
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.app_check import AppCheckRunningError, execute_app_check, record_main_baseline
from services.pdlc.app_yaml import (
    AppYamlError,
    validate_app_name,
    validate_branch_name,
    validate_build_command,
    validate_command_string,
    validate_image_ref,
    validate_relative_repo_path,
    validate_sensitive_paths,
)
from services.pdlc.detect import DetectionError, detect_app_from_github
from services.pdlc.github_checks import check_branch_protection
from services.sandbox.protocol import SandboxError, SandboxPolicyError, validate_commit_sha, validate_package_mirror_url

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
})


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
    sensitive_paths: Optional[List[str]] = None


class PdlcAppDetectRequest(BaseModel):
    repository: str = Field(..., min_length=3, max_length=200)
    branch: str = Field(default="main", min_length=1, max_length=120)
    folder: str = Field(default=".", max_length=200)


class PdlcAppBaselineRequest(BaseModel):
    commit: str = Field(..., min_length=40, max_length=40)
    run_id: Optional[UUID] = None


_NON_NULLABLE_UPDATE_FIELDS = frozenset({
    "name",
    "default_branch",
    "timeout_seconds",
    "allow_forks",
    "allow_public_registries",
    "merge_enabled",
    "container_build_enabled",
    "sensitive_paths",
})


def _validate_mirror_url(raw: Optional[str]) -> Optional[str]:
    if raw is None or not str(raw).strip():
        return None
    try:
        return validate_package_mirror_url(str(raw))
    except SandboxPolicyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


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
    raise HTTPException(status_code=400, detail="owner_user_id must belong to an active member of this workspace.")


def _validate_app_fields(values: Dict[str, Any], *, is_update: bool = False) -> Dict[str, Any]:
    cleaned = dict(values)
    if is_update:
        for key in _NON_NULLABLE_UPDATE_FIELDS:
            if key in cleaned and cleaned[key] is None:
                raise HTTPException(status_code=422, detail=f"{key} cannot be null.")
    try:
        _validate_text_fields(cleaned)
    except (GitGrantError, AppYamlError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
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
    if cleaned.get("sensitive_paths") is not None:
        cleaned["sensitive_paths"] = list(validate_sensitive_paths(cleaned["sensitive_paths"]))


def _enforce_policy(db: Session, ctx: RequestContext, fields: Dict[str, Any]) -> bool:
    """Verify Enterprise D4/D6 rules and admin permission for privileged fields; returns True if admin fields present."""
    caps = editions.current()
    if fields.get("allow_public_registries") is True and not caps.allows_public_package_registries:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public package registries are disabled in this edition; configure package_mirror_url instead.",
        )
    if fields.get("merge_enabled") is True and not caps.core_pr_merge:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Enterprise workflow PR merge is disabled by the operator (ENTERPRISE_CORE_PR_MERGE_ENABLED is off).",
        )
    has_admin_field = any(k in ADMIN_ONLY_FIELDS for k in fields)
    if has_admin_field and not workspace_permission_granted(db, ctx, "workspace:manage"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Permission denied: workspace:manage is required to modify commands, image, mirror, "
                "forks, container build, merge policy, or sensitive paths."
            ),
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
        "sensitive_paths": list(row.sensitive_paths or []),
        "main_baseline": row.main_baseline,
        "detected_config": row.detected_config,
        "created_by": row.created_by,
        "updated_by": row.updated_by,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _get_app_or_404(db: Session, workspace_id: UUID, app_id: UUID) -> PdlcApp:
    row = db.query(PdlcApp).filter(PdlcApp.id == app_id, PdlcApp.workspace_id == workspace_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="PDLC app not found.")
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
        sensitive_paths=cleaned.get("sensitive_paths") or [],
        detected_config=cleaned.get("detected_config"),
        created_by=actor_id,
        updated_by=actor_id,
    )


@router.post("", status_code=201, dependencies=[EDITOR_CREATE])
def create_pdlc_app(
    body: PdlcAppCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Connect a repository/folder as a PDLC app. Admin permission required for custom commands/image/mirror/lists."""
    provided = body.model_dump(exclude_unset=True)
    privileged = {k: v for k, v in provided.items() if k in ADMIN_ONLY_FIELDS and v is not None}
    is_admin_change = _enforce_policy(db, ctx, privileged)
    cleaned = _validate_app_fields(provided)
    owner_user_id = _validate_owner_member(db, ctx.workspace_id, cleaned.get("owner_user_id"))
    actor_id = the_person(db, ctx)
    row = _build_pdlc_app_row(ctx.workspace_id, cleaned, owner_user_id, actor_id)
    try:
        with db.begin_nested():
            db.add(row)
            db.flush()
    except IntegrityError:
        raise HTTPException(status_code=409, detail="An app for this repository and folder already exists.") from None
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
    except (GitGrantError, AppYamlError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    try:
        detected = await detect_app_from_github(
            ctx.workspace_id, repository=repo, branch=branch, folder=folder,
        )
    except (DetectionError, AppYamlError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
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
    row = _get_app_or_404(db, ctx.workspace_id, app_id)
    try:
        commit = validate_commit_sha(body.commit)
    except SandboxError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    run_id = body.run_id or uuid4()
    try:
        result = await execute_app_check(
            db,
            workspace_id=ctx.workspace_id,
            run_id=run_id,
            app_ref=str(row.id),
            commit=commit,
            owner_kind=OWNER_KIND_APP_BASELINE,
        )
    except AppCheckRunningError:
        return {"status": "running", "run_id": str(run_id), "app_id": str(app_id), "commit": commit}
    level_before = row.level
    baseline = record_main_baseline(db, row, result)
    actor_id = the_person(db, ctx)
    AuditService(db).add(
        ctx.workspace_id,
        actor_id,
        "pdlc_app:baseline_recorded",
        resource_type="pdlc_app",
        resource_id=str(row.id),
        resource_name=row.name,
        details={
            "commit": commit,
            "outcome": baseline["outcome"],
            "tests_run": baseline["tests_run"],
            "level_before": level_before,
            "level_after": row.level,
        },
    )
    db.commit()
    db.refresh(row)
    return {"status": "completed", "run_id": str(run_id), "app": _serialize_app(row), "check": result, "baseline": baseline}
