"""Workspace Coding Sandbox status, live sessions, and kill-switch routes (PRD-296 Wave 4).

- ``GET    /api/sandboxes/status``        read-only runtime status, active sessions, and recent branch-guard audits
- ``DELETE /api/sandboxes/{session_id}``  immediately destroy an active sandbox and revoke its ``gtok_*`` grants

All routes require ``workspace:manage`` permission. No runner tokens, container refs,
internal IPs, or raw credentials are ever returned.
"""

from __future__ import annotations

from typing import Any, Dict, List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_
from sqlalchemy.orm import Session

from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.credentials import Credential, CredentialAuditLog
from core.models.sandbox_sessions import (
    STATUS_ACTIVE,
    STATUS_DESTROYING,
    STATUS_FAILED,
    STATUS_PROVISIONING,
    SandboxSession,
)
from core.workspaces.audit_route import records
from services.sandbox.byo_credentials import list_configured_byo_drivers
from services.sandbox.manager import SandboxManager, registered_sandbox_drivers

router = APIRouter(prefix="/api/sandboxes", tags=["sandboxes"])

_PANEL_ACTIVE_STATUSES = (STATUS_ACTIVE, STATUS_PROVISIONING, STATUS_DESTROYING, STATUS_FAILED)

_SAFE_AUDIT_META_KEYS = frozenset({
    "session_id", "driver", "image_ref", "repo", "branch", "ref", "status", "final_status",
})


def _extract_ref_names(raw_refs: Any) -> List[str]:
    """Return string ref names only from a push audit's ``refs`` list."""
    if not isinstance(raw_refs, list):
        return []
    names: List[str] = []
    for item in raw_refs:
        ref_name = item.get("ref") if isinstance(item, dict) else item
        if isinstance(ref_name, str) and ref_name.strip():
            names.append(ref_name.strip())
    return names


def _safe_audit_metadata(meta: Any) -> Dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    safe_meta: Dict[str, Any] = {k: meta[k] for k in _SAFE_AUDIT_META_KEYS if k in meta}
    refs = _extract_ref_names(meta.get("refs"))
    if refs:
        safe_meta["refs"] = refs
    return safe_meta


def _parse_allowed_images() -> List[str]:
    raw = str(getattr(config, "SANDBOX_ALLOWED_IMAGES", "") or "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _serialize_session(row: SandboxSession) -> Dict[str, Any]:
    return {
        "session_id": str(row.id),
        "task_id": row.task_id,
        "agent_id": row.agent_id,
        "driver": row.driver,
        "status": row.status,
        "repo": row.repo,
        "branch_prefix": row.branch_prefix,
        "image_ref": row.image_ref,
        "egress_mode": row.egress_mode,
        "allow_write": bool(row.allow_write),
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "expires_at": row.expires_at.isoformat() if row.expires_at else None,
        "destroyed_at": row.destroyed_at.isoformat() if row.destroyed_at else None,
    }


def _recent_sandbox_audits(db: Session, workspace_id: UUID, limit: int = 20) -> List[Dict[str, Any]]:
    rows = (
        db.query(CredentialAuditLog)
        .join(Credential, Credential.id == CredentialAuditLog.credential_id)
        .filter(
            Credential.workspace_id == workspace_id,
            or_(
                CredentialAuditLog.action.startswith("sandbox_", autoescape=True),
                CredentialAuditLog.action.startswith("git_proxy_", autoescape=True),
            ),
        )
        .order_by(CredentialAuditLog.id.desc())
        .limit(limit)
        .all()
    )
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append({
            "id": row.id,
            "action": row.action,
            "success": bool(row.success),
            "error_message": row.error_message,
            "metadata": _safe_audit_metadata(row.audit_metadata),
            "created_at": row.created_at.isoformat() if row.created_at else None,
        })
    return out


@router.get("/status", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def get_sandbox_status(
    include_inactive: bool = Query(False, description="Include recently destroyed/expired sessions"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return read-only coding sandbox runtime health, sessions, and branch-guard audit events."""
    if ctx.workspace_id is None:
        raise HTTPException(status_code=400, detail="Workspace context required.")
    caps = editions.current()
    reg_drivers = sorted(registered_sandbox_drivers())
    runner_url = (
        str(getattr(config, "SANDBOX_LOCAL_RUNNER_URL", "") or "").strip()
        or str(getattr(config, "SANDBOX_K8S_RUNNER_URL", "") or "").strip()
        or str(getattr(config, "SANDBOX_AGENTCORE_RUNTIME_ARN", "") or "").strip()
    )
    rows = SandboxManager().list_sessions(
        db,
        workspace_id=ctx.workspace_id,
        include_inactive=include_inactive,
        statuses=None if include_inactive else _PANEL_ACTIVE_STATUSES,
        limit=25,
    )
    configured_byo = (
        list_configured_byo_drivers(db, ctx.workspace_id)
        if getattr(caps, "allows_byo_sandboxes", False)
        else []
    )
    return {
        "allows_coding_sandboxes": bool(caps.allows_coding_sandboxes),
        "allows_byo_sandboxes": bool(getattr(caps, "allows_byo_sandboxes", False)),
        "edition": editions.current_name(),
        "allowed_drivers": sorted(caps.allowed_sandbox_drivers),
        "allowed_byo_drivers": sorted(getattr(caps, "allowed_byo_sandbox_drivers", frozenset())),
        "configured_byo_drivers": configured_byo,
        "registered_drivers": reg_drivers,
        "default_driver": str(getattr(config, "SANDBOX_DEFAULT_DRIVER", "") or ""),
        "allowed_images": _parse_allowed_images(),
        "max_ttl_seconds": int(getattr(config, "SANDBOX_MAX_TTL_SECONDS", 3600) or 3600),
        "max_concurrent_per_workspace": int(getattr(config, "SANDBOX_MAX_CONCURRENT_PER_WORKSPACE", 3) or 3),
        "policy_plane_mode": str(getattr(config, "POLICY_PLANE_MODE", "off") or "off"),
        "git_proxy_configured": bool(str(getattr(config, "GIT_PROXY_BASE_URL", "") or "").strip()),
        "runner_configured": bool(runner_url or configured_byo),
        "sessions": [_serialize_session(r) for r in rows],
        "recent_audits": _recent_sandbox_audits(db, ctx.workspace_id, limit=20),
    }


@router.delete("/{session_id}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
@records("sandbox:destroyed", "sandbox", id="session_id", attempts=True)
async def destroy_sandbox_session(
    session_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Immediately destroy an active workspace sandbox session and revoke its Git Proxy grants."""
    if ctx.workspace_id is None:
        raise HTTPException(status_code=400, detail="Workspace context required.")
    try:
        sid = UUID(str(session_id))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid sandbox session_id.") from exc
    destroyed = await SandboxManager().destroy_session(
        db, workspace_id=ctx.workspace_id, session_id=session_id,
    )
    if not destroyed:
        ws_uuid = ctx.workspace_id if isinstance(ctx.workspace_id, UUID) else UUID(str(ctx.workspace_id))
        row = (
            db.query(SandboxSession)
            .filter(SandboxSession.id == sid, SandboxSession.workspace_id == ws_uuid)
            .first()
        )
        if row is not None and row.status == STATUS_FAILED:
            raise HTTPException(
                status_code=502,
                detail="Destroy failed; Git Proxy grants were revoked and teardown will be retried.",
            )
        raise HTTPException(status_code=404, detail="Sandbox session not found or already inactive.")
    return {"destroyed": True, "session_id": session_id}
