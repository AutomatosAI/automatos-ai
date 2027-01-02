"""PRD-328 Wave 1: ATIF v2.0 Trajectory Export REST API.

Aligned routes (exact existing prefixes & RBAC per PRD-328 D5):
  - ``GET /api/missions/{mission_id}/trajectory.atif.jsonl``       (missions:read)
  - ``GET /api/workflow-runs/{run_id}/trajectory.atif.jsonl``      (playbooks:read)
  - ``GET /api/v1/pdlc/changes/{run_id}/trajectory.atif.jsonl``    (playbooks:read)

Security rules (PRD-328 D3 / D5):
  - Cross-workspace or missing IDs return ``404`` (no existence oracle).
  - Secret scrubbing is ALWAYS ON and non-disableable.
  - ``redact_pii`` defaults to ``true``. Passing ``redact_pii=false`` strictly
    refuses server keys (``sdk_key`` / ``api_key`` -> ``403``), requires
    ``workspace:manage`` (``403`` otherwise), and writes an immutable
    ``core.workspaces.audit.AuditLog`` record
    (``action="trajectory.exported_unredacted_pii"``) once the resource is found.
"""
from __future__ import annotations

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.workspaces.audit import AuditLog
from services.trajectories.exporter import (
    ExportedTrajectory,
    export_mission_trajectory,
    export_pdlc_change_trajectory,
    export_workflow_run_trajectory,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["trajectories"])

MISSION_READER = Depends(require_workspace_permission("missions:read"))
PLAYBOOK_READER = Depends(require_workspace_permission("playbooks:read"))

_SERVER_KEY_AUTH_TYPES = frozenset({"sdk_key", "api_key"})


def _check_pii_export_permission(db: Session, ctx: RequestContext, *, redact_pii: bool) -> None:
    if redact_pii:
        return
    if getattr(ctx, "auth_type", None) in _SERVER_KEY_AUTH_TYPES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Server keys cannot export unredacted PII trajectories; omit redact_pii=false.",
        )
    if not workspace_permission_granted(db, ctx, "workspace:manage"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied: workspace:manage is required to export with redact_pii=false.",
        )


def _record_unredacted_pii_audit(
    db: Session,
    ctx: RequestContext,
    request: Request,
    *,
    source_kind: str,
    source_id: UUID,
    trajectory_sha256: str,
) -> None:
    user_pk = None
    try:
        user_pk = resolve_user_pk(db, ctx)
    except (AttributeError, LookupError, TypeError, ValueError):
        user_pk = None
    db.add(
        AuditLog(
            workspace_id=ctx.workspace_id,
            user_id=user_pk,
            actor_type="user" if user_pk is not None else "system",
            action="trajectory.exported_unredacted_pii",
            resource_type=source_kind,
            resource_id=str(source_id),
            details={
                "source_kind": source_kind,
                "source_id": str(source_id),
                "auth_type": getattr(ctx, "auth_type", "unknown"),
                "redact_pii": False,
                "trajectory_sha256": trajectory_sha256,
            },
            ip_address=(request.client.host if request.client else None),
            user_agent=(request.headers.get("user-agent") or "")[:500] or None,
        )
    )
    try:
        db.commit()
    except Exception:  # noqa: BLE001 — rollback before re-raising so session stays clean
        db.rollback()
        raise


def _atif_response(exported: ExportedTrajectory, filename: str) -> Response:
    return Response(
        content=exported.jsonl,
        media_type="application/x-ndjson",
        headers={
            "X-ATIF-Schema-Version": "ATIF-v2.0",
            "X-ATIF-SHA256": exported.sha256,
            "X-ATIF-PII-Redacted": "true" if exported.pii_redacted else "false",
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


@router.get("/api/missions/{mission_id}/trajectory.atif.jsonl", dependencies=[MISSION_READER])
def get_mission_trajectory(
    request: Request,
    mission_id: UUID,
    redact_pii: bool = Query(default=True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    """Export one Mission as a redacted ATIF v2.0 JSONL trajectory."""
    _check_pii_export_permission(db, ctx, redact_pii=redact_pii)
    exported = export_mission_trajectory(db, ctx.workspace_id, mission_id, redact_pii=redact_pii)
    if exported is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Mission not found")
    if not redact_pii:
        _record_unredacted_pii_audit(
            db, ctx, request, source_kind="mission", source_id=mission_id, trajectory_sha256=exported.sha256
        )
    return _atif_response(exported, f"mission-{mission_id}.atif.jsonl")


@router.get("/api/workflow-runs/{run_id}/trajectory.atif.jsonl", dependencies=[PLAYBOOK_READER])
def get_workflow_run_trajectory(
    request: Request,
    run_id: UUID,
    redact_pii: bool = Query(default=True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    """Export one Workflow run as a redacted ATIF v2.0 JSONL trajectory."""
    _check_pii_export_permission(db, ctx, redact_pii=redact_pii)
    exported = export_workflow_run_trajectory(db, ctx.workspace_id, run_id, redact_pii=redact_pii)
    if exported is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workflow run not found")
    if not redact_pii:
        _record_unredacted_pii_audit(
            db, ctx, request, source_kind="workflow", source_id=run_id, trajectory_sha256=exported.sha256
        )
    return _atif_response(exported, f"workflow-run-{run_id}.atif.jsonl")


@router.get("/api/v1/pdlc/changes/{run_id}/trajectory.atif.jsonl", dependencies=[PLAYBOOK_READER])
def get_pdlc_change_trajectory(
    request: Request,
    run_id: UUID,
    redact_pii: bool = Query(default=True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    """Export one PDLC Change Proof run (with scorecard extension) as ATIF v2.0 JSONL."""
    _check_pii_export_permission(db, ctx, redact_pii=redact_pii)
    exported = export_pdlc_change_trajectory(db, ctx.workspace_id, run_id, redact_pii=redact_pii)
    if exported is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDLC change run not found")
    if not redact_pii:
        _record_unredacted_pii_audit(
            db, ctx, request, source_kind="pdlc_change", source_id=run_id, trajectory_sha256=exported.sha256
        )
    return _atif_response(exported, f"pdlc-change-{run_id}.atif.jsonl")
