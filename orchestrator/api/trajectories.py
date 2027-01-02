"""PRD-328 Wave 1 & Wave 2: ATIF v2.0 Trajectory Export, Import & Management REST API."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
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
from services.trajectories.importer import (
    InvalidTrajectoryError,
    MAX_IMPORT_DECOMPRESSED_BYTES,
    PayloadTooLargeError,
    import_trajectory_payload,
)
from services.trajectories.analytics import compute_workspace_trajectory_analytics
from services.trajectories.harness_bridge import extract_compound_learnings_from_trajectory
from services.trajectories.repository import (
    TrajectoryTooLargeWithoutStorageError,
    delete_trajectory_record,
    get_trajectory_record,
    list_trajectories,
    read_trajectory_jsonl,
    serialize_trajectory_summary,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["trajectories"])

MISSION_READER = Depends(require_workspace_permission("missions:read"))
PLAYBOOK_READER = Depends(require_workspace_permission("playbooks:read"))
PLAYBOOK_WRITER = Depends(require_workspace_permission("playbooks:write"))
WORKSPACE_MANAGER = Depends(require_workspace_permission("workspace:manage"))

_SERVER_KEY_AUTH_TYPES = frozenset({"sdk_key", "api_key"})


def _refuse_server_key(ctx: RequestContext = Depends(get_request_context_hybrid)) -> RequestContext:
    if getattr(ctx, "auth_type", None) in _SERVER_KEY_AUTH_TYPES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Server keys are not permitted for this operation.",
        )
    return ctx


NO_KEY = Depends(_refuse_server_key)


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


def _record_trajectory_audit(
    db: Session,
    ctx: RequestContext,
    request: Request,
    *,
    action: str,
    resource_id: str,
    details: Dict[str, Any],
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
            action=action,
            resource_type="trajectory",
            resource_id=resource_id,
            details=details,
            ip_address=(request.client.host if request.client else None),
            user_agent=(request.headers.get("user-agent") or "")[:500] or None,
        )
    )
    try:
        db.commit()
    except Exception:  # noqa: BLE001 — keep session clean on audit commit error
        db.rollback()
        raise


def _atif_response(jsonl: str, sha256: str, pii_redacted: bool, filename: str) -> Response:
    return Response(
        content=jsonl,
        media_type="application/x-ndjson",
        headers={
            "X-ATIF-Schema-Version": "ATIF-v2.0",
            "X-ATIF-SHA256": sha256,
            "X-ATIF-PII-Redacted": "true" if pii_redacted else "false",
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


def _export_response(exported: ExportedTrajectory, filename: str) -> Response:
    return _atif_response(exported.jsonl, exported.sha256, exported.pii_redacted, filename)


def _actor_subject_id(db: Session, ctx: RequestContext) -> Optional[str]:
    try:
        pk = resolve_user_pk(db, ctx)
        if pk is not None:
            return str(pk)
    except (AttributeError, LookupError, TypeError, ValueError):
        pass
    raw_id = getattr(getattr(ctx, "user", None), "id", None)
    return str(raw_id).strip()[:128] if raw_id else None


async def _read_bounded_body(request: Request) -> bytes:
    chunks: List[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_IMPORT_DECOMPRESSED_BYTES:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Import payload exceeds 10 MiB cap.")
        chunks.append(chunk)
    return b"".join(chunks)


@router.get("/api/missions/{mission_id}/trajectory.atif.jsonl", dependencies=[MISSION_READER])
def get_mission_trajectory(
    request: Request,
    mission_id: UUID,
    redact_pii: bool = Query(default=True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    _check_pii_export_permission(db, ctx, redact_pii=redact_pii)
    exported = export_mission_trajectory(db, ctx.workspace_id, mission_id, redact_pii=redact_pii)
    if exported is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Mission not found")
    if not redact_pii:
        _record_unredacted_pii_audit(db, ctx, request, source_kind="mission", source_id=mission_id, trajectory_sha256=exported.sha256)
    return _export_response(exported, f"mission-{mission_id}.atif.jsonl")


@router.get("/api/workflow-runs/{run_id}/trajectory.atif.jsonl", dependencies=[PLAYBOOK_READER])
def get_workflow_run_trajectory(
    request: Request,
    run_id: UUID,
    redact_pii: bool = Query(default=True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    _check_pii_export_permission(db, ctx, redact_pii=redact_pii)
    exported = export_workflow_run_trajectory(db, ctx.workspace_id, run_id, redact_pii=redact_pii)
    if exported is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workflow run not found")
    if not redact_pii:
        _record_unredacted_pii_audit(db, ctx, request, source_kind="workflow", source_id=run_id, trajectory_sha256=exported.sha256)
    return _export_response(exported, f"workflow-run-{run_id}.atif.jsonl")


@router.get("/api/v1/pdlc/changes/{run_id}/trajectory.atif.jsonl", dependencies=[PLAYBOOK_READER])
def get_pdlc_change_trajectory(
    request: Request,
    run_id: UUID,
    redact_pii: bool = Query(default=True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    _check_pii_export_permission(db, ctx, redact_pii=redact_pii)
    exported = export_pdlc_change_trajectory(db, ctx.workspace_id, run_id, redact_pii=redact_pii)
    if exported is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDLC change run not found")
    if not redact_pii:
        _record_unredacted_pii_audit(db, ctx, request, source_kind="pdlc_change", source_id=run_id, trajectory_sha256=exported.sha256)
    return _export_response(exported, f"pdlc-change-{run_id}.atif.jsonl")


@router.post("/api/v1/trajectories/import", status_code=status.HTTP_201_CREATED, dependencies=[PLAYBOOK_WRITER])
async def import_trajectory(
    request: Request,
    format: Optional[str] = Query(default=None, alias="format"),
    title: Optional[str] = Query(default=None),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Import an external CLI / OTel / ATIF v2.0 transcript into the workspace."""
    raw_bytes = await _read_bounded_body(request)
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Empty trajectory payload.")
    try:
        row = import_trajectory_payload(
            db,
            ctx.workspace_id,
            raw_bytes,
            format_hint=format,
            content_encoding=request.headers.get("content-encoding", ""),
            title=title,
            created_by=_actor_subject_id(db, ctx),
        )
    except (PayloadTooLargeError, TrajectoryTooLargeWithoutStorageError) as exc:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)) from exc
    except InvalidTrajectoryError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    _record_trajectory_audit(
        db, ctx, request, action="trajectory:imported", resource_id=str(row.id),
        details={"source_runtime": row.source_runtime, "status": row.status},
    )
    return serialize_trajectory_summary(row)


@router.get("/api/v1/trajectories", dependencies=[PLAYBOOK_READER])
def list_workspace_trajectories(
    source_kind: Optional[str] = Query(default=None),
    source_runtime: Optional[str] = Query(default=None),
    trajectory_status: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    rows = list_trajectories(
        db,
        ctx.workspace_id,
        source_kind=source_kind,
        source_runtime=source_runtime,
        status=trajectory_status,
        limit=limit,
        offset=offset,
    )
    return {"items": [serialize_trajectory_summary(r) for r in rows], "count": len(rows)}


@router.get("/api/v1/trajectories/analytics", dependencies=[PLAYBOOK_READER])
def get_workspace_trajectory_analytics(
    source_runtime: Optional[str] = Query(default=None),
    source_kind: Optional[str] = Query(default=None),
    days: Optional[int] = Query(default=None, ge=1, le=365),
    limit: int = Query(default=100, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Cross-runtime DuckDB (or pure-Python :lite fallback) trajectory analytics."""
    return compute_workspace_trajectory_analytics(
        db,
        ctx.workspace_id,
        source_runtime=source_runtime,
        source_kind=source_kind,
        days=days,
        limit=limit,
    )


@router.get("/api/v1/trajectories/{trajectory_id}", dependencies=[PLAYBOOK_READER])
def get_workspace_trajectory(
    trajectory_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    row = get_trajectory_record(db, ctx.workspace_id, trajectory_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Trajectory not found")
    return serialize_trajectory_summary(row)


@router.get("/api/v1/trajectories/{trajectory_id}/download", dependencies=[PLAYBOOK_READER])
def download_workspace_trajectory(
    trajectory_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    row = get_trajectory_record(db, ctx.workspace_id, trajectory_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Trajectory not found")
    jsonl = read_trajectory_jsonl(row)
    if jsonl is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Trajectory payload unavailable")
    return _atif_response(jsonl, row.trajectory_sha256, bool(row.pii_redacted), f"trajectory-{trajectory_id}.atif.jsonl")


@router.delete("/api/v1/trajectories/{trajectory_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[NO_KEY, WORKSPACE_MANAGER])
def delete_workspace_trajectory(
    request: Request,
    trajectory_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    deleted = delete_trajectory_record(db, ctx.workspace_id, trajectory_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Trajectory not found")
    _record_trajectory_audit(
        db, ctx, request, action="trajectory:deleted", resource_id=str(trajectory_id), details={},
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)

@router.post("/api/v1/trajectories/{trajectory_id}/extract-learnings", dependencies=[PLAYBOOK_WRITER])
def extract_trajectory_learnings(
    request: Request,
    trajectory_id: UUID,
    persist: bool = Query(default=True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Diagnose recurring failures/crashes and feed candidates through PRD-325 Stage B1."""
    row = get_trajectory_record(db, ctx.workspace_id, trajectory_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Trajectory not found")
    result = extract_compound_learnings_from_trajectory(db, ctx.workspace_id, row, persist=persist)
    _record_trajectory_audit(
        db, ctx, request, action="trajectory:learnings_extracted", resource_id=str(trajectory_id),
        details={"proposals": len(result["proposals"]), "persisted": len(result["persisted_learning_ids"])},
    )
    return result
