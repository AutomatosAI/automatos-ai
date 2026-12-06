"""Admin routes for staged credential key rotation (PRD-281 / PRD-295 S0.2).

- ``POST /api/admin/credentials/rotate/reencrypt``: enqueue durable ``credentials.reencrypt`` job
- ``POST /api/admin/credentials/rotate/report``: enqueue durable ``credentials.key_report`` job
- ``GET  /api/admin/credentials/rotate/status``: non-sensitive key metadata + latest job status

All routes require a platform admin (``caller_is_admin``). Both mutating routes additionally require
a recent step-up check (``require_step_up``). No route ever accepts or returns key material.
Plain ``def`` handlers over the synchronous session (AGENTS.md).
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.roles import caller_is_admin
from core.auth.step_up import require_step_up
from core.credentials.encryption import get_encryption_service
from core.credentials.rotation import (
    REENCRYPT_JOB_KIND,
    REPORT_JOB_KIND,
    last_rotation_reports,
)
from core.database.database import get_db
from core.jobs import enqueue
from core.models.jobs import Job
from services import admin_audit

router = APIRouter(prefix="/api/admin/credentials/rotate", tags=["Admin Credentials"])

FORBIDDEN = 403
ADMIN_REQUIRED = "Only a platform admin can manage credential key rotation."
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
AUDIT_RESOURCE = "credential_encryption_key"


def _require_admin(ctx: RequestContext) -> None:
    user = getattr(ctx, "user", None)
    if user is None or not caller_is_admin(user):
        raise HTTPException(status_code=FORBIDDEN, detail=ADMIN_REQUIRED)


def _latest_job_summary(db: Session, kind: str) -> Dict[str, Any] | None:
    row = (
        db.query(Job)
        .filter(Job.kind == kind)
        .order_by(Job.created_at.desc())
        .first()
    )
    if row is None:
        return None
    return {
        "job_id": str(row.id),
        "kind": row.kind,
        "status": row.status,
        "attempts": row.attempts,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
    }


@router.post("/reencrypt", dependencies=[Depends(STEP_UP)])
def start_reencrypt(
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Enqueue a durable credential re-encryption job under the current primary key."""
    _require_admin(ctx)
    actor_id = str(getattr(ctx.user, "user_id", "") or getattr(ctx.user, "id", "") or "")
    job_id = enqueue(db, REENCRYPT_JOB_KIND, {"requested_by": actor_id}, workspace_id=None)
    db.commit()
    admin_audit.record_after(
        db,
        ctx,
        request,
        action="credentials:key_reencrypt_started",
        resource_type=AUDIT_RESOURCE,
        details={"job_id": str(job_id)},
    )
    return {"queued": True, "job_id": str(job_id), "kind": REENCRYPT_JOB_KIND}


@router.post("/report", dependencies=[Depends(STEP_UP)])
def start_key_report(
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Enqueue a read-only credential key-usage report job."""
    _require_admin(ctx)
    actor_id = str(getattr(ctx.user, "user_id", "") or getattr(ctx.user, "id", "") or "")
    job_id = enqueue(db, REPORT_JOB_KIND, {"requested_by": actor_id}, workspace_id=None)
    db.commit()
    admin_audit.record_after(
        db,
        ctx,
        request,
        action="credentials:key_report_started",
        resource_type=AUDIT_RESOURCE,
        details={"job_id": str(job_id)},
    )
    return {"queued": True, "job_id": str(job_id), "kind": REPORT_JOB_KIND}


@router.get("/status")
def get_rotation_status(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return non-sensitive key metadata, latest job states, and latest reports."""
    _require_admin(ctx)
    return {
        "key_info": get_encryption_service().get_key_info(),
        "jobs": {
            "reencrypt": _latest_job_summary(db, REENCRYPT_JOB_KIND),
            "report": _latest_job_summary(db, REPORT_JOB_KIND),
        },
        "reports": last_rotation_reports(),
    }


__all__ = ["router"]
