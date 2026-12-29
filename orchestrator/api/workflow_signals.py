"""PRD-324 Wave 3 (US-302): mid-flow workflow signal endpoints and signed callback ingress.

Literal admin routes (``/endpoints``, ``/waiters``, ``/send``) are registered BEFORE
``/{endpoint_id}`` so FastAPI never shadows them.
"""
from __future__ import annotations

from typing import Any, Dict, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from api.public_rate_limit import per_ip_limit
from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.workspaces.audit import AuditService
from services.workflow_engine import signals

ROUTE = "/api/workflow-signals"
MAX_BYTES = 1_000_000
router = APIRouter(prefix=ROUTE, tags=["workflows"])

MANAGE = Depends(require_workspace_permission("workspace:manage"))


class CreateEndpointBody(BaseModel):
    event_type: str = Field(..., min_length=1, max_length=255)
    signature_profile: Optional[str] = Field(None, max_length=32)
    secret: Optional[str] = Field(None, max_length=1024)
    correlation_key_path: Optional[str] = Field(None, max_length=255)
    correlation_key_header: Optional[str] = Field(None, max_length=128)


class SendSignalBody(BaseModel):
    event_type: str = Field(..., min_length=1, max_length=255)
    correlation_key: str = Field(..., min_length=1, max_length=200)
    payload: Optional[Dict[str, Any]] = None
    source: Optional[str] = Field("webhook_signal", max_length=32)


@router.post("/endpoints", status_code=201, dependencies=[MANAGE])
def create_signal_endpoint(
    body: CreateEndpointBody,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Admin provisions a signed inbound callback endpoint for custom ``wait_for_signal`` senders."""
    try:
        row, shown_once = signals.create_endpoint(
            db,
            ctx.workspace_id,
            event_type=body.event_type,
            created_by=person,
            signature_profile=body.signature_profile,
            secret=body.secret,
            correlation_key_path=body.correlation_key_path,
            correlation_key_header=body.correlation_key_header,
        )
        db.commit()
    except signals.SignalForbiddenInEdition as problem:
        raise HTTPException(status_code=403, detail=str(problem)) from problem
    except (signals.InvalidSignalInput, ValueError) as problem:
        raise HTTPException(status_code=422, detail=str(problem)) from problem
    return {
        "id": str(row.id),
        "event_type": row.event_type,
        "signature_profile": row.signature_profile,
        "address": f"{ROUTE}/{row.id}",
        "secret": shown_once,
        "secret_configured": bool(row.secret_encrypted),
    }


@router.get("/waiters", dependencies=[MANAGE])
def list_signal_waiters(
    run_id: Optional[UUID] = Query(None),
    event_type: Optional[str] = Query(None, max_length=255),
    status: Optional[str] = Query(None, max_length=24),
    _person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List mid-flow ``wait_for_signal`` waiters scoped to the current workspace."""
    waiters = signals.list_waiters(db, ctx.workspace_id, run_id=run_id, event_type=event_type, status=status)
    return {"waiters": waiters}


@router.post("/send", dependencies=[MANAGE])
def send_manual_signal(
    body: SendSignalBody,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Admin manual signal dispatch for CLI/ops testing (audited via PRD-313)."""
    src = (body.source or "webhook_signal").strip()
    if src not in signals.SIGNAL_SOURCES:
        raise HTTPException(status_code=422, detail=f"source must be one of {', '.join(signals.SIGNAL_SOURCES)}.")
    try:
        result = signals.dispatch_signal(
            db,
            workspace_id=ctx.workspace_id,
            event_type=body.event_type,
            correlation_key=body.correlation_key,
            payload=body.payload or {},
            source=src,
            on_buffer_full="raise",
        )
        AuditService(db).add(
            ctx.workspace_id,
            person,
            "workflow_signal:sent_manual",
            resource_type="workflow_signal",
            resource_name=body.event_type,
            details={"event_type": body.event_type, "matched": result["matched"], "buffered": result["buffered"]},
        )
        db.commit()
    except signals.BufferFull as problem:
        raise HTTPException(status_code=429, detail=str(problem)) from problem
    except (signals.InvalidSignalInput, ValueError) as problem:
        raise HTTPException(status_code=422, detail=str(problem)) from problem
    return {
        "ok": True,
        "matched": result["matched"],
        "buffered": result["buffered"],
        "run_id": result["run_id"],
        "step_id": result["step_id"],
    }


@router.post("/{endpoint_id}", status_code=202, dependencies=[Depends(per_ip_limit("workflow-signals", "workflow signals"))])
async def receive_signal_callback(
    endpoint_id: UUID,
    request: Request,
    db: Session = Depends(get_db),
):
    """Unauthenticated inbound signed callback endpoint (1 MB cap, uniform 401, Enterprise 403)."""
    body = await request.body()
    if len(body) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The body is too large.")
    result = await run_in_threadpool(_receive_callback, db, endpoint_id, body, dict(request.headers))
    out: Dict[str, Any] = {"accepted": True, "matched": result["matched"], "buffered": result["buffered"]}
    if result.get("duplicate"):
        out["duplicate"] = True
    return out


def _receive_callback(db: Session, endpoint_id: UUID, body: bytes, headers: Dict[str, str]) -> Dict[str, Any]:
    try:
        return signals.receive_endpoint_signal(db, endpoint_id, body, headers)
    except signals.SignalNotSigned as problem:
        raise HTTPException(status_code=401, detail=str(problem)) from problem
    except signals.SignalForbiddenInEdition as problem:
        raise HTTPException(status_code=403, detail=str(problem)) from problem
    except signals.BufferFull as problem:
        raise HTTPException(status_code=429, detail=str(problem)) from problem
    except (signals.InvalidSignalInput, ValueError) as problem:
        raise HTTPException(status_code=422, detail=str(problem)) from problem
