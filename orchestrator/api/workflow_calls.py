"""PRD-320 US-403: a signed call from another system starts a run of the workflow that waits for it.

No session: the call is signed with the secret that was shown when a person turned it on (``services/workflow_engine/calls_in.py``)."""
from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from api.public_rate_limit import per_ip_limit
from api.workflow_errors import said_plainly
from core.database.database import get_db
from services.workflow_engine import calls_in

ROUTE = "/api/workflow-calls"
MAX_BYTES = 1_000_000
router = APIRouter(prefix=ROUTE, tags=["workflows"])


@router.post("/{start_id}", status_code=202, dependencies=[Depends(per_ip_limit("workflow-calls", "workflow calls"))])
async def start_a_run_from_outside(
    start_id: UUID, request: Request, response: Response, webhook_id: str = Header(""), webhook_timestamp: str = Header(""),
    webhook_signature: str = Header(""), db: Session = Depends(get_db),
):
    """202 with the run that it started, or 200 with the run that the same call started before."""
    body = await request.body()
    if len(body) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The body is too large.")
    call = calls_in.Call(webhook_id, webhook_timestamp, webhook_signature, body, headers=dict(request.headers))
    run, is_new = await run_in_threadpool(_receive, db, start_id, call)
    response.status_code = 202 if is_new else 200
    return {"run": run, "started": is_new}


def _receive(db: Session, start_id: UUID, call: calls_in.Call) -> tuple[str, bool]:
    try:
        with said_plainly():
            run, is_new = calls_in.receive(db, start_id, call)
            db.commit()
    except calls_in.TooManyCalls as problem:
        raise HTTPException(status_code=429, detail=str(problem), headers={"Retry-After": str(problem.retry_after)}) from problem
    return str(run.id), is_new
