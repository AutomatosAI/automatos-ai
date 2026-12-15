"""PRD-308 §5.3 (D4): authenticated SSE stream endpoint for live telemetry dashboards.

``GET /api/dashboards/{dashboard_id}/stream``:
* Gated by ``DASHBOARDS_ENABLED`` + ``DASHBOARD_TELEMETRY_ENABLED`` (404 when off).
* Enforces ``NO_KEY`` (refuses server keys) and ``members:read`` + dashboard ``audience``
  (404 on foreign or manager-only dashboards for non-managers).
* Uses short-lived DB sessions off the event loop (NEVER holds ``get_db`` open for the stream).
* Re-checks membership and ``audience`` every 60s; on revocation emits ``event: revoked``
  and terminates cleanly.
* Supports ``Last-Event-ID`` header replay and 20s ``: keepalive`` heartbeats with Redis lease refresh.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncGenerator, Callable, Optional, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from api.dashboard_datasources import MEMBERS, telemetry_enabled
from api.dashboards_common import caller_of
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal
from core.workspaces.models import WorkspaceMember
from services.dashboards.access import opened_dashboard
from services.dashboards.telemetry.stream_hub import (
    DashboardStreamHub,
    StreamCapacityExceeded,
    _Subscriber,
    get_dashboard_stream_hub,
)
from services.module_host.module_pages import NOT_FOUND, PageCaller, PageProblem

HEARTBEAT_SECONDS = 20.0
RECHECK_INTERVAL_SECONDS = 60.0

router = APIRouter(
    prefix="/api/dashboards",
    tags=["dashboards"],
    dependencies=[Depends(telemetry_enabled)],
)


def _fresh_caller(db, ctx: RequestContext) -> PageCaller:
    """Resolve current DB membership role on multi-person installs so revocations take effect live."""
    caller = caller_of(db, ctx)
    if not editions.current().multi_person or caller.user_id is None:
        return caller
    member = (
        db.query(WorkspaceMember.role)
        .filter(
            WorkspaceMember.workspace_id == caller.workspace_id,
            WorkspaceMember.user_id == caller.user_id,
        )
        .first()
    )
    if member is None:
        raise PageProblem(NOT_FOUND, "Workspace membership revoked.")
    return PageCaller(workspace_id=caller.workspace_id, user_id=caller.user_id, role=str(member[0]))


def _check_viewer_access_sync(ctx: RequestContext, dashboard_id: str) -> Tuple[str, str, str]:
    """Verify workspace membership, role, and dashboard audience in a short-lived DB session."""
    db = SessionLocal()
    try:
        caller = _fresh_caller(db, ctx)
        dashboard = opened_dashboard(db, caller, dashboard_id)
        user_key = str(caller.user_id) if caller.user_id is not None else str(ctx.clerk_user_id or "anon")
        return str(dashboard.workspace_id), str(dashboard.id), user_key
    finally:
        db.close()


def _parse_last_event_id(raw: Optional[str]) -> Optional[int]:
    if not raw or not str(raw).strip().isdigit():
        return None
    return int(str(raw).strip())


def _revoked_sse_frame() -> str:
    body = json.dumps({"reason": "access_revoked"}, separators=(",", ":"))
    return f"event: revoked\ndata: {body}\n\n"


async def dashboard_sse_generator(
    *,
    request: Request,
    ctx: RequestContext,
    workspace_id: str,
    dashboard_id: str,
    sub: _Subscriber,
    hub: DashboardStreamHub,
    access_checker: Callable[[RequestContext, str], Tuple[str, str, str]] = _check_viewer_access_sync,
    heartbeat_seconds: float = HEARTBEAT_SECONDS,
    recheck_seconds: float = RECHECK_INTERVAL_SECONDS,
) -> AsyncGenerator[str, None]:
    """Stream A2UI 1.0 ``updateDataModel`` SSE frames with periodic revocation checks."""
    hub.refresh_viewer_lease(workspace_id, dashboard_id)
    last_recheck = time.monotonic()
    try:
        yield ": connected\n\n"
        while True:
            if await request.is_disconnected():
                break
            now_mono = time.monotonic()
            if now_mono - last_recheck >= recheck_seconds:
                try:
                    await asyncio.to_thread(access_checker, ctx, dashboard_id)
                except (PageProblem, HTTPException):
                    yield _revoked_sse_frame()
                    break
                last_recheck = now_mono
            wait_for = min(heartbeat_seconds, max(0.05, recheck_seconds - (time.monotonic() - last_recheck)))
            try:
                frame = await asyncio.wait_for(sub.queue.get(), timeout=wait_for)
                yield frame.to_sse()
            except asyncio.TimeoutError:
                hub.refresh_viewer_lease(workspace_id, dashboard_id)
                yield ": keepalive\n\n"
    finally:
        hub.unsubscribe(sub)


@router.get("/{dashboard_id}/stream", dependencies=MEMBERS)
async def stream_dashboard_telemetry(
    dashboard_id: str,
    request: Request,
    last_event_id: Optional[str] = Header(None, alias="Last-Event-ID"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> StreamingResponse:
    """Stream live A2UI 1.0 ``updateDataModel`` frames for a dashboard over authenticated SSE."""
    try:
        ws_id, dash_id, user_key = await asyncio.to_thread(_check_viewer_access_sync, ctx, dashboard_id)
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None

    hub = get_dashboard_stream_hub()
    parsed_id = _parse_last_event_id(last_event_id)
    try:
        sub = hub.subscribe(ws_id, dash_id, user_key, last_event_id=parsed_id)
    except StreamCapacityExceeded as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from None

    gen = dashboard_sse_generator(
        request=request,
        ctx=ctx,
        workspace_id=ws_id,
        dashboard_id=dash_id,
        sub=sub,
        hub=hub,
    )
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
