"""PRD-308 §5.3 (D4): authenticated SSE stream endpoint for live telemetry dashboards.

``GET /api/dashboards/{dashboard_id}/stream``:
* Gated by ``DASHBOARDS_ENABLED`` + ``DASHBOARD_TELEMETRY_ENABLED`` (404 when off).
* Enforces ``NO_KEY`` (refuses server keys) and ``members:read`` + dashboard ``audience``
  (404 on foreign or manager-only dashboards for non-managers).
* Uses short-lived DB sessions off the event loop (NEVER holds ``get_db`` open for the stream).
* 503 with a plain sentence where live streaming is refused (several workers and no Redis:
  ``stream_hub.live_push_refused``), rather than a stream that would carry only this worker's frames; the page
  then reads its figures on its timer.
* Re-checks active workspace status, active membership, role, and ``audience`` every 60s; on
  revocation emits ``event: revoked`` and terminates cleanly.
* Refreshes Redis viewer leases on a monotonic timer off the event loop so active streams never
  expire their lease even when frames arrive faster than the heartbeat interval.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncGenerator, Callable, Optional, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from api.dashboard_datasources import MEMBERS, telemetry_enabled
from api.dashboards_common import caller_of
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.workspaces import Workspace
from services.dashboards.access import opened_dashboard
from services.dashboards.telemetry.stream_hub import (
    DashboardStreamHub,
    StreamCapacityExceeded,
    _Subscriber,
    get_dashboard_stream_hub,
    live_push_refused,
    live_push_refused_sentence,
)
from services.module_host.module_pages import NOT_FOUND, PageCaller, PageProblem

HEARTBEAT_SECONDS = 20.0
RECHECK_INTERVAL_SECONDS = 60.0
RETRY_AFTER_429_SECONDS = "5"

router = APIRouter(
    prefix="/api/dashboards",
    tags=["dashboards"],
    dependencies=[Depends(telemetry_enabled)],
)


def _user_key_of(caller: PageCaller, ctx: RequestContext) -> str:
    """Stable per-user rate-limit key even on local installs where ``caller.user_id`` is None."""
    if caller.user_id is not None:
        return str(caller.user_id)
    user = getattr(ctx, "user", None)
    return str(getattr(user, "clerk_user_id", None) or getattr(user, "id", None) or "anon")


def _check_viewer_access_sync(ctx: RequestContext, dashboard_id: str) -> Tuple[str, str, str]:
    """Verify active workspace, fresh active membership role, and dashboard audience in a short-lived DB session."""
    db = SessionLocal()
    try:
        caller = caller_of(db, ctx)
        if caller.role is None:
            raise PageProblem(NOT_FOUND, "Workspace membership revoked.")
        ws_active = (
            db.query(Workspace.id)
            .filter(
                Workspace.id == caller.workspace_id,
                Workspace.paused_at.is_(None),
                Workspace.deleted_at.is_(None),
            )
            .first()
        )
        if ws_active is None:
            raise PageProblem(NOT_FOUND, "Workspace is not active.")
        dashboard = opened_dashboard(db, caller, dashboard_id)
        return str(dashboard.workspace_id), str(dashboard.id), _user_key_of(caller, ctx)
    finally:
        db.close()


def _parse_last_event_id(raw: Optional[str]) -> Optional[int]:
    if not raw or not str(raw).strip().isdigit():
        return None
    return int(str(raw).strip())


def _revoked_sse_frame() -> str:
    body = json.dumps({"reason": "access_revoked"}, separators=(",", ":"))
    return f"event: revoked\ndata: {body}\n\n"


async def _should_revoke(
    access_checker: Callable[[RequestContext, str], Tuple[str, str, str]],
    ctx: RequestContext,
    dashboard_id: str,
) -> bool:
    try:
        await asyncio.to_thread(access_checker, ctx, dashboard_id)
    except (PageProblem, HTTPException):
        return True
    return False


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
    """Stream A2UI 1.0 ``updateDataModel`` SSE frames with periodic revocation checks and lease renewal."""
    lease_interval = min(15.0, max(1.0, hub.grace_seconds() / 2.0))
    await hub.refresh_viewer_lease_async(workspace_id, dashboard_id)
    last_lease = time.monotonic()
    last_recheck = last_lease
    try:
        yield ": connected\n\n"
        while True:
            if await request.is_disconnected():
                break
            now_mono = time.monotonic()
            if now_mono - last_lease >= lease_interval:
                await hub.refresh_viewer_lease_async(workspace_id, dashboard_id)
                last_lease = now_mono
            if now_mono - last_recheck >= recheck_seconds:
                if await _should_revoke(access_checker, ctx, dashboard_id):
                    yield _revoked_sse_frame()
                    break
                last_recheck = now_mono
            wait_for = min(
                heartbeat_seconds,
                max(0.05, recheck_seconds - (time.monotonic() - last_recheck)),
                max(0.05, lease_interval - (time.monotonic() - last_lease)),
            )
            try:
                frame = await asyncio.wait_for(sub.queue.get(), timeout=wait_for)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue
            if frame is None:
                break
            yield frame.to_sse()
    finally:
        hub.unsubscribe(sub)


@router.get("/{dashboard_id}/stream", dependencies=MEMBERS)
async def stream_dashboard_telemetry(
    dashboard_id: str,
    request: Request,
    last_event_id: Optional[str] = Header(None, alias="Last-Event-ID"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Stream live A2UI 1.0 ``updateDataModel`` frames for a dashboard over authenticated SSE."""
    # Release the request-scoped DB session opened by ``MEMBERS`` (``require_workspace_permission``)
    # BEFORE starting ``StreamingResponse`` so no pooled connection stays idle-in-transaction (F105).
    await asyncio.to_thread(db.close)
    if live_push_refused():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=live_push_refused_sentence())
    try:
        ws_id, dash_id, user_key = await asyncio.to_thread(_check_viewer_access_sync, ctx, dashboard_id)
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None

    hub = get_dashboard_stream_hub()
    parsed_id = _parse_last_event_id(last_event_id)
    try:
        sub = hub.subscribe(ws_id, dash_id, user_key, last_event_id=parsed_id)
    except StreamCapacityExceeded as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": RETRY_AFTER_429_SECONDS},
        ) from None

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
        background=BackgroundTask(hub.unsubscribe, sub),
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
