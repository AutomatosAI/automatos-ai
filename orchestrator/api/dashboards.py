"""A workspace's dashboards (PRD-300 §5.4, §5.10; US-106, US-107, US-108).

* ``GET /api/dashboards``: the dashboards the caller may open (``members:read``).
* ``POST /api/dashboards`` (body ``{title, document, described_as?, audience?, note?}``): makes one with its first
  version (``workspace:manage``).
* ``GET /api/dashboards/catalogue``: core's A2UI catalog document and the catalogue in words (``members:read``).
* ``GET /api/dashboards/sources?app=``: what a dashboard can read; with ``app``, that app's read-only actions with
  their input and output schemas (``workspace:manage``).
* ``POST /api/dashboards/feeds/try`` (body ``{feed}``): one feed definition run once, storing nothing; at most
  ``DASHBOARD_FEED_TRIES_PER_HOUR`` a workspace an hour (``workspace:manage``). It awaits a connected app, so it is
  an ``async def`` whose database work runs off the event loop and is committed before the app is called.
* ``GET …/{dashboard_id}``: the dashboard as this caller reads it, with ``messages``: its document with each feed's
  state and data, read now as the caller (``members:read``, then its audience). ``GET …/{dashboard_id}/data``: the
  same data alone, as one ``updateDataModel`` message.
* ``POST …/{dashboard_id}/refresh``: its tool feeds run at the next tick; once a minute (``workspace:manage``).
* ``PATCH …/{dashboard_id}`` (``{title?, audience?}``), ``DELETE …/{dashboard_id}``, ``PUT …/{dashboard_id}/version``
  (``{document, note?}``), ``GET …/versions``, ``GET …/compare?against=previous|waiting``, and
  ``POST …/versions/{version_id}/approve`` and ``/refuse`` (404 where changes need no approval): a manager's
  (``workspace:manage``).

On every route, in this order: the switch (404 while ``DASHBOARDS_ENABLED`` is off), no server key (403), the
workspace permission. A dashboard id that is not one, or names a dashboard the caller may not open or change, or
one of another workspace, is the same 404 with the same sentence. Static paths are declared before
``/{dashboard_id}``: routes match in the order they are declared.

The checks are ``services/dashboards``'s, which Auto's tools call too. Plain ``def`` routes, run in FastAPI's
threadpool, but for the trial; a change commits once and a ``PageProblem`` rolls it back.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from api.dashboards_common import (
    MANAGE, MEMBER, NO_KEY, answered, caller_of, committed, committing_work, dashboards_enabled,
)
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.a2ui_pages.catalogue import catalog_document, describe_catalogue
from services.dashboards.history import compare_dashboard, dashboard_history
from services.dashboards.live import dashboard_data, read_with_data, refresh_dashboard
from services.dashboards.reading import list_dashboards
from services.dashboards.records import NewDashboard, change_dashboard, delete_dashboard, make_dashboard
from services.dashboards.trial import dashboard_sources, try_feed
from services.dashboards.versions import decide_dashboard_version, save_dashboard_version
from services.module_host.module_pages import PageProblem

router = APIRouter(prefix="/api/dashboards", tags=["dashboards"], dependencies=[Depends(dashboards_enabled)])

DASHBOARD_PATH = "/{dashboard_id}"
MEMBERS = [NO_KEY, Depends(require_workspace_permission(MEMBER))]
MANAGERS = [NO_KEY, Depends(require_workspace_permission(MANAGE))]


class NewDashboardBody(BaseModel):
    """A dashboard to make: its title, its first document, and optionally the sentence it was made from, who may
    open it, and a note for the people who read the history."""

    model_config = ConfigDict(extra="forbid")

    title: str
    document: Any
    described_as: Optional[str] = None
    audience: Optional[str] = None
    note: Optional[str] = None


class DashboardChangeBody(BaseModel):
    """A new title, a new audience, or both."""

    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = None
    audience: Optional[str] = None


class FeedTryBody(BaseModel):
    """One feed definition to run once: ``{source, shape, every?}``."""

    model_config = ConfigDict(extra="forbid")

    feed: Any


class DashboardVersionBody(BaseModel):
    """A new version of the dashboard: its document, and a note for the people who read the history."""

    model_config = ConfigDict(extra="forbid")

    document: Any
    note: Optional[str] = None


@router.get("", dependencies=MEMBERS)
def get_dashboards(ctx: RequestContext = Depends(get_request_context_hybrid),
                   db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The dashboards the caller may open, newest change first."""
    return answered(lambda: list_dashboards(db, caller_of(db, ctx)))


@router.post("", status_code=status.HTTP_201_CREATED, dependencies=MANAGERS)
def post_dashboard(body: NewDashboardBody, ctx: RequestContext = Depends(get_request_context_hybrid),
                   db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Make a dashboard and its first version; the dashboard as it now stands."""
    new = NewDashboard(title=body.title, document=body.document, described_as=body.described_as,
                       audience=body.audience, note=body.note)
    return committed(db, lambda: make_dashboard(db, caller_of(db, ctx), new))


@router.get("/catalogue", dependencies=MEMBERS)
def get_dashboard_catalogue() -> Dict[str, Any]:
    """Core's A2UI 1.0 catalog document, and the same catalogue in words."""
    return {"catalogue": catalog_document(), "words": describe_catalogue()}


@router.get("/sources", dependencies=MANAGERS)
def get_dashboard_sources(app: Optional[str] = Query(None), ctx: RequestContext = Depends(get_request_context_hybrid),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """What a dashboard can read: core's reads, modules' record types and the connected apps; with ``app``, that
    app's read-only actions."""
    return answered(lambda: dashboard_sources(db, caller_of(db, ctx), app))


@router.post("/feeds/try", dependencies=MANAGERS)
async def post_feed_try(body: FeedTryBody, ctx: RequestContext = Depends(get_request_context_hybrid),
                        db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Run one feed definition once and store nothing: its state, its shaped data and the outline of the answer."""
    caller = await asyncio.to_thread(caller_of, db, ctx)
    try:
        return await try_feed(caller, body.feed, db_work=committing_work(db), ctx=ctx)
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None


@router.get(DASHBOARD_PATH, dependencies=MEMBERS)
def get_dashboard(dashboard_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                  db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The dashboard as this caller reads it, with its feeds' data as A2UI messages."""
    return answered(lambda: read_with_data(db, ctx, caller_of(db, ctx), dashboard_id))


@router.get(f"{DASHBOARD_PATH}/data", dependencies=MEMBERS)
def get_dashboard_data(dashboard_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                       db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The dashboard's feeds' data alone, as one ``updateDataModel`` message."""
    return answered(lambda: dashboard_data(db, ctx, caller_of(db, ctx), dashboard_id))


@router.post(f"{DASHBOARD_PATH}/refresh", dependencies=MANAGERS)
def post_dashboard_refresh(dashboard_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                           db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Make the dashboard's tool feeds due now, so the next tick runs them; once a minute."""
    return committed(db, lambda: refresh_dashboard(db, caller_of(db, ctx), dashboard_id))


@router.patch(DASHBOARD_PATH, dependencies=MANAGERS)
def patch_dashboard(dashboard_id: str, body: DashboardChangeBody,
                    ctx: RequestContext = Depends(get_request_context_hybrid),
                    db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Change the dashboard's title or audience; the dashboard as it now stands."""
    return committed(db, lambda: change_dashboard(db, caller_of(db, ctx), dashboard_id, body.title, body.audience))


@router.delete(DASHBOARD_PATH, dependencies=MANAGERS)
def remove_dashboard(dashboard_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                     db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Delete the dashboard, its versions and its stored feed values."""
    return committed(db, lambda: delete_dashboard(db, caller_of(db, ctx), dashboard_id))


@router.put(f"{DASHBOARD_PATH}/version", dependencies=MANAGERS)
def put_dashboard_version(dashboard_id: str, body: DashboardVersionBody,
                          ctx: RequestContext = Depends(get_request_context_hybrid),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Save a new version of the dashboard; the dashboard as it now stands."""
    return committed(db, lambda: save_dashboard_version(db, caller_of(db, ctx), dashboard_id, body.document,
                                                        body.note))


@router.get(f"{DASHBOARD_PATH}/versions", dependencies=MANAGERS)
def get_dashboard_versions(dashboard_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                           db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Every version of the dashboard, newest first."""
    return answered(lambda: dashboard_history(db, caller_of(db, ctx), dashboard_id))


@router.get(f"{DASHBOARD_PATH}/compare", dependencies=MANAGERS)
def compare_dashboard_versions(dashboard_id: str, against: str = Query(...),
                               ctx: RequestContext = Depends(get_request_context_hybrid),
                               db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Two versions side by side, ``against`` the one shown before or the one that waits, with what changed."""
    return answered(lambda: compare_dashboard(db, caller_of(db, ctx), dashboard_id, against))


@router.post(f"{DASHBOARD_PATH}/versions/{{version_id}}/approve", dependencies=MANAGERS)
def approve_dashboard_version(dashboard_id: str, version_id: str,
                              ctx: RequestContext = Depends(get_request_context_hybrid),
                              db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Show the version that waits; the dashboard as it now stands."""
    return committed(db, lambda: decide_dashboard_version(db, caller_of(db, ctx), dashboard_id, version_id, True))


@router.post(f"{DASHBOARD_PATH}/versions/{{version_id}}/refuse", dependencies=MANAGERS)
def refuse_dashboard_version(dashboard_id: str, version_id: str,
                             ctx: RequestContext = Depends(get_request_context_hybrid),
                             db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Drop the version that waits; the dashboard as it now stands."""
    return committed(db, lambda: decide_dashboard_version(db, caller_of(db, ctx), dashboard_id, version_id, False))
