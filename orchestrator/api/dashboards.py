"""A workspace's dashboards (PRD-300 §5.4, §5.10; US-106, US-107, US-108).

* ``GET /api/dashboards``: the dashboards the caller may open (``members:read``).
* ``POST /api/dashboards`` (body ``{title, document, described_as?, audience?, note?}``): makes one with its first
  version (``workspace:manage``).
* ``GET /api/dashboards/catalogue``: core's A2UI catalog document and the catalogue in words (``members:read``).
* ``GET …/{dashboard_id}``: the dashboard as this caller reads it (``members:read``, then its audience).
* ``PATCH …/{dashboard_id}`` (``{title?, audience?}``), ``DELETE …/{dashboard_id}``, ``PUT …/{dashboard_id}/version``
  (``{document, note?}``), ``GET …/versions``, ``GET …/compare?against=previous|waiting``, and
  ``POST …/versions/{version_id}/approve`` and ``/refuse`` (404 where changes need no approval): a manager's
  (``workspace:manage``).

On every route, in this order: the switch (404 while ``DASHBOARDS_ENABLED`` is off), no server key (403), the
workspace permission. A dashboard id that is not one, or names a dashboard the caller may not open or change, or
one of another workspace, is the same 404 with the same sentence. Static paths are declared before
``/{dashboard_id}``: routes match in the order they are declared.

The checks are ``services/dashboards``'s, which Auto's tools call too. Plain ``def`` routes, run in FastAPI's
threadpool; a change commits once and a ``PageProblem`` rolls it back.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from api.dashboards_common import (
    MANAGE, MEMBER, NO_KEY, answered, caller_of, committed, dashboards_enabled,
)
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.a2ui_pages.catalogue import catalog_document, describe_catalogue
from services.dashboards.history import compare_dashboard, dashboard_history
from services.dashboards.reading import list_dashboards, read_dashboard
from services.dashboards.records import NewDashboard, change_dashboard, delete_dashboard, make_dashboard
from services.dashboards.versions import decide_dashboard_version, save_dashboard_version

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


@router.get(DASHBOARD_PATH, dependencies=MEMBERS)
def get_dashboard(dashboard_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                  db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The dashboard as this caller reads it."""
    return answered(lambda: read_dashboard(db, caller_of(db, ctx), dashboard_id))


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
