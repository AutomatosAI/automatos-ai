"""A workspace's dashboards (PRD-300 §5.4, §5.10, §5.13; US-106, US-107, US-108, US-201 to US-205).

* ``GET /api/dashboards``: the dashboards the caller may open (``members:read``).
* ``POST /api/dashboards`` (body ``{title, document, described_as?, audience?, note?, made_by_auto?}``): makes one
  with its first version (``workspace:manage``). ``made_by_auto`` (false when left out) is what the person's
  client says of a draft Auto composed: a label on the record that grants nothing.
* ``GET /api/dashboards/catalogue``: core's A2UI catalog document and the catalogue in words (``members:read``).
* ``GET /api/dashboards/sources?app=``: what a dashboard can read; with ``app``, that app's read-only actions with
  their input and output schemas (``workspace:manage``). With ``datasource``, its outline, read now from the
  datasource: since 23 Dec 2026 that counts as a trial (``DASHBOARD_FEED_TRIES_PER_HOUR``, its "feed tried" audit
  row) and a server key needs ``dashboards:write`` for it.
* ``POST /api/dashboards/feeds/try`` (body ``{feed}``): one feed definition run once, storing nothing; at most
  ``DASHBOARD_FEED_TRIES_PER_HOUR`` a workspace an hour (``workspace:manage``). It awaits a connected app, so it is
  an ``async def`` whose database work runs off the event loop and is committed before the app is called.
* ``POST /api/dashboards/draft`` (body ``{document, dashboard_id?}``): a document checked as a save checks it and
  read once with its feeds' data, storing nothing but its trials' audit rows (``workspace:manage``). An ``async
  def`` like the trial; never 429.
* ``GET /api/dashboards/starters``: the starting points a first visit offers (``workspace:manage``).
* ``GET …/{dashboard_id}``: the dashboard as this caller reads it, with ``messages``: its document with each feed's
  state and data, read now as the caller (``members:read``, then its audience); it writes the person's "opened"
  row, at most one a UTC day, and answers even when that row cannot be written. ``GET …/{dashboard_id}/data``: the
  same data alone, as one ``updateDataModel`` message, writing nothing.
* ``POST …/{dashboard_id}/refresh``: its tool feeds run at the next tick; once a minute, a refusal carrying
  ``Retry-After`` (``workspace:manage``).
* ``PATCH …/{dashboard_id}`` (``{title?, audience?}``), ``DELETE …/{dashboard_id}``, ``PUT …/{dashboard_id}/version``
  (``{document, note?}``), ``GET …/versions``, ``GET …/compare?against=previous|waiting``, and
  ``POST …/versions/{version_id}/approve`` and ``/refuse`` (404 where changes need no approval),
  ``GET …/versions/{version_id}`` (one version with its document) and ``POST …/versions/{version_id}/restore``
  (``{note?}``: a replaced version's document saved again, 409 for any other status): a manager's
  (``workspace:manage``).

On every route, in this order: the switch (404 while ``DASHBOARDS_ENABLED`` is off), then the caller: a member whose
role holds the workspace permission above, or a server key (the owner's decision of 15 Dec 2026) holding
``dashboards:read`` for a read or ``dashboards:write`` for what makes, changes, tries, drafts or refreshes. A key is
named on what it makes, its save is shown as a person's is, and it reads outlines (``feeds``, ``data_outline``) where a
person reads figures. Deleting a dashboard and deciding a version that waits stay a person's (403 for a key): a key
asks for a delete over MCP, where a person approves it. A dashboard id that is not one, or names a dashboard the caller may not open or change, or
one of another workspace, is the same 404 with the same sentence. Static paths are declared before
``/{dashboard_id}``: routes match in the order they are declared.

The checks are ``services/dashboards``'s, which Auto's tools call too. Plain ``def`` routes, run in FastAPI's
threadpool, but for the trial; a change commits once and a ``PageProblem`` rolls it back.
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from api.dashboards_common import (
    MANAGE, MANAGER_READS, NO_KEY, NO_KEY_DECIDES, NO_KEY_DELETES, READS, WRITES, answered, caller_of, committed,
    committing_work, dashboards_enabled, key_holds,
)
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.scopes import DASHBOARDS_WRITE
from core.auth.server_key_gate import is_server_key
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.a2ui_pages.catalogue import catalog_document, describe_catalogue
from services.dashboards.draft import draft_dashboard
from services.dashboards.figureless import FEEDS_KEY, draft_without_figures, read_without_figures, trial_said
from services.dashboards.history import compare_dashboard, dashboard_history
from services.dashboards.live import dashboard_data, read_with_data, refresh_dashboard
from services.dashboards.opened import keep_opened
from services.dashboards.reading import list_dashboards
from services.dashboards.records import NewDashboard, change_dashboard, delete_dashboard, make_dashboard
from services.dashboards.restore import read_version, restore_version
from services.dashboards.starters import list_starters
from services.dashboards.trial import (
    DATASOURCE_ID_MAX, OUTLINE_NEEDS_WRITE, dashboard_sources, datasource_id_of, outline_read_admitted, try_feed,
)
from services.dashboards.telemetry.stream_hub import get_dashboard_stream_hub, live_push_refused
from services.dashboards.versions import decide_dashboard_version, save_dashboard_version
from services.module_host.module_pages import PageProblem

router = APIRouter(prefix="/api/dashboards", tags=["dashboards"], dependencies=[Depends(dashboards_enabled)])

DASHBOARD_PATH = "/{dashboard_id}"
VERSION_PATH = DASHBOARD_PATH + "/versions/{version_id}"
A_PERSON = [NO_KEY_DECIDES, NO_KEY, Depends(require_workspace_permission(MANAGE))]
A_PERSON_DELETES = [NO_KEY_DELETES, NO_KEY, Depends(require_workspace_permission(MANAGE))]


class NewDashboardBody(BaseModel):
    """A dashboard to make: its title, its first document, and optionally the sentence it was made from, who may
    open it, and a note for the people who read the history."""

    model_config = ConfigDict(extra="forbid")

    title: str
    document: Any
    described_as: Optional[str] = None
    audience: Optional[str] = None
    note: Optional[str] = None
    made_by_auto: bool = False


class DashboardChangeBody(BaseModel):
    """A new title, a new audience, or both."""

    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = None
    audience: Optional[str] = None


class FeedTryBody(BaseModel):
    """One feed definition to run once: ``{source, shape, every?}``."""

    model_config = ConfigDict(extra="forbid")

    feed: Any


class DraftBody(BaseModel):
    """A document to check and read once, storing nothing; with ``dashboard_id``, a draft of that dashboard."""

    model_config = ConfigDict(extra="forbid")

    document: Any
    dashboard_id: Optional[str] = None


class RestoreBody(BaseModel):
    """Going back to an older version: a note for the people who read the history, if any, and the version shown when
    the person chose to go back (``base_version``), so a version someone saved since is never replaced unseen."""

    model_config = ConfigDict(extra="forbid")

    note: Optional[str] = None
    base_version: Optional[str] = None


class DashboardVersionBody(BaseModel):
    """A new version of the dashboard: its document, a note for the people who read the history, and the shown
    version the change was made from (``base_version``, the read's ``shown_version``): 409 when someone saved since."""

    model_config = ConfigDict(extra="forbid")

    document: Any
    note: Optional[str] = None
    base_version: Optional[str] = None


@router.get("")
def get_dashboards(ctx: RequestContext = Depends(READS),
                   db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The dashboards the caller may open, newest change first."""
    return answered(lambda: list_dashboards(db, caller_of(db, ctx)))


@router.post("", status_code=status.HTTP_201_CREATED)
def post_dashboard(body: NewDashboardBody, ctx: RequestContext = Depends(WRITES),
                   db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Make a dashboard and its first version; the dashboard as it now stands."""
    new = NewDashboard(title=body.title, document=body.document, described_as=body.described_as,
                       audience=body.audience, note=body.note,
                       made_by_auto=body.made_by_auto and not is_server_key(ctx))
    return committed(db, lambda: make_dashboard(db, caller_of(db, ctx), new))


@router.get("/catalogue", dependencies=[Depends(READS)])
def get_dashboard_catalogue() -> Dict[str, Any]:
    """Core's A2UI 1.0 catalog document, and the same catalogue in words."""
    return {"catalogue": catalog_document(), "words": describe_catalogue()}


@router.get("/sources")
def get_dashboard_sources(app: Optional[str] = Query(None),
                          datasource: Optional[str] = Query(None, max_length=DATASOURCE_ID_MAX),
                          ctx: RequestContext = Depends(MANAGER_READS),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """What a dashboard can read: core's reads, modules' record types, connected apps, and (when telemetry is
    enabled) workspace datasources; with ``app``, its read-only actions; with ``datasource``, its D7 outline, read
    now as a trial (a server key needs ``dashboards:write`` for it)."""
    caller = caller_of(db, ctx)
    if datasource is not None:
        datasource = _admit_outline_read(db, ctx, caller, datasource)
    return answered(lambda: dashboard_sources(db, caller, app, datasource=datasource))


def _admit_outline_read(db: Session, ctx: RequestContext, caller: Any, datasource: str) -> str:
    """The datasource's id in its one written form, once its outline read counts as a trial, committed before the
    datasource is asked: a server key without ``dashboards:write`` is refused first (403), then a value that is no
    datasource's id (422). Nothing is counted while live telemetry is off: the read is refused then."""
    if is_server_key(ctx) and not key_holds(db, ctx, DASHBOARDS_WRITE):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=OUTLINE_NEEDS_WRITE)
    try:
        connection_id = datasource_id_of(datasource)
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None
    if config.DASHBOARD_TELEMETRY_ENABLED:
        answered(lambda: outline_read_admitted(db, caller, connection_id))
    return connection_id


@router.post("/feeds/try")
async def post_feed_try(body: FeedTryBody, ctx: RequestContext = Depends(WRITES),
                        db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Run one feed definition once and store nothing: its state, its shaped data and the outline of the answer."""
    caller = await asyncio.to_thread(caller_of, db, ctx)
    try:
        if is_server_key(ctx):
            return trial_said(await try_feed(caller, body.feed, db_work=committing_work(db), ctx=None), body.feed)
        return await try_feed(caller, body.feed, db_work=committing_work(db), ctx=ctx)
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None


@router.post("/draft")
async def post_dashboard_draft(body: DraftBody, ctx: RequestContext = Depends(WRITES),
                               db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Check a document as a save checks it and read it once with its feeds' data, storing nothing."""
    caller = await asyncio.to_thread(caller_of, db, ctx)
    try:
        if is_server_key(ctx):
            return await draft_without_figures(caller, body.document, body.dashboard_id, db_work=committing_work(db))
        return await draft_dashboard(caller, body.document, body.dashboard_id, db_work=committing_work(db), ctx=ctx)
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None


@router.get("/starters")
def get_dashboard_starters(ctx: RequestContext = Depends(MANAGER_READS),
                           db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The starting points a first visit offers, each with the apps it needs and whether they are connected."""
    return answered(lambda: list_starters(db, caller_of(db, ctx)))


@router.get(DASHBOARD_PATH)
def get_dashboard(dashboard_id: str, ctx: RequestContext = Depends(READS),
                  db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The dashboard as this caller reads it, with its feeds' data as A2UI messages; the person's "opened" row
    is kept. A server key reads each feed's outline in place of the messages, and keeps no row."""
    if is_server_key(ctx):
        return answered(lambda: read_without_figures(db, caller_of(db, ctx), dashboard_id))
    answer = answered(lambda: read_with_data(db, ctx, caller_of(db, ctx), dashboard_id))
    keep_opened(db)
    return answer


def _data_read(db: Session, ctx: RequestContext, dashboard_id: str) -> Tuple[Dict[str, Any], Optional[Any]]:
    """The dashboard's data for the caller, and its workspace when a person read its figures (None for a server
    key, which reads their outlines)."""
    if is_server_key(ctx):
        read = answered(lambda: read_without_figures(db, caller_of(db, ctx), dashboard_id))
        return {key: read[key] for key in (FEEDS_KEY, "refreshed_at")}, None
    caller = caller_of(db, ctx)
    return answered(lambda: dashboard_data(db, ctx, caller, dashboard_id)), caller.workspace_id


@router.get(f"{DASHBOARD_PATH}/data")
async def get_dashboard_data(dashboard_id: str, ctx: RequestContext = Depends(READS),
                             db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The dashboard's feeds' data alone, as one ``updateDataModel`` message; a server key reads their outlines.
    Where live streaming is refused (several workers, no Redis: ``stream_hub.live_push_refused``), a person's read
    keeps the dashboard viewed on this worker (``note_polled``), so its live feeds keep running while the page
    reads them on its timer."""
    answer, workspace_id = await asyncio.to_thread(_data_read, db, ctx, dashboard_id)
    if workspace_id is not None and live_push_refused():
        get_dashboard_stream_hub().note_polled(workspace_id, uuid.UUID(dashboard_id))
    return answer


@router.post(f"{DASHBOARD_PATH}/refresh")
def post_dashboard_refresh(dashboard_id: str, ctx: RequestContext = Depends(WRITES),
                           db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Make the dashboard's tool feeds due now, so the next tick runs them; once a minute."""
    return committed(db, lambda: refresh_dashboard(db, caller_of(db, ctx), dashboard_id))


@router.patch(DASHBOARD_PATH)
def patch_dashboard(dashboard_id: str, body: DashboardChangeBody,
                    ctx: RequestContext = Depends(WRITES),
                    db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Change the dashboard's title or audience; the dashboard as it now stands."""
    return committed(db, lambda: change_dashboard(db, caller_of(db, ctx), dashboard_id, body.title, body.audience))


@router.delete(DASHBOARD_PATH, dependencies=A_PERSON_DELETES)
def remove_dashboard(dashboard_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                     db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Delete the dashboard, its versions and its stored feed values."""
    return committed(db, lambda: delete_dashboard(db, caller_of(db, ctx), dashboard_id))


@router.put(f"{DASHBOARD_PATH}/version")
def put_dashboard_version(dashboard_id: str, body: DashboardVersionBody,
                          ctx: RequestContext = Depends(WRITES),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Save a new version of the dashboard; the dashboard as it now stands."""
    return committed(db, lambda: save_dashboard_version(db, caller_of(db, ctx), dashboard_id, body.document,
                                                        body.note, body.base_version))


@router.get(f"{DASHBOARD_PATH}/versions")
def get_dashboard_versions(dashboard_id: str, ctx: RequestContext = Depends(MANAGER_READS),
                           db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Every version of the dashboard, newest first."""
    return answered(lambda: dashboard_history(db, caller_of(db, ctx), dashboard_id))


@router.get(f"{DASHBOARD_PATH}/compare")
def compare_dashboard_versions(dashboard_id: str, against: str = Query(...),
                               ctx: RequestContext = Depends(MANAGER_READS),
                               db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Two versions side by side, ``against`` the one shown before or the one that waits, with what changed."""
    return answered(lambda: compare_dashboard(db, caller_of(db, ctx), dashboard_id, against))


@router.get(VERSION_PATH)
def get_dashboard_version(dashboard_id: str, version_id: str,
                          ctx: RequestContext = Depends(MANAGER_READS),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """One version of the dashboard's history, with its document."""
    return answered(lambda: read_version(db, caller_of(db, ctx), dashboard_id, version_id))


@router.post(f"{VERSION_PATH}/restore")
def restore_dashboard_version(dashboard_id: str, version_id: str, body: Optional[RestoreBody] = None,
                              ctx: RequestContext = Depends(WRITES),
                              db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Save a replaced version's document again as a new version; the dashboard as it now stands. The body may
    be left out."""
    note = body.note if body is not None else None
    base = body.base_version if body is not None else None
    return committed(db, lambda: restore_version(db, caller_of(db, ctx), dashboard_id, version_id, note, base))


@router.post(f"{DASHBOARD_PATH}/versions/{{version_id}}/approve", dependencies=A_PERSON)
def approve_dashboard_version(dashboard_id: str, version_id: str,
                              ctx: RequestContext = Depends(get_request_context_hybrid),
                              db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Show the version that waits; the dashboard as it now stands."""
    return committed(db, lambda: decide_dashboard_version(db, caller_of(db, ctx), dashboard_id, version_id, True))


@router.post(f"{DASHBOARD_PATH}/versions/{{version_id}}/refuse", dependencies=A_PERSON)
def refuse_dashboard_version(dashboard_id: str, version_id: str,
                             ctx: RequestContext = Depends(get_request_context_hybrid),
                             db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Drop the version that waits; the dashboard as it now stands."""
    return committed(db, lambda: decide_dashboard_version(db, caller_of(db, ctx), dashboard_id, version_id, False))
