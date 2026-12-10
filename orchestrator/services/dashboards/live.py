"""PRD-300 §5.8, §5.10 (US-110, D12): a dashboard read with its feeds' data, its data alone, and a refresh.

* ``read_with_data``: ``reading.read_dashboard``'s answer and ``messages``: a list holding the stored document
  with the data model ``{"feeds": states}`` added (``a2ui_pages.document.with_data_model``), or an empty list while
  nothing is shown. The stored ``document`` stays in the answer for the editor.
* ``dashboard_data``: ``{"messages": [one updateDataModel of /feeds]}`` (``data_model_update``), for a refresh of
  the page. Same access as the read.
* ``refresh_dashboard`` (a manager's): its tool feeds made due now, so the next tick runs them; at most once in
  ``REFRESH_EVERY_SECONDS`` for a dashboard (read from its "refresh asked" audit rows, under a lock of its row),
  429 with a sentence inside that time. Writes the audit row "refresh asked".

The states are ``feed_states.feed_states``'s. ``read_with_data`` and ``dashboard_data`` hold values from connected
apps: they are a person's reads, never given to a model. Auto reads a dashboard through
``reading.read_dashboard``, which holds no data. Nothing here commits.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.models.dashboards import Dashboard, DashboardFeedValue
from services.a2ui_pages.catalogue import FEEDS_ROOT
from services.a2ui_pages.document import dashboard_surface_id, data_model_update, with_data_model
from services.dashboards.access import managed_dashboard, opened_dashboard
from services.dashboards.answers import dashboard_answer
from services.dashboards.audit import REFRESH_ASKED, acts_since, audit
from services.dashboards.feed_rows import utc_now
from services.dashboards.feed_states import data_model_of, feed_states
from services.dashboards.shown import feeds_by_key, shown_document
from services.module_host.module_pages import PageCaller, PageProblem

REFRESH_EVERY_SECONDS = 60
TOO_MANY_REQUESTS = 429
FEEDS_PATH = "/" + FEEDS_ROOT

REFRESHED_JUST_NOW = ("This dashboard was refreshed less than a minute ago. Its feeds run at the next tick; ask "
                      "again in a minute.")


def _states(db: Session, ctx: RequestContext, caller: PageCaller, dashboard: Dashboard,
            document: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The shown version's feed states for this viewer (none while nothing is shown)."""
    if document is None:
        return {}
    return feed_states(db, ctx, caller, dashboard, feeds_by_key(document))


def read_with_data(db: Session, ctx: RequestContext, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """The dashboard as this caller reads it, with ``messages`` (module docstring); 404 as the read."""
    dashboard = opened_dashboard(db, caller, dashboard_id)
    answer = dashboard_answer(db, caller, dashboard)
    document = answer["document"]
    messages: List[Dict[str, Any]] = []
    if document is not None:
        states = _states(db, ctx, caller, dashboard, document)
        messages.append(with_data_model(document, data_model_of(states)))
    return {**answer, "messages": messages}


def dashboard_data(db: Session, ctx: RequestContext, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """``{"messages": [updateDataModel of /feeds]}`` for this caller; 404 as the read."""
    dashboard = opened_dashboard(db, caller, dashboard_id)
    states = _states(db, ctx, caller, dashboard, shown_document(db, dashboard.workspace_id, dashboard.id))
    update = data_model_update(dashboard_surface_id(dashboard.id), FEEDS_PATH, data_model_of(states)[FEEDS_ROOT])
    return {"messages": [update]}


def _locked(db: Session, dashboard: Dashboard) -> Dashboard:
    """The dashboard's row, locked to the end of the transaction, so two refreshes at once take turns."""
    return (db.query(Dashboard).filter(Dashboard.id == dashboard.id, Dashboard.workspace_id == dashboard.workspace_id)
            .with_for_update().populate_existing().one())


def refresh_dashboard(db: Session, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """Make the dashboard's tool feeds due now (module docstring). Answers ``{"dashboard", "feeds"}``: its id and
    the keys made due."""
    dashboard = _locked(db, managed_dashboard(db, caller, dashboard_id))
    if acts_since(db, dashboard.workspace_id, REFRESH_ASKED, REFRESH_EVERY_SECONDS, str(dashboard.id)):
        raise PageProblem(TOO_MANY_REQUESTS, REFRESHED_JUST_NOW)
    rows = (db.query(DashboardFeedValue)
            .filter(DashboardFeedValue.workspace_id == dashboard.workspace_id,
                    DashboardFeedValue.dashboard_id == dashboard.id)
            .all())
    now = utc_now()
    for row in rows:
        row.next_run_at = now
    keys = sorted(row.feed_key for row in rows)
    audit(db, caller, dashboard, REFRESH_ASKED, {"feeds": keys})
    db.flush()
    return {"dashboard": str(dashboard.id), "feeds": keys}


__all__ = ["REFRESHED_JUST_NOW", "REFRESH_EVERY_SECONDS", "dashboard_data", "read_with_data", "refresh_dashboard"]
