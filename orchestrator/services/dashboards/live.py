"""PRD-300 §5.8, §5.10 (US-110, D12): a dashboard read with its feeds' data, its data alone, and a refresh.

* ``read_with_data``: ``reading.read_dashboard``'s answer, ``messages``: a list holding the stored document with
  the data model ``{"feeds": states}`` added (``a2ui_pages.document.with_data_model``), or an empty list while
  nothing is shown, and ``refreshed_at`` (``feed_states.refreshed_at``). The stored ``document`` stays in the
  answer for the editor. It is the read a person opens, so it adds the "opened" row (``opened.note_opened``).
* ``dashboard_data``: ``{"messages": [one updateDataModel of /feeds], "refreshed_at"}`` (``data_model_update``),
  for a refresh of the page. Same access as the read.
* ``refresh_dashboard`` (a manager's): its tool feeds made due now, so the next tick runs them; at most once in
  ``REFRESH_EVERY_SECONDS`` for a dashboard (read from its "refresh asked" audit rows, under a lock of its row),
  429 inside that time with a ``Retry-After`` header and the seconds left in its sentence. Writes the audit row
  "refresh asked". Its answer says how often the timer ticks (``next_tick_seconds``,
  ``config.DASHBOARD_FEEDS_TICK_SECONDS``): the feeds run within that many seconds.

The states are ``feed_states.feed_states``'s. ``read_with_data`` and ``dashboard_data`` hold values from connected
apps: they are a person's reads, never given to a model. Auto reads a dashboard through
``reading.read_dashboard``, which holds no data. Nothing here commits: the read adds its "opened" row and the
refresh its audit row, and the route commits them.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.models.dashboards import Dashboard
from services.a2ui_pages.catalogue import FEEDS_ROOT
from services.a2ui_pages.document import dashboard_surface_id, data_model_update, with_data_model
from services.dashboards.access import dashboard_to_change, opened_dashboard, reached_dashboard
from services.dashboards.answers import dashboard_answer
from services.dashboards.audit import REFRESH_ASKED, audit, seconds_since_last
from services.dashboards.feed_rows import rows_of, utc_now
from services.dashboards.feed_states import data_model_of, feed_states, refreshed_at
from services.dashboards.opened import note_opened
from services.dashboards.shown import feeds_by_key, shown_document
from services.module_host.module_pages import PageCaller, PageProblem

REFRESH_EVERY_SECONDS = 60
TOO_MANY_REQUESTS = 429
FEEDS_PATH = "/" + FEEDS_ROOT

RETRY_AFTER = "Retry-After"
REFRESHED_JUST_NOW = ("This dashboard was refreshed less than a minute ago. Its feeds run at the next tick; ask "
                      "again in {seconds} {unit}.")


class RefreshTooSoon(PageProblem):
    """A refresh asked inside ``REFRESH_EVERY_SECONDS``: 429, the seconds left in the sentence and in the
    ``Retry-After`` header."""

    def __init__(self, seconds: int) -> None:
        unit = "second" if seconds == 1 else "seconds"
        super().__init__(TOO_MANY_REQUESTS, REFRESHED_JUST_NOW.format(seconds=seconds, unit=unit))
        self.seconds = seconds
        self.headers: Mapping[str, str] = {RETRY_AFTER: str(seconds)}


def seconds_left(age: Optional[float]) -> int:
    """The whole seconds until a refresh may be asked again, from the age of the last one (None: none asked);
    0 when one may be asked now."""
    if age is None or age >= REFRESH_EVERY_SECONDS:
        return 0
    return max(1, math.ceil(REFRESH_EVERY_SECONDS - age))


def _states(db: Session, ctx: RequestContext, caller: PageCaller, dashboard: Dashboard,
            document: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The shown version's feed states for this viewer (none while nothing is shown)."""
    if document is None:
        return {}
    return feed_states(db, ctx, caller, dashboard, feeds_by_key(document))


def read_with_data(db: Session, ctx: RequestContext, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """The dashboard as this caller reads it, with ``messages`` (module docstring); 404 as the read."""
    dashboard = opened_dashboard(db, caller, dashboard_id)
    note_opened(db, caller, dashboard)
    answer = dashboard_answer(db, caller, dashboard)
    document = answer["document"]
    messages: List[Dict[str, Any]] = []
    states: Dict[str, Any] = {}
    if document is not None:
        states = _states(db, ctx, caller, dashboard, document)
        messages.append(with_data_model(document, data_model_of(states)))
    return {**answer, "messages": messages, "refreshed_at": refreshed_at(states)}


def dashboard_data(db: Session, ctx: RequestContext, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """``{"messages": [updateDataModel of /feeds], "refreshed_at"}`` for this caller; 404 as the read."""
    dashboard = opened_dashboard(db, caller, dashboard_id)
    states = _states(db, ctx, caller, dashboard, shown_document(db, dashboard.workspace_id, dashboard.id))
    update = data_model_update(dashboard_surface_id(dashboard.id), FEEDS_PATH, data_model_of(states)[FEEDS_ROOT])
    return {"messages": [update], "refreshed_at": refreshed_at(states)}


def refresh_dashboard(db: Session, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """Make the dashboard's tool feeds due now (module docstring). Answers ``{"dashboard", "feeds",
    "next_tick_seconds"}``: its id, the keys made due and how often the timer ticks. The dashboard's row is locked
    first (``access.dashboard_to_change``), so two refreshes at once take turns and the second one reads the
    first one's audit row; its feed rows are then locked in ``feed_key`` order, as a save locks them
    (``feed_rows`` module docstring)."""
    dashboard = reached_dashboard(db, caller, dashboard_to_change(db, caller, dashboard_id))
    wait = seconds_left(seconds_since_last(db, dashboard.workspace_id, REFRESH_ASKED, str(dashboard.id)))
    if wait:
        raise RefreshTooSoon(wait)
    rows = rows_of(db, dashboard.workspace_id, dashboard.id, for_update=True).values()  # in feed_key order
    now = utc_now()
    for row in rows:
        row.next_run_at = now
    keys = sorted(row.feed_key for row in rows)
    audit(db, caller, dashboard, REFRESH_ASKED, {"feeds": keys})
    db.flush()
    return {"dashboard": str(dashboard.id), "feeds": keys,
            "next_tick_seconds": int(config.DASHBOARD_FEEDS_TICK_SECONDS)}


__all__ = ["REFRESHED_JUST_NOW", "REFRESH_EVERY_SECONDS", "RETRY_AFTER", "RefreshTooSoon", "dashboard_data",
           "read_with_data", "refresh_dashboard", "seconds_left"]
