"""PRD-300 §5.13 (US-205): a person's read of a dashboard writes the audit row "opened", at most once a UTC day.

Only the dashboard read (``GET /api/dashboards/{id}``, ``live.read_with_data``) writes it, never ``/data``, which
the page reads on a timer while it is open. §9's measure counts these rows: how many people open a dashboard, and
how often they come back.

* ``note_opened``: for a caller who is a person (a ``users.id``), the row is added unless this person's row for
  this dashboard is already written today (``audit.opened_today``: one query). First it tries this person's lock
  on this dashboard (``locks.try_hold``, never waiting), held until the read commits: a read that does not get it
  writes no row, because another read of the same person is writing it. So two reads at the same moment write one
  row, not two. It runs in a SAVEPOINT, so a write that fails is rolled back alone, logged, and the read answers
  as it would have.
* ``keep_opened``: the route's commit of that row after the answer is built; a commit that fails is logged and
  rolled back, and the read still answers.
"""
from __future__ import annotations

import logging
from types import MappingProxyType

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from services.dashboards.audit import DASHBOARD_OPENED, audit, opened_today
from services.dashboards.locks import OPENED_LOCK_NAMESPACE, try_hold
from services.module_host.module_pages import PageCaller

logger = logging.getLogger(__name__)

OPENED_DETAILS = MappingProxyType({})


def opened_key(dashboard: Dashboard, user_id: int) -> str:
    """The key of a person's "opened" lock on a dashboard: the workspace, the dashboard and the person."""
    return f"{dashboard.workspace_id}:{dashboard.id}:{user_id}"


def note_opened(db: Session, caller: PageCaller, dashboard: Dashboard) -> None:
    """Add this person's "opened" row for the dashboard unless today's is already written (module docstring).
    Never raises for a database problem: it is logged and the read goes on."""
    if caller.user_id is None:
        return
    try:
        with db.begin_nested():
            held = try_hold(db, OPENED_LOCK_NAMESPACE, opened_key(dashboard, caller.user_id))
            if held and not opened_today(db, caller, dashboard):
                audit(db, caller, dashboard, DASHBOARD_OPENED, OPENED_DETAILS)
                db.flush()
    except SQLAlchemyError:
        logger.exception("[dashboards] the opened row of dashboard %s could not be written", dashboard.id)


def keep_opened(db: Session) -> None:
    """Commit the read's "opened" row; a commit that fails is logged and rolled back, never the read's failure."""
    try:
        db.commit()
    except SQLAlchemyError:
        logger.exception("[dashboards] the opened row could not be committed")
        db.rollback()


__all__ = ["keep_opened", "note_opened", "opened_key"]
