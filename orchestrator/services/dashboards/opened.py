"""PRD-300 §5.13 (US-205): a person's read of a dashboard writes the audit row "opened", at most once a UTC day.

Only the dashboard read (``GET /api/dashboards/{id}``, ``live.read_with_data``) writes it, never ``/data``, which
the page reads on a timer while it is open. §9's measure counts these rows: how many people open a dashboard, and
how often they come back.

* ``note_opened``: for a caller who is a person (a ``users.id``), the row is added unless this person's row for
  this dashboard is already written today (``audit.opened_today``: one query). It runs in a SAVEPOINT, so a write
  that fails is rolled back alone, logged, and the read answers as it would have.
* ``keep_opened``: the route's commit of that row after the answer is built; a commit that fails is logged and
  rolled back, and the read still answers.

Two reads by one person at the same moment may each find no row and both write one; that is the one way a day
holds two.
"""
from __future__ import annotations

import logging
from types import MappingProxyType

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from services.dashboards.audit import DASHBOARD_OPENED, audit, opened_today
from services.module_host.module_pages import PageCaller

logger = logging.getLogger(__name__)

OPENED_DETAILS = MappingProxyType({})


def note_opened(db: Session, caller: PageCaller, dashboard: Dashboard) -> None:
    """Add this person's "opened" row for the dashboard unless today's is already written (module docstring).
    Never raises for a database problem: it is logged and the read goes on."""
    if caller.user_id is None:
        return
    try:
        with db.begin_nested():
            if not opened_today(db, caller, dashboard):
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


__all__ = ["keep_opened", "note_opened"]
