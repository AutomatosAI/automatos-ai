"""PRD-300 §5.4, §5.8, §5.10 (US-107): a dashboard is read, and the dashboards a caller may open are listed.

* ``read_dashboard``: one dashboard (``answers.dashboard_answer``), for a caller who may open it
  (``access.may_open``): a manager always; anyone else in the workspace when its audience is ``workspace`` and a
  version is shown. Anything else is 404, the same as for a dashboard that is not there.
* ``list_dashboards``: the dashboards the caller may open, newest change first, each with its record (names
  read once for the whole list), whether a version is shown, for a manager whether one waits (None for anyone
  else), and whether the caller may approve it (``answers.can_approve``). No document.

Every query is filtered by the caller's workspace. Nothing here writes.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_SHOWN, PAGE_WAITING, PageDocument
from services.dashboards.access import DASHBOARD_PAGE, manages, may_open, opened_dashboard
from services.dashboards.answers import can_approve, dashboard_answer, record_of
from services.dashboards.names import people_names
from services.module_host.module_pages import PageCaller


def read_dashboard(db: Session, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """The dashboard as this caller reads it; 404 when it is not there or the caller may not open it."""
    return dashboard_answer(db, caller, opened_dashboard(db, caller, dashboard_id))


def _owners_with(db: Session, workspace_id: Any, status: str) -> FrozenSet[str]:
    """The ids (as text) of the workspace's dashboards that have a version with ``status``."""
    rows = (db.query(PageDocument.owner_id)
            .filter(PageDocument.workspace_id == workspace_id,
                    PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
                    PageDocument.page_id == DASHBOARD_PAGE,
                    PageDocument.status == status)
            .all())
    return frozenset(owner_id for (owner_id,) in rows)


def _waiting_savers(db: Session, workspace_id: Any) -> Mapping[str, Optional[int]]:
    """``{dashboard id (as text): users.id of who saved the version that waits}`` for the workspace."""
    rows = (db.query(PageDocument.owner_id, PageDocument.created_by)
            .filter(PageDocument.workspace_id == workspace_id,
                    PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
                    PageDocument.page_id == DASHBOARD_PAGE,
                    PageDocument.status == PAGE_WAITING)
            .all())
    return {owner_id: created_by for owner_id, created_by in rows}


def list_dashboards(db: Session, caller: PageCaller) -> Dict[str, Any]:
    """``{"dashboards": [...]}``: the dashboards of the caller's workspace the caller may open, newest change
    first."""
    if caller.workspace_id is None:
        return {"dashboards": []}
    dashboards = (db.query(Dashboard)
                  .filter(Dashboard.workspace_id == caller.workspace_id)
                  .order_by(Dashboard.updated_at.desc(), Dashboard.id)
                  .all())
    shown = _owners_with(db, caller.workspace_id, PAGE_SHOWN)
    manager = manages(caller)
    waiting = _waiting_savers(db, caller.workspace_id) if manager else {}
    opened = [dashboard for dashboard in dashboards if may_open(caller, dashboard, str(dashboard.id) in shown)]
    names = people_names(db, caller.workspace_id,
                         [user for d in opened for user in (d.created_by, d.updated_by)] + list(waiting.values()))
    listed: List[Dict[str, Any]] = [
        {**record_of(dashboard, names), "shown": str(dashboard.id) in shown,
         "waiting": (str(dashboard.id) in waiting) if manager else None,
         "can_approve": can_approve(caller, waiting.get(str(dashboard.id)), str(dashboard.id) in waiting)}
        for dashboard in opened
    ]
    return {"dashboards": listed}


__all__ = ["list_dashboards", "read_dashboard"]
