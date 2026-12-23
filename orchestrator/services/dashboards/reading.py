"""PRD-300 §5.4, §5.8, §5.10 (US-107): a dashboard is read, and the dashboards a caller may open are listed.

* ``read_dashboard``: one dashboard (``answers.dashboard_answer``), for a caller who may open it
  (``access.may_open``): a manager always; anyone else in the workspace when its audience is ``workspace`` and a
  version is shown. Anything else is 404, the same as for a dashboard that is not there.
* ``list_dashboards``: the dashboards the caller may open (for an agent, those ``agent_reach`` allows), newest
  change first, each with its record (names read once for the whole list), whether a version is shown, for a
  manager whether one waits (None for anyone else), and whether the caller may approve it (``answers.can_approve``).
  No document.

Every query is filtered by the caller's workspace. Nothing here writes.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Mapping, NamedTuple, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_SHOWN, PAGE_WAITING, PageDocument
from services.dashboards.access import DASHBOARD_PAGE, manages, may_open, opened_dashboard
from services.dashboards.agent_reach import reached
from services.dashboards.answers import can_approve, dashboard_answer, record_of
from services.dashboards.authors import NO_MAKERS, Makers, makers_of, nameless
from services.dashboards.names import Names, people_names
from services.module_host.module_pages import PageCaller


def read_dashboard(db: Session, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """The dashboard as this caller reads it; 404 when it is not there or the caller may not open it."""
    return dashboard_answer(db, caller, opened_dashboard(db, caller, dashboard_id))


class _Read(NamedTuple):
    """What the list reads once for all its dashboards: names, makers, and which show a version or have one waiting."""

    names: Names
    makers: Mapping[str, Makers]
    shown: FrozenSet[str]
    waiting: Mapping[str, Tuple[Optional[int], str]]


def _owners_with(db: Session, workspace_id: Any, status: str) -> FrozenSet[str]:
    """The ids (as text) of the workspace's dashboards that have a version with ``status``."""
    rows = (db.query(PageDocument.owner_id)
            .filter(PageDocument.workspace_id == workspace_id,
                    PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
                    PageDocument.page_id == DASHBOARD_PAGE,
                    PageDocument.status == status)
            .all())
    return frozenset(owner_id for (owner_id,) in rows)


def _waiting_savers(db: Session, workspace_id: Any) -> Mapping[str, Tuple[Optional[int], str]]:
    """``{dashboard id (as text): (users.id of who saved the version that waits, the version's id)}``."""
    rows = (db.query(PageDocument.owner_id, PageDocument.created_by, PageDocument.id)
            .filter(PageDocument.workspace_id == workspace_id,
                    PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
                    PageDocument.page_id == DASHBOARD_PAGE,
                    PageDocument.status == PAGE_WAITING)
            .all())
    return {owner_id: (created_by, str(version)) for owner_id, created_by, version in rows}


def _listed(dashboard: Dashboard, caller: PageCaller, read: _Read) -> Dict[str, Any]:
    """One dashboard as the list gives it to this caller."""
    key = str(dashboard.id)
    made = read.makers.get(key, NO_MAKERS)
    saver, version = read.waiting.get(key, (None, None))
    waits = key in read.waiting
    return {**record_of(dashboard, read.names, made), "shown": key in read.shown,
            "waiting": waits if manages(caller) else None,
            "can_approve": can_approve(caller, saver, waits, made.answerable_for(version))}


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
    waiting = _waiting_savers(db, caller.workspace_id) if manages(caller) else {}
    opened = reached(db, caller, [d for d in dashboards if may_open(caller, d, str(d.id) in shown)])
    names = people_names(db, caller.workspace_id,
                         [user for d in opened for user in (d.created_by, d.updated_by)]
                         + [saver for saver, _ in waiting.values()])
    unnamed = [d.id for d in opened if nameless(d) or waiting.get(str(d.id), (0, ""))[0] is None]
    read = _Read(names, makers_of(db, caller.workspace_id, unnamed), shown, waiting)
    return {"dashboards": [_listed(dashboard, caller, read) for dashboard in opened]}


__all__ = ["list_dashboards", "read_dashboard"]
