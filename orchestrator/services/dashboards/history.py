"""PRD-300 §5.4, §5.10 (US-108): a dashboard's history, and two of its versions side by side. A manager's.

* ``dashboard_history``: every version, newest first: its id, status, note, when it was saved, whether you saved
  it, who saved it (``saved_by_name``) and whether it can be gone back to (``can_restore``). Every save is a row,
  and no row is deleted while the dashboard lives.
* ``compare_dashboard``: ``against="previous"``, the version shown before this one beside the one shown now (the
  one shown before is the replaced version replaced last); ``against="waiting"``, the one shown now beside the
  one that waits (nothing on the left while no version has been shown). ``changes`` is
  ``a2ui_pages.compare.changes_between`` from left to right.

Both answer 404 for a dashboard the caller may not change, exactly as for one that is not there. Nothing here
writes.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.module_host import PAGE_REPLACED, PageDocument
from services.a2ui_pages.catalogue import DASHBOARD
from services.a2ui_pages.compare import changes_between
from services.dashboards.access import key_of, managed_dashboard
from services.dashboards.answers import plain, version_of, when
from services.dashboards.authors import makers_for
from services.dashboards.names import people_names
from services.page_documents import store
from services.module_host.module_pages import NOT_FOUND, UNFIT, PageCaller, PageProblem

AGAINST_PREVIOUS, AGAINST_WAITING = "previous", "waiting"

UNKNOWN_AGAINST = "Compare the dashboard against 'previous' or 'waiting'."
NOTHING_SHOWN = "No version of this dashboard is shown yet, so there is nothing to compare."
NOTHING_BEFORE = "This dashboard has shown only one version, so there is none before it to compare."
NOTHING_WAITS = "No version of this dashboard waits for approval."


def dashboard_history(db: Session, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """``{"versions": [...]}``: every version of the dashboard, newest first."""
    dashboard = managed_dashboard(db, caller, dashboard_id)
    rows = store.history(db, key_of(dashboard))
    names = people_names(db, dashboard.workspace_id, (row.created_by for row in rows))
    makers = makers_for(db, dashboard, *(row.created_by for row in rows))
    return {"versions": [version_of(row, caller, names, makers) for row in reversed(rows)]}


def _side(row: Optional[PageDocument]) -> Dict[str, Any]:
    """One side of a comparison: the version's id, status, when it was saved and its document (all None when
    there is none)."""
    if row is None:
        return {"version": None, "status": None, "created_at": None, "document": None}
    return {"version": str(row.id), "status": row.status, "created_at": when(row.created_at),
            "document": plain(row.document)}


def _shown_before(rows: Tuple[PageDocument, ...]) -> Optional[PageDocument]:
    """The version shown before the one shown now: of the replaced versions, the one replaced last."""
    replaced = [row for row in rows if row.status == PAGE_REPLACED]
    if not replaced:
        return None
    return max(replaced, key=lambda row: (row.decided_at or row.created_at, row.created_at))


def _pair(db: Session, dashboard_key: store.PageKey, against: str) -> Tuple[Optional[PageDocument], PageDocument]:
    """The two versions to put side by side, left and right; 404 or 422 with a sentence."""
    live = store.live_rows(db, dashboard_key)
    if against == AGAINST_PREVIOUS:
        if live.shown is None:
            raise PageProblem(NOT_FOUND, NOTHING_SHOWN)
        before = _shown_before(store.history(db, dashboard_key))
        if before is None:
            raise PageProblem(NOT_FOUND, NOTHING_BEFORE)
        return before, live.shown
    if against == AGAINST_WAITING:
        if live.waiting is None:
            raise PageProblem(NOT_FOUND, NOTHING_WAITS)
        return live.shown, live.waiting
    raise PageProblem(UNFIT, UNKNOWN_AGAINST)


def compare_dashboard(db: Session, caller: PageCaller, dashboard_id: Any, against: str) -> Dict[str, Any]:
    """``{left, right, changes}``: two versions of the dashboard side by side (module docstring)."""
    dashboard = managed_dashboard(db, caller, dashboard_id)
    left, right = _pair(db, key_of(dashboard), against)
    left_document = plain(left.document) if left is not None else {}
    return {"left": _side(left), "right": _side(right),
            "changes": changes_between(left_document, plain(right.document), DASHBOARD)}


__all__ = [
    "AGAINST_PREVIOUS", "AGAINST_WAITING", "NOTHING_BEFORE", "NOTHING_SHOWN", "NOTHING_WAITS", "UNKNOWN_AGAINST",
    "compare_dashboard", "dashboard_history",
]
