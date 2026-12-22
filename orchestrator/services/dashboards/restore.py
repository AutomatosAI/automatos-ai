"""PRD-300 §5.13 (US-204): one version of a dashboard's history read, and an older version saved again. A
manager's acts.

* ``read_version``: one row of the history (``answers.version_of``: its id, status, note, when it was saved,
  whether you saved it, who saved it, ``can_restore``) and its ``document``.
* ``restore_version``: going back. Only a ``replaced`` version, one that was shown and then replaced, can be gone
  back to; any other status answers 409 with a sentence that says why. Its document is saved as a new version
  through the same act as any save (``versions.save_on``: the same checks, the same approval where the edition
  asks), and the audit row of that save names the version it came from (``audit.RESTORED_FROM``). The optional
  ``note`` goes on the new version; the optional ``base_version`` refuses it when someone saved since
  (``base_version.check_base``).

A dashboard of another workspace, one the caller may not change, or a version that is not one of the dashboard's
answers 404 with one sentence. Neither function commits.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PAGE_REFUSED, PAGE_REPLACED, PAGE_SHOWN, PAGE_WAITING, PAGE_WITHDRAWN, PageDocument
from services.dashboards.access import as_uuid, dashboard_to_change, key_of, managed_dashboard
from services.dashboards.answers import plain, version_of
from services.dashboards.audit import RESTORED_FROM
from services.dashboards.authors import makers_for
from services.dashboards.names import people_names
from services.dashboards.versions import save_on
from services.page_documents import store
from services.module_host.module_pages import CONFLICT, NOT_FOUND, PageCaller, PageProblem

NO_VERSION = "This dashboard has no such version."
NOT_REPLACED = "Only a version that was shown and then replaced can be saved again. {why}"
WHY_NOT = {
    PAGE_SHOWN: "This version is the one shown now.",
    PAGE_WAITING: "This version waits for approval: approve it or refuse it.",
    PAGE_REFUSED: "This version was refused, so it was never shown.",
    PAGE_WITHDRAWN: "This version was withdrawn before anyone approved it, so it was never shown.",
}
WHY_OTHER = "This version is {status}."


def version_row(db: Session, dashboard: Dashboard, version_id: Any) -> PageDocument:
    """The dashboard's version ``version_id``; 404 when it is not one of the dashboard's versions."""
    wanted = as_uuid(version_id)
    found = next((row for row in store.history(db, key_of(dashboard)) if row.id == wanted), None) if wanted else None
    if found is None:
        raise PageProblem(NOT_FOUND, NO_VERSION)
    return found


def read_version(db: Session, caller: PageCaller, dashboard_id: Any, version_id: Any) -> Dict[str, Any]:
    """One version as the history lists it, with its ``document``; 404 as the module docstring says."""
    dashboard = managed_dashboard(db, caller, dashboard_id)
    row = version_row(db, dashboard, version_id)
    names = people_names(db, dashboard.workspace_id, (row.created_by,))
    return {**version_of(row, caller, names, makers_for(db, dashboard, row.created_by)),
            "document": plain(row.document)}


def not_replaced(status: str) -> str:
    """The sentence of a 409 for going back to a version whose status is not ``replaced``."""
    return NOT_REPLACED.format(why=WHY_NOT.get(status, WHY_OTHER.format(status=status)))


def restore_version(db: Session, caller: PageCaller, dashboard_id: Any, version_id: Any,
                    note: Optional[str] = None, base_version: Any = None) -> Dict[str, Any]:
    """Save a ``replaced`` version's document again as a new version (module docstring). Answers the dashboard
    as ``reading.read_dashboard`` does; 404, 409 or 422 with a sentence. ``base_version``, the version shown when the
    person chose to go back, refuses it when someone saved since."""
    dashboard = dashboard_to_change(db, caller, dashboard_id)
    row = version_row(db, dashboard, version_id)
    if row.status != PAGE_REPLACED:
        raise PageProblem(CONFLICT, not_replaced(row.status))
    return save_on(db, caller, dashboard, plain(row.document), note, {RESTORED_FROM: str(row.id)}, base_version)


__all__ = ["NOT_REPLACED", "NO_VERSION", "WHY_NOT", "not_replaced", "read_version", "restore_version",
           "version_row"]
