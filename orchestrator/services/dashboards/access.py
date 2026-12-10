"""PRD-300 §5.4: who may open, make and change a dashboard, and finding one for a caller.

* **Making and changing** is a workspace manager's (``workspace:manage``), as a module's page is. A caller who is
  not one is refused making (403, ``check_manager``); on an existing dashboard they get the same 404 as for one
  that is not there (``managed_dashboard``), so nobody learns a dashboard exists by trying to change it.
* **Opening** is a manager's always, and anyone else's in the workspace (``members:read``) when the dashboard's
  audience is ``workspace`` AND it has a shown version (``may_open``). Anything else is 404 with one sentence.
* Where the edition says page changes need approval, a change needs a person (``check_author_known``): the rule
  "another manager than the author approves" can be judged only when the author is known.

Every query is filtered by the caller's workspace. A dashboard's versions are rows of ``page_documents`` under
``dashboard_key``. Nothing here commits.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy.orm import Session

from core import editions
from core.models.dashboards import AUDIENCE_WORKSPACE, Dashboard
from core.models.module_host import PAGE_OWNER_DASHBOARD
from modules.policy.roles import workspace_has_permission
from services.described_pages import store
from services.module_host.module_pages import FORBIDDEN, MANAGE_PERMISSION, NOT_FOUND, PageCaller, PageProblem

MEMBER_PERMISSION = "members:read"
DASHBOARD_PAGE = "main"  # a dashboard has one page; its versions are that page's rows

NO_DASHBOARD = "There is no dashboard with that id in this workspace that you may open."
NOT_A_MANAGER = "Only a workspace owner or admin can make or change a dashboard."
NO_PERSON_CHANGES = ("Dashboard changes need approval on this install, so a dashboard is made and changed by a "
                     "person who is signed in.")


def manages(caller: PageCaller) -> bool:
    """Whether the caller is a workspace manager (owner or admin: ``workspace:manage``)."""
    return workspace_has_permission(caller.role, MANAGE_PERMISSION)


def needs_approval() -> bool:
    """Whether a saved version waits for another manager here (the edition's ``page_changes_need_approval``)."""
    return editions.current().page_changes_need_approval


def now() -> datetime:
    """The time now, in UTC: when a dashboard was made or last changed."""
    return datetime.now(timezone.utc)


def dashboard_key(workspace_id: Any, dashboard_id: Any) -> store.PageKey:
    """The rows of a dashboard's versions in ``page_documents``: its workspace, its id as text, its one page."""
    return store.PageKey(workspace_id=workspace_id, owner_id=str(dashboard_id), page_id=DASHBOARD_PAGE,
                         owner_kind=PAGE_OWNER_DASHBOARD)


def key_of(dashboard: Dashboard) -> store.PageKey:
    """``dashboard_key`` of a dashboard row."""
    return dashboard_key(dashboard.workspace_id, dashboard.id)


def as_uuid(value: Any) -> Optional[uuid.UUID]:
    """``value`` as an id; None for anything that is not one (no row has it)."""
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None


def check_manager(caller: PageCaller) -> None:
    """403 with a sentence unless the caller is a workspace manager (making a dashboard: no id is read)."""
    if not manages(caller):
        raise PageProblem(FORBIDDEN, NOT_A_MANAGER)


def check_author_known(caller: PageCaller) -> None:
    """Where changes need approval, 403 for a caller with no person; elsewhere a change with no person is kept
    with no author (the local edition's operator may have no ``users`` row)."""
    if needs_approval() and caller.user_id is None:
        raise PageProblem(FORBIDDEN, NO_PERSON_CHANGES)


def find_dashboard(db: Session, caller: PageCaller, dashboard_id: Any) -> Dashboard:
    """The dashboard ``dashboard_id`` of the caller's workspace; 404 when there is none (or the id is no id)."""
    wanted = as_uuid(dashboard_id)
    found = None
    if wanted is not None and caller.workspace_id is not None:
        found = (db.query(Dashboard)
                 .filter(Dashboard.workspace_id == caller.workspace_id, Dashboard.id == wanted)
                 .first())
    if found is None:
        raise PageProblem(NOT_FOUND, NO_DASHBOARD)
    return found


def managed_dashboard(db: Session, caller: PageCaller, dashboard_id: Any) -> Dashboard:
    """The dashboard, for a workspace manager; the same 404 for anyone else as for a dashboard not there."""
    if not manages(caller):
        raise PageProblem(NOT_FOUND, NO_DASHBOARD)
    return find_dashboard(db, caller, dashboard_id)


def may_open(caller: PageCaller, dashboard: Dashboard, has_shown: bool) -> bool:
    """A manager always; anyone else in the workspace when the audience is the workspace and a version is
    shown."""
    if manages(caller):
        return True
    member = workspace_has_permission(caller.role, MEMBER_PERMISSION)
    return member and dashboard.audience == AUDIENCE_WORKSPACE and has_shown


def opened_dashboard(db: Session, caller: PageCaller, dashboard_id: Any) -> Dashboard:
    """The dashboard, for a caller who may open it (``may_open``); 404 with one sentence otherwise."""
    dashboard = find_dashboard(db, caller, dashboard_id)
    has_shown = store.live_rows(db, key_of(dashboard)).shown is not None
    if not may_open(caller, dashboard, has_shown):
        raise PageProblem(NOT_FOUND, NO_DASHBOARD)
    return dashboard


def touch(dashboard: Dashboard, caller: PageCaller) -> None:
    """Mark the dashboard changed now, by the caller (its row, in the caller's transaction)."""
    dashboard.updated_at = now()
    dashboard.updated_by = caller.user_id


__all__ = [
    "DASHBOARD_PAGE", "MEMBER_PERMISSION", "NOT_A_MANAGER", "NO_DASHBOARD", "NO_PERSON_CHANGES", "as_uuid",
    "check_author_known", "check_manager", "dashboard_key", "find_dashboard", "key_of", "managed_dashboard",
    "manages", "may_open", "needs_approval", "now", "opened_dashboard", "touch",
]
