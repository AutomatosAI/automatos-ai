"""PRD-300 §5.4 (US-107): a dashboard is made, changed and deleted. A workspace manager's acts.

* **Make** (``make_dashboard``): the dashboard's row and its first version, in one transaction. The version
  passes every check of ``checks`` first, so a refused document makes nothing. It is shown at once, or waits where
  the edition asks for approval (then only managers see the dashboard listed until it is approved).
* **Change** (``change_dashboard``): its title or its audience. Since 23 Dec 2026 showing it to the whole workspace
  is refused to a server key and, where changes need approval, asked for as a version that waits (``widening``).
* **Delete** (``delete_dashboard``): the dashboard, every version of it (``page_documents`` has no column that
  points at ``dashboards``, so its rows are deleted by workspace, owner kind and owner id) and its stored feed
  values, in the same transaction.

Each writes its one audit row (``audit``) in the same transaction, raises ``PageProblem`` with a status and a
sentence, and never commits.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.dashboards import (
    AUDIENCE_MANAGERS, AUDIENCE_WORKSPACE, AUDIENCES, DASHBOARD_TITLE_MAX, Dashboard, DashboardFeedValue,
)
from core.models.module_host import PAGE_OWNER_DASHBOARD, PageDocument
from services.dashboards.access import check_author_known, check_manager, dashboard_to_change, now, touch
from services.dashboards.answers import dashboard_answer
from services.dashboards.audit import (
    DASHBOARD_CHANGED, DASHBOARD_DELETED, DASHBOARD_MADE, audit, versions_named,
)
from services.dashboards.checks import checked_version
from services.dashboards.makers import maker_of
from services.dashboards.versions import store_version
from services.dashboards.widening import ask_to_widen, check_may_widen, widening_waits, widens
from services.module_host.module_pages import UNFIT, PageCaller, PageProblem

DESCRIBED_AS_MAX = 2000  # the sentence a dashboard was made from: as long as a page's Text may be
TITLE_KEY, AUDIENCE_KEY = "title", "audience"

BAD_TITLE = "A dashboard's title is text of 1 to " + str(DASHBOARD_TITLE_MAX) + " characters."
BAD_AUDIENCE = "A dashboard's audience is 'managers' or 'workspace'."
BAD_DESCRIBED_AS = ("The sentence a dashboard was made from is text of at most " + str(DESCRIBED_AS_MAX)
                    + " characters.")
NOTHING_TO_CHANGE = "Give a new title or a new audience for the dashboard."


@dataclass(frozen=True)
class NewDashboard:
    """What a dashboard is made from: its title, its first document, and optionally the sentence it was made
    from, its audience (managers when left out), a note for its first version, and whether Auto made it."""

    title: Any
    document: Any
    described_as: Any = None
    audience: Any = None
    note: Optional[str] = None
    made_by_auto: bool = False


def checked_title(value: Any) -> str:
    """A title: text of 1 to ``DASHBOARD_TITLE_MAX`` characters once its outer spaces are taken off; else 422."""
    title = value.strip() if isinstance(value, str) else ""
    if not title or len(title) > DASHBOARD_TITLE_MAX:
        raise PageProblem(UNFIT, BAD_TITLE)
    return title


def checked_audience(value: Any) -> str:
    """An audience: ``managers`` (when left out) or ``workspace``; else 422."""
    if value is None:
        return AUDIENCE_MANAGERS
    if value not in AUDIENCES:
        raise PageProblem(UNFIT, BAD_AUDIENCE)
    return value


def checked_described_as(value: Any) -> Optional[str]:
    """The sentence a dashboard was made from, or None: text of at most ``DESCRIBED_AS_MAX``; else 422."""
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > DESCRIBED_AS_MAX:
        raise PageProblem(UNFIT, BAD_DESCRIBED_AS)
    return value.strip() or None


def make_dashboard(db: Session, caller: PageCaller, new: NewDashboard) -> Dict[str, Any]:
    """Make a dashboard and its first version, a manager's act (403 otherwise; a server key's for the whole workspace
    too, ``widening.check_may_widen``). Answers it as ``reading.read_dashboard`` does."""
    check_manager(caller)
    check_author_known(caller)
    title, audience = checked_title(new.title), checked_audience(new.audience)
    if audience == AUDIENCE_WORKSPACE:
        check_may_widen(caller)  # 23 Dec 2026: a server key makes a dashboard for its managers only
    described_as = checked_described_as(new.described_as)
    dashboard_id = uuid.uuid4()
    from services.dashboards.telemetry.agent_datasources import calling_agent_id_of

    checked = checked_version(
        db,
        caller.workspace_id,
        dashboard_id,
        new.document,
        new.note,
        agent_id=calling_agent_id_of(caller),
        maker=maker_of(caller) is not None,
    )
    made = now()
    dashboard = Dashboard(id=dashboard_id, workspace_id=caller.workspace_id, title=title, described_as=described_as,
                          audience=audience, made_by_auto=bool(new.made_by_auto), created_by=caller.user_id,
                          updated_by=caller.user_id, created_at=made, updated_at=made)
    db.add(dashboard)
    db.flush()
    rows = store_version(db, caller, dashboard, checked, new.note)
    audit(db, caller, dashboard, DASHBOARD_MADE,
          {"audience": audience, "made_by_auto": dashboard.made_by_auto, **versions_named(rows)})
    return dashboard_answer(db, caller, dashboard)


def change_dashboard(db: Session, caller: PageCaller, dashboard_id: Any, title: Any = None,
                     audience: Any = None) -> Dict[str, Any]:
    """Change the dashboard's title, its audience, or both, a manager's act. Answers it as
    ``reading.read_dashboard`` does."""
    dashboard = dashboard_to_change(db, caller, dashboard_id)
    check_author_known(caller)
    if title is None and audience is None:
        raise PageProblem(UNFIT, NOTHING_TO_CHANGE)
    changed: Dict[str, Any] = {}
    if title is not None:
        changed[TITLE_KEY] = checked_title(title)
    audience_now, asks_to_widen = audience_change(caller, dashboard, audience)
    if audience_now is not None:
        changed[AUDIENCE_KEY] = audience_now
    for name, value in changed.items():
        setattr(dashboard, name, value)
    if changed:
        touch(dashboard, caller)
        audit(db, caller, dashboard, DASHBOARD_CHANGED,
              {"changed": sorted(changed), "audience": dashboard.audience})
    if asks_to_widen:
        ask_to_widen(db, caller, dashboard)
    return dashboard_answer(db, caller, dashboard)


def audience_change(caller: PageCaller, dashboard: Dashboard, audience: Any) -> Tuple[Optional[str], bool]:
    """``(the audience to set now, whether showing it to the workspace is asked for instead)`` for a change of
    audience to ``audience`` (``widening``): 422 for one that is not an audience, 403 for a server key widening."""
    if audience is None:
        return None, False
    wanted = checked_audience(audience)
    if not widens(dashboard, wanted):
        return wanted, False
    check_may_widen(caller)
    return (None, True) if widening_waits() else (wanted, False)


def delete_dashboard(db: Session, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """Delete the dashboard, all its versions and its stored feed values, a manager's act. Answers
    ``{"deleted": <its id>, "versions": <how many versions went>}``. Locks in the order every writer of a
    dashboard takes (``feed_realign``): its row, then its versions, then its feed rows in ``feed_key`` order, so
    the deletes that follow wait on nobody."""
    from services.dashboards.feed_rows import rows_of, utc_now
    from services.dashboards.telemetry.threshold_alerts import resolve_firing_alert_row

    dashboard = dashboard_to_change(db, caller, dashboard_id)
    check_author_known(caller)
    now = utc_now()
    its_versions = (db.query(PageDocument)
                    .filter(PageDocument.workspace_id == dashboard.workspace_id,
                            PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
                            PageDocument.owner_id == str(dashboard.id)))
    its_versions.order_by(PageDocument.id).with_for_update().all()
    for fv in rows_of(db, dashboard.workspace_id, dashboard.id, for_update=True).values():
        resolve_firing_alert_row(db, fv, now, reason="Dashboard deleted.")  # a firing alert, and a "no data" one
    versions = its_versions.delete(synchronize_session=False)
    (db.query(DashboardFeedValue)
     .filter(DashboardFeedValue.workspace_id == dashboard.workspace_id,
             DashboardFeedValue.dashboard_id == dashboard.id)
     .delete(synchronize_session=False))
    audit(db, caller, dashboard, DASHBOARD_DELETED, {"versions_deleted": versions})
    deleted = str(dashboard.id)
    db.delete(dashboard)
    db.flush()
    return {"deleted": deleted, "versions": versions}


__all__ = [
    "BAD_AUDIENCE", "BAD_DESCRIBED_AS", "BAD_TITLE", "DESCRIBED_AS_MAX", "NOTHING_TO_CHANGE", "NewDashboard",
    "audience_change", "change_dashboard", "checked_audience", "checked_described_as", "checked_title",
    "delete_dashboard", "make_dashboard",
]
