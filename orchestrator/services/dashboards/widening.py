"""PRD-300 §5.4 (23 Dec 2026): showing a dashboard to the whole workspace goes through approval where changes need it.

A dashboard's audience is its managers or the whole workspace. Until now a change of audience took effect at once,
whoever made it. Since 23 Dec 2026:

* **Narrowing** (to managers) still takes effect at once.
* **Widening** (to the workspace) is not a server key's to make, in any edition (``KEY_MAY_NOT_WIDEN``).
* **Where changes need approval** (``access.needs_approval``), widening is asked for, not made: the version shown now
  is saved again as a new version that waits (``versions.save_on``), noted ``WIDENING_NOTE``, and its audit row says
  it widens the dashboard (``WIDENS_TO``). It joins the same queue as every version: another manager than the person
  who asked approves it (``versions.decide_dashboard_version``), and only then is the dashboard shown to the
  workspace (``authors.widens_on_approval``); refused, or withdrawn by a newer save, it widens nothing. While another
  version waits, widening is refused until that one is decided (``WAITS_BEHIND``).
* Elsewhere a person or an agent widens at once, as before.

Raises ``PageProblem`` with a status and a sentence, and never commits.
"""
from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from core.models.dashboards import AUDIENCE_MANAGERS, AUDIENCE_WORKSPACE, Dashboard
from services.dashboards.access import key_of, needs_approval
from services.dashboards.makers import MAKER_KEY, maker_of
from services.module_host.module_pages import CONFLICT, FORBIDDEN, PageCaller, PageProblem
from services.page_documents import store

WIDENS_TO = "widens_to"  # in a waiting version's audit row: the audience its approval shows the dashboard to
WIDENING_NOTE = "Show this dashboard to the whole workspace."
KEY_MAY_NOT_WIDEN = ("A server key can't show a dashboard to the whole workspace. A workspace owner or admin can do "
                     "it on the Dashboards page.")
WAITS_BEHIND = ("A version of this dashboard waits for approval. Approve or refuse it first, then show the "
                "dashboard to the whole workspace.")
NOTHING_SHOWN = ("This dashboard shows no version yet, so it can't be shown to the whole workspace. Approve its "
                 "first version first.")


def widens(dashboard: Dashboard, audience: Optional[str]) -> bool:
    """Whether changing the dashboard's audience to ``audience`` shows it to more people: managers to workspace."""
    return dashboard.audience == AUDIENCE_MANAGERS and audience == AUDIENCE_WORKSPACE


def check_may_widen(caller: PageCaller) -> None:
    """403 with a sentence for a server key: widening is a person's or an agent's to make."""
    maker = maker_of(caller)
    if maker is not None and maker.kind == MAKER_KEY:
        raise PageProblem(FORBIDDEN, KEY_MAY_NOT_WIDEN)


def widening_waits() -> bool:
    """Whether a widening is asked for rather than made: where changes need approval."""
    return needs_approval()


def ask_to_widen(db: Session, caller: PageCaller, dashboard: Dashboard) -> None:
    """Save the version shown now again, waiting, as the request to show the dashboard to the whole workspace
    (module docstring). 409 while another version waits, or when none is shown."""
    from services.dashboards.versions import save_on

    rows = store.live_rows(db, key_of(dashboard))
    if rows.waiting is not None:
        raise PageProblem(CONFLICT, WAITS_BEHIND)
    if rows.shown is None:
        raise PageProblem(CONFLICT, NOTHING_SHOWN)
    save_on(db, caller, dashboard, rows.shown.document, WIDENING_NOTE, details={WIDENS_TO: AUDIENCE_WORKSPACE})


__all__ = ["KEY_MAY_NOT_WIDEN", "NOTHING_SHOWN", "WAITS_BEHIND", "WIDENING_NOTE", "WIDENS_TO", "ask_to_widen",
           "check_may_widen", "widening_waits", "widens"]
