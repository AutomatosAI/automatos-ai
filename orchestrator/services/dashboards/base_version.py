"""PRD-300 §5.13: a change made from a version that is no longer the newest is refused, never stored over it.

A save, a restore or a tool's save may name ``base_version``: the shown version the change was made from, which the
dashboard's read answers as ``shown_version``. It is checked against the live rows the save already holds locked
(``store.locked_live_rows``), so two saves of one dashboard are judged one after the other:

* **Someone saved since.** The shown version is no longer ``base_version``: 409, naming who saved the newer one and
  when. Nothing is stored, and the change stays on the person's screen.
* **Another person's change waits.** Where changes need approval, a new save withdraws the version that waits. When
  that version is known to be someone else's (another person's, or another key's or agent's), the save is refused
  with 409 instead, whether or not it names a base: it is approved or refused first, so no change is dropped
  unseen. The caller's own waiting version is replaced, as before, and so is one whose author is not recorded.

A save that names no base (an older client) is not checked against newer versions.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PageDocument
from services.dashboards.access import as_uuid
from services.dashboards.answers import by_you, who
from services.dashboards.authors import makers_for, version_maker
from services.dashboards.makers import maker_of
from services.dashboards.names import people_names
from services.module_host.module_pages import CONFLICT, PageCaller, PageProblem
from services.page_documents.store import LiveRows

NEWER_SAVED = ("{who} saved a newer version of this dashboard{when}. Your change was not saved over it: look at the "
               "newest version, then make your change there.")
OTHER_WAITS = ("A change by {who}{when} waits for approval. Approve it or refuse it first: saving now would withdraw "
               "it.")
SOMEONE = "Someone"
NOT_A_VERSION = "The version your change was made from is not one of this dashboard's versions."
WHEN_FORMAT = " on %d %b %Y at %H:%M UTC"


def _when(moment: Optional[datetime]) -> str:
    """`` on 22 Dec 2026 at 14:05 UTC``, or nothing when the time is not known."""
    return moment.strftime(WHEN_FORMAT) if moment is not None else ""


def _saver(db: Session, dashboard: Dashboard, row: PageDocument) -> str:
    """Who saved ``row``: a person's name, a key's or an agent's, else "Someone"."""
    names = people_names(db, dashboard.workspace_id, (row.created_by,))
    maker = makers_for(db, dashboard, row.created_by).of_version(row.id)
    return who(row.created_by, names, maker) or SOMEONE


def _someone_elses(db: Session, caller: PageCaller, dashboard: Dashboard, waiting: PageDocument) -> bool:
    """Whether the waiting version is known to be another's: a person's who is not the caller, or a key's or an
    agent's that is not the caller's own. One with no recorded author is no one's."""
    if waiting.created_by is not None:
        return not by_you(waiting, caller)
    saved_by = version_maker(db, dashboard, waiting.id)
    mine = maker_of(caller)
    return saved_by is not None and (mine is None or saved_by != (mine.kind, mine.id))


def _check_newest(db: Session, dashboard: Dashboard, rows: LiveRows, base: Any) -> None:
    """409 when the change was made from ``base`` and the shown version is no longer it."""
    wanted = as_uuid(base)
    if wanted is None:
        raise PageProblem(CONFLICT, NOT_A_VERSION)
    shown = rows.shown
    if shown is not None and shown.id != wanted:
        raise PageProblem(CONFLICT, NEWER_SAVED.format(who=_saver(db, dashboard, shown), when=_when(shown.created_at)))


def check_base(db: Session, caller: PageCaller, dashboard: Dashboard, rows: LiveRows, base: Any) -> None:
    """Refuse a change made from ``base`` when someone saved since, and any change that would withdraw another's
    waiting version (module docstring). ``base`` None skips only the first check."""
    if base is not None:
        _check_newest(db, dashboard, rows, base)
    waiting = rows.waiting
    if waiting is not None and _someone_elses(db, caller, dashboard, waiting):
        raise PageProblem(CONFLICT, OTHER_WAITS.format(who=_saver(db, dashboard, waiting),
                                                       when=_when(waiting.created_at)))


__all__ = ["NEWER_SAVED", "NOT_A_VERSION", "OTHER_WAITS", "check_base"]
