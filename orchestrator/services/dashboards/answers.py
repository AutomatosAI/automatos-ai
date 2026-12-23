"""PRD-300 §5.8, §5.10: what the dashboard routes answer, as plain data.

* ``record_of``: the dashboard's own record (``id``, ``title``, ``described_as``, ``audience``, ``made_by_auto``,
  ``created_at``, ``updated_at``, ``created_by_name``, ``updated_by_name``).
* ``dashboard_answer``: a read's answer: the record, ``can_change``, ``needs_approval``, ``can_approve``, for a
  manager the version that waits (``waiting``, with ``saved_by_name``), the stored ``document`` of the shown
  version (None while none is shown), its id ``shown_version`` (what a save names as the version its change was
  made from: ``base_version``) and ``catalogue`` (the catalog id). The feeds' data (``messages``) is added
  by the runtime's read.
* ``version_of``: one version as the history lists it, with ``saved_by_name`` and ``can_restore`` (true for a
  ``replaced`` version: going back to it saves its document again).
* ``can_approve``: a version waits, changes need approval here, and the caller is a manager who did not save it
  (nor, since 23 Dec 2026, is answerable for the key or the agent that did).

A name is ``names.people_names``'s: a person's display name in the workspace; where no person is recorded, the server
key's or the agent's that acted (``authors``, such as "Scout (agent)"); or None. No answer carries a person's id.

Nothing here writes.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PAGE_REPLACED, PageDocument
from services.a2ui_pages.catalogue import CATALOG_ID
from services.dashboards.access import key_of, manages, needs_approval
from services.dashboards.authors import NO_MAKERS, Makers, makers_for
from services.dashboards.makers import may_approve_its_version
from services.dashboards.names import Names, name_in, people_names
from services.page_documents import store
from services.module_host.module_pages import PageCaller


def when(moment: Optional[datetime]) -> Optional[str]:
    """A time as ISO 8601 text, or None."""
    return moment.isoformat() if moment is not None else None


def plain(value: Any) -> Any:
    """``value`` as plain JSON data: every mapping a new dict, every list or tuple a new list."""
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def who(user_id: Optional[int], names: Names, maker: Optional[str]) -> Optional[str]:
    """Who a row names: its person's display name, or, when it names no person, the key or agent ``maker``."""
    return name_in(names, user_id) if user_id is not None else maker


def record_of(dashboard: Dashboard, names: Names, makers: Makers = NO_MAKERS) -> Dict[str, Any]:
    """The dashboard's own record, as plain data; ``names`` holds the people who made and last changed it, ``makers``
    the keys and agents that did."""
    return {
        "id": str(dashboard.id),
        "title": dashboard.title,
        "described_as": dashboard.described_as,
        "audience": dashboard.audience,
        "made_by_auto": bool(dashboard.made_by_auto),
        "created_at": when(dashboard.created_at),
        "updated_at": when(dashboard.updated_at),
        "created_by_name": who(dashboard.created_by, names, makers.made_by),
        "updated_by_name": who(dashboard.updated_by, names, makers.changed_by),
    }


def by_you(row: PageDocument, caller: PageCaller) -> bool:
    """Whether the caller saved this version."""
    return caller.user_id is not None and row.created_by == caller.user_id


def can_approve(caller: PageCaller, saved_by: Optional[int], waits: bool,
                answerable: Tuple[str, ...] = ()) -> bool:
    """Whether the caller may approve the version that waits: one waits, changes need approval here, and the
    caller is a person who manages the workspace and did not save it. One a key or an agent saved is any other
    manager's to approve than the people ``answerable`` for it (``makers.may_approve_its_version``); one that names
    nobody as its author, or nobody answerable, is approved by none."""
    others = may_approve_its_version(answerable, caller.user_id) if saved_by is None else saved_by != caller.user_id
    return waits and needs_approval() and manages(caller) and caller.user_id is not None and others


def waiting_view(row: Optional[PageDocument], caller: PageCaller, names: Names,
                 makers: Makers = NO_MAKERS) -> Optional[Dict[str, Any]]:
    """``{version, by_you, created_at, note, saved_by_name}`` for the version that waits, or None."""
    if row is None:
        return None
    return {"version": str(row.id), "by_you": by_you(row, caller), "created_at": when(row.created_at),
            "note": row.note, "saved_by_name": who(row.created_by, names, makers.of_version(row.id))}


def version_of(row: PageDocument, caller: PageCaller, names: Names, makers: Makers = NO_MAKERS) -> Dict[str, Any]:
    """One version as the history lists it: its id, status, note, when it was saved, whether you saved it, who
    saved it and whether it can be gone back to."""
    return {"version": str(row.id), "status": row.status, "note": row.note, "created_at": when(row.created_at),
            "by_you": by_you(row, caller), "saved_by_name": who(row.created_by, names, makers.of_version(row.id)),
            "can_restore": row.status == PAGE_REPLACED}


def dashboard_answer(db: Session, caller: PageCaller, dashboard: Dashboard) -> Dict[str, Any]:
    """The dashboard as this caller reads it now (module docstring)."""
    rows = store.live_rows(db, key_of(dashboard))
    manager = manages(caller)
    waiting = rows.waiting if manager else None
    savers = (waiting.created_by,) if waiting is not None else ()
    names = people_names(db, dashboard.workspace_id, (dashboard.created_by, dashboard.updated_by, *savers))
    makers = makers_for(db, dashboard, *savers)
    return {
        "dashboard": record_of(dashboard, names, makers),
        "can_change": manager,
        "needs_approval": needs_approval(),
        "can_approve": waiting is not None and can_approve(caller, waiting.created_by, True,
                                                           makers.answerable_for(waiting.id)),
        "waiting": waiting_view(waiting, caller, names, makers) if manager else None,
        "document": plain(rows.shown.document) if rows.shown is not None else None,
        "shown_version": str(rows.shown.id) if rows.shown is not None else None,
        "catalogue": CATALOG_ID,
    }


__all__ = ["by_you", "can_approve", "dashboard_answer", "plain", "record_of", "version_of", "waiting_view", "when",
           "who"]
