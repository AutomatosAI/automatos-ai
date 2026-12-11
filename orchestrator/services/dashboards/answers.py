"""PRD-300 §5.8, §5.10: what the dashboard routes answer, as plain data.

* ``record_of``: the dashboard's own record (``id``, ``title``, ``described_as``, ``audience``, ``made_by_auto``,
  ``created_at``, ``updated_at``, ``created_by_name``, ``updated_by_name``).
* ``dashboard_answer``: a read's answer: the record, ``can_change``, ``needs_approval``, ``can_approve``, for a
  manager the version that waits (``waiting``, with ``saved_by_name``), the stored ``document`` of the shown
  version (None while none is shown) and ``catalogue`` (the catalog id). The feeds' data (``messages``) is added
  by the runtime's read.
* ``version_of``: one version as the history lists it, with ``saved_by_name`` and ``can_restore`` (true for a
  ``replaced`` version: going back to it saves its document again).
* ``can_approve``: a version waits, changes need approval here, and the caller is a manager who did not save it.

A name is ``names.people_names``'s: a person's display name in the workspace, or None. No answer carries a
person's id.

Nothing here writes.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PAGE_REPLACED, PageDocument
from services.a2ui_pages.catalogue import CATALOG_ID
from services.dashboards.access import key_of, manages, needs_approval
from services.dashboards.names import Names, name_in, people_names
from services.described_pages import store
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


def record_of(dashboard: Dashboard, names: Names) -> Dict[str, Any]:
    """The dashboard's own record, as plain data; ``names`` holds the people who made and last changed it."""
    return {
        "id": str(dashboard.id),
        "title": dashboard.title,
        "described_as": dashboard.described_as,
        "audience": dashboard.audience,
        "made_by_auto": bool(dashboard.made_by_auto),
        "created_at": when(dashboard.created_at),
        "updated_at": when(dashboard.updated_at),
        "created_by_name": name_in(names, dashboard.created_by),
        "updated_by_name": name_in(names, dashboard.updated_by),
    }


def by_you(row: PageDocument, caller: PageCaller) -> bool:
    """Whether the caller saved this version."""
    return caller.user_id is not None and row.created_by == caller.user_id


def can_approve(caller: PageCaller, saved_by: Optional[int], waits: bool) -> bool:
    """Whether the caller may approve the version that waits: one waits, changes need approval here, and the
    caller is a manager who did not save it (a version that names nobody as its author is approved by none)."""
    return (waits and needs_approval() and manages(caller) and caller.user_id is not None
            and saved_by is not None and saved_by != caller.user_id)


def waiting_view(row: Optional[PageDocument], caller: PageCaller, names: Names) -> Optional[Dict[str, Any]]:
    """``{version, by_you, created_at, note, saved_by_name}`` for the version that waits, or None."""
    if row is None:
        return None
    return {"version": str(row.id), "by_you": by_you(row, caller), "created_at": when(row.created_at),
            "note": row.note, "saved_by_name": name_in(names, row.created_by)}


def version_of(row: PageDocument, caller: PageCaller, names: Names) -> Dict[str, Any]:
    """One version as the history lists it: its id, status, note, when it was saved, whether you saved it, who
    saved it and whether it can be gone back to."""
    return {"version": str(row.id), "status": row.status, "note": row.note, "created_at": when(row.created_at),
            "by_you": by_you(row, caller), "saved_by_name": name_in(names, row.created_by),
            "can_restore": row.status == PAGE_REPLACED}


def dashboard_answer(db: Session, caller: PageCaller, dashboard: Dashboard) -> Dict[str, Any]:
    """The dashboard as this caller reads it now (module docstring)."""
    rows = store.live_rows(db, key_of(dashboard))
    manager = manages(caller)
    waiting = rows.waiting if manager else None
    names = people_names(db, dashboard.workspace_id, (dashboard.created_by, dashboard.updated_by,
                                                      waiting.created_by if waiting is not None else None))
    return {
        "dashboard": record_of(dashboard, names),
        "can_change": manager,
        "needs_approval": needs_approval(),
        "can_approve": can_approve(caller, waiting.created_by if waiting is not None else None,
                                   waiting is not None),
        "waiting": waiting_view(waiting, caller, names) if manager else None,
        "document": plain(rows.shown.document) if rows.shown is not None else None,
        "catalogue": CATALOG_ID,
    }


__all__ = ["by_you", "can_approve", "dashboard_answer", "plain", "record_of", "version_of", "waiting_view", "when"]
