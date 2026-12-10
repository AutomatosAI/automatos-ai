"""PRD-300 §5.8, §5.10: what the dashboard routes answer, as plain data.

* ``record_of``: the dashboard's own record (``id``, ``title``, ``described_as``, ``audience``, ``made_by_auto``,
  ``created_at``, ``updated_at``).
* ``dashboard_answer``: a read's answer: the record, ``can_change``, ``needs_approval``, for a manager the version
  that waits (``waiting``), the stored ``document`` of the shown version (None while none is shown) and
  ``catalogue`` (the catalog id). The feeds' data (``messages``) is added by the runtime's read.
* ``version_of``: one version as the history lists it.

Nothing here writes.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PageDocument
from services.a2ui_pages.catalogue import CATALOG_ID
from services.dashboards.access import key_of, manages, needs_approval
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


def record_of(dashboard: Dashboard) -> Dict[str, Any]:
    """The dashboard's own record, as plain data."""
    return {
        "id": str(dashboard.id),
        "title": dashboard.title,
        "described_as": dashboard.described_as,
        "audience": dashboard.audience,
        "made_by_auto": bool(dashboard.made_by_auto),
        "created_at": when(dashboard.created_at),
        "updated_at": when(dashboard.updated_at),
    }


def by_you(row: PageDocument, caller: PageCaller) -> bool:
    """Whether the caller saved this version."""
    return caller.user_id is not None and row.created_by == caller.user_id


def waiting_view(row: Optional[PageDocument], caller: PageCaller) -> Optional[Dict[str, Any]]:
    """``{version, by_you, created_at, note}`` for the version that waits, or None."""
    if row is None:
        return None
    return {"version": str(row.id), "by_you": by_you(row, caller), "created_at": when(row.created_at),
            "note": row.note}


def version_of(row: PageDocument, caller: PageCaller) -> Dict[str, Any]:
    """One version as the history lists it: its id, status, note, when it was saved and whether you saved it."""
    return {"version": str(row.id), "status": row.status, "note": row.note, "created_at": when(row.created_at),
            "by_you": by_you(row, caller)}


def dashboard_answer(db: Session, caller: PageCaller, dashboard: Dashboard) -> Dict[str, Any]:
    """The dashboard as this caller reads it now (module docstring)."""
    rows = store.live_rows(db, key_of(dashboard))
    manager = manages(caller)
    return {
        "dashboard": record_of(dashboard),
        "can_change": manager,
        "needs_approval": needs_approval(),
        "waiting": waiting_view(rows.waiting, caller) if manager else None,
        "document": plain(rows.shown.document) if rows.shown is not None else None,
        "catalogue": CATALOG_ID,
    }


__all__ = ["by_you", "dashboard_answer", "plain", "record_of", "version_of", "waiting_view", "when"]
