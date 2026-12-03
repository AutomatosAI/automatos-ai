"""The rows of ``page_documents``: a workspace's own versions of one page (PRD-288 §11.6, D41).

Every save is a new row, and no row is ever deleted here: the one shown has status ``shown``, the one
that waits for approval ``waiting``, and the earlier ones ``replaced``, ``withdrawn`` or ``refused``, with
who decided and when. Each function works on one page of one owner in one workspace (``PageKey``), and
every query is filtered by that workspace.

Two partial unique indexes allow at most one ``shown`` and one ``waiting`` row for a page. So a change
retires the old row and flushes before it adds or promotes the new one, and it first locks the page's
live rows ``FOR UPDATE`` (``locked_live_rows``), so two saves at once run one after the other. Two first
saves of a page that has no row yet have nothing to lock: the second one's insert meets the first's row
in the unique index, and it is ``PageRaced`` (the caller answers 409; nothing is stored).

Nothing here commits: the route, or Auto's tool, commits once.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Tuple

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Query, Session

from core.models.module_host import PAGE_OWNER_MODULE, PAGE_SHOWN, PAGE_WAITING, PageDocument

logger = logging.getLogger(__name__)

LIVE_STATUSES = (PAGE_SHOWN, PAGE_WAITING)


class PageRaced(Exception):
    """Another change to the same page was stored at the same moment; nothing of this one was stored."""


@dataclass(frozen=True)
class PageKey:
    """One page of one owner in one workspace: whose rows a function reads or changes."""

    workspace_id: Any
    owner_id: str
    page_id: str
    owner_kind: str = PAGE_OWNER_MODULE


@dataclass(frozen=True)
class LiveRows:
    """The page's row that is shown and the one that waits, each None when there is none."""

    shown: Optional[PageDocument]
    waiting: Optional[PageDocument]


def _now() -> datetime:
    """The time now, from the clock: rows made in one transaction still keep their order."""
    return datetime.now(timezone.utc)


def _rows(db: Session, key: PageKey) -> Query:
    """Every row of the page, in its own workspace only."""
    return db.query(PageDocument).filter(
        PageDocument.workspace_id == key.workspace_id,
        PageDocument.owner_kind == key.owner_kind,
        PageDocument.owner_id == key.owner_id,
        PageDocument.page_id == key.page_id,
    )


def _split(rows: Tuple[PageDocument, ...]) -> LiveRows:
    """The shown and the waiting row among ``rows``."""
    shown = next((row for row in rows if row.status == PAGE_SHOWN), None)
    waiting = next((row for row in rows if row.status == PAGE_WAITING), None)
    return LiveRows(shown=shown, waiting=waiting)


def live_rows(db: Session, key: PageKey) -> LiveRows:
    """The page's shown and waiting rows, read without a lock (for answering a read)."""
    return _split(tuple(_rows(db, key).filter(PageDocument.status.in_(LIVE_STATUSES)).all()))


def locked_live_rows(db: Session, key: PageKey) -> LiveRows:
    """The page's shown and waiting rows, locked ``FOR UPDATE`` until the transaction ends and read again,
    so a second change of the same page waits for this one and then sees what it did."""
    rows = (_rows(db, key).filter(PageDocument.status.in_(LIVE_STATUSES))
            .order_by(PageDocument.id).with_for_update().populate_existing().all())
    return _split(tuple(rows))


def history(db: Session, key: PageKey) -> Tuple[PageDocument, ...]:
    """Every row of the page, oldest first: the whole history, kept."""
    return tuple(_rows(db, key).order_by(PageDocument.created_at, PageDocument.id).all())


def row_by_id(db: Session, key: PageKey, row_id: Any) -> Optional[PageDocument]:
    """The page's row with ``row_id``, in its own workspace; None for any other."""
    return _rows(db, key).filter(PageDocument.id == row_id).first()


def add_row(db: Session, key: PageKey, *, document: Mapping[str, Any], default_digest: str, status: str,
            note: Optional[str], created_by: Optional[int]) -> PageDocument:
    """A new row for the page, flushed. Retire the row it replaces first (``retire``). ``PageRaced`` when
    another change of the page was stored at the same moment."""
    row = PageDocument(workspace_id=key.workspace_id, owner_kind=key.owner_kind, owner_id=key.owner_id,
                       page_id=key.page_id, document=dict(document), default_digest=default_digest,
                       status=status, note=note, created_by=created_by, created_at=_now())
    db.add(row)
    _flush(db, key)
    return row


def retire(db: Session, row: PageDocument, status: str, *, decided_by: Optional[int]) -> PageDocument:
    """Mark ``row`` ``replaced``, ``withdrawn`` or ``refused``, with who decided and when; flushed, so the
    unique index sees it before a new row takes its place."""
    row.status, row.decided_by, row.decided_at = status, decided_by, _now()
    db.flush()
    return row


def promote(db: Session, key: PageKey, row: PageDocument, *, decided_by: Optional[int]) -> PageDocument:
    """Show the waiting ``row``, with who approved it and when; flushed. Retire the shown row first."""
    row.status, row.decided_by, row.decided_at = PAGE_SHOWN, decided_by, _now()
    _flush(db, key)
    return row


def _flush(db: Session, key: PageKey) -> None:
    """Flush; a row the unique indexes refuse is ``PageRaced`` (the caller rolls back)."""
    try:
        db.flush()
    except IntegrityError as error:
        logger.warning("[described-pages] two changes of page %s of %s at once; the second is refused",
                       key.page_id, key.owner_id)
        raise PageRaced(key.page_id) from error


__all__ = [
    "LIVE_STATUSES", "LiveRows", "PageKey", "PageRaced", "add_row", "history", "live_rows", "locked_live_rows",
    "promote", "retire", "row_by_id",
]
