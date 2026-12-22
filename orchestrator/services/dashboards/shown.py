"""PRD-300 §5.7, §5.8: a dashboard's shown version, and its feeds as the runtime reads them.

A stored document passed every check when it was saved, but a setting can change since (the shortest ``every``,
say), so each feed's definition is checked again alone when it is read (``checked_feed``): one that no longer
passes is its own refusal sentence, and the other feeds are not touched by it.

* ``shown_document``: the stored document of a dashboard's shown version, or None.
* ``feeds_by_key``: each feed a document declares, by key: a ``Feed``, or the ``FeedRefused`` sentence.
* ``shown_documents``: the shown documents of many dashboards at once, for the timer (any workspace), keyed by
  ``(workspace_id, dashboard id as text)``.

Nothing here writes.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, FrozenSet, Iterable, Optional, Tuple, Union

from sqlalchemy.orm import Session

from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_SHOWN, PageDocument
from services.a2ui_pages.document import feeds_of
from services.dashboards.access import DASHBOARD_PAGE, dashboard_key
from services.dashboards.feeds.definition import Feed, checked_feed
from services.dashboards.feeds.errors import FeedRefused
from services.page_documents import store

logger = logging.getLogger(__name__)

FeedOrRefusal = Union[Feed, str]


def shown_document(db: Session, workspace_id: Any, dashboard_id: Any) -> Optional[Dict[str, Any]]:
    """The stored document of the dashboard's shown version, or None while none is shown."""
    shown = store.live_rows(db, dashboard_key(workspace_id, dashboard_id)).shown
    return dict(shown.document) if shown is not None else None


def feeds_by_key(document: Optional[Dict[str, Any]]) -> Dict[str, FeedOrRefusal]:
    """Each feed the document declares, in its order: a checked ``Feed``, or the sentence of its refusal."""
    found: Dict[str, FeedOrRefusal] = {}
    for key, definition in feeds_of(document or {}).items():
        try:
            found[key] = checked_feed(key, definition)
        except FeedRefused as refused:
            logger.warning("[dashboards] the stored feed %s no longer passes its check: %s", key, refused.message)
            found[key] = refused.message
    return found


def checked_only(feeds: Dict[str, FeedOrRefusal]) -> Tuple[Feed, ...]:
    """The feeds that passed their check, in their order."""
    return tuple(feed for feed in feeds.values() if isinstance(feed, Feed))


def shown_digests(db: Session, workspace_id: Any, dashboard_id: Any) -> FrozenSet[str]:
    """The digests of the feeds the dashboard's shown version holds that pass their check; none while none is
    shown. A save leaves these feeds as they are (``feeds.definition.check_new_alerts``)."""
    feeds = checked_only(feeds_by_key(shown_document(db, workspace_id, dashboard_id)))
    return frozenset(feed.digest for feed in feeds)


def shown_documents(db: Session, dashboard_ids: Iterable[Any]) -> Dict[Tuple[Any, str], Dict[str, Any]]:
    """The shown documents of ``dashboard_ids``, by ``(workspace_id, dashboard id as text)``: a dashboard with
    none shown is not in it."""
    owners = sorted({str(dashboard_id) for dashboard_id in dashboard_ids})
    if not owners:
        return {}
    rows = (db.query(PageDocument)
            .filter(PageDocument.owner_kind == PAGE_OWNER_DASHBOARD, PageDocument.page_id == DASHBOARD_PAGE,
                    PageDocument.status == PAGE_SHOWN, PageDocument.owner_id.in_(owners))
            .all())
    return {(row.workspace_id, row.owner_id): dict(row.document) for row in rows}


__all__ = ["FeedOrRefusal", "checked_only", "feeds_by_key", "shown_document", "shown_documents"]
