"""PRD-300 dashboards review (LV-10): a datasource's purge is pushed to the dashboards that read it.

Disabling, changing or deleting a datasource clears its feeds' rows (``datasources._purge_dependent_cache``): no
data, and ``pending``, ``unavailable`` or ``not_connected`` with a sentence. Open tabs only learn of a row from a
frame, so after the change commits, the route calls ``publish_purge``: each dashboard whose shown version reads the
datasource gets one ``updateDataModel`` frame per such feed, at ``/feeds/<key>``, holding the feed's state as stored
now (``ticker.build_feed_updates``, the frame the ticker sends), so its tile stops showing the old figures as
fresh. The frames go through the stream hub as the ticker's do (in-process, and through Redis when it is set).

Pushing is best effort after the change is stored: a failure is logged and answers False, and the page still reads
the stored state on its next read.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from services.dashboards.feed_rows import utc_now
from services.dashboards.feed_run import DbWork
from services.dashboards.feeds.definition import Feed
from services.dashboards.shown import feeds_by_key, shown_documents

logger = logging.getLogger(__name__)

Frame = Tuple[Any, Dict[str, Any]]


def purged_frames(db: Session, workspace_id: Any, datasource_id: str, now: datetime) -> List[Frame]:
    """``(dashboard id, frame)`` for each shown feed of the workspace that reads ``datasource_id``. Writes nothing."""
    from services.dashboards.telemetry.datasources import _dependent_feeds
    from services.dashboards.telemetry.ticker import build_feed_updates

    _dependents, pairs = _dependent_feeds(db, workspace_id, str(datasource_id), include_waiting=False)
    keys_of: Dict[Any, List[str]] = {}
    for dashboard_id, key in pairs:
        keys_of.setdefault(dashboard_id, []).append(key)
    documents = shown_documents(db, keys_of)
    frames: List[Frame] = []
    for dashboard_id, keys in keys_of.items():
        feeds = feeds_by_key(documents.get((workspace_id, str(dashboard_id))))
        checked = [feed for key, feed in feeds.items() if key in keys and isinstance(feed, Feed)]
        frames.extend((dashboard_id, message)
                      for message in build_feed_updates(db, workspace_id, dashboard_id, checked, now))
    return frames


async def publish_purge(workspace_id: Any, datasource_id: Any, *, db_work: Optional[DbWork] = None,
                        hub: Optional[Any] = None) -> bool:
    """Push the stored state of every shown feed that reads the datasource (module docstring); False, logged, when
    it could not be pushed."""
    from services.dashboards.feed_scheduler import own_session_work
    from services.dashboards.telemetry.stream_hub import get_dashboard_stream_hub

    stream_hub = hub or get_dashboard_stream_hub()
    try:
        frames = await (db_work or own_session_work)(purged_frames, workspace_id, str(datasource_id), utc_now())
        for dashboard_id, message in frames:
            await stream_hub.publish(workspace_id, dashboard_id, message)
    except Exception:  # logged: the change is stored, and the page reads it on its next read
        logger.exception("[dashboards] the change of datasource %s could not be pushed to open dashboards",
                         datasource_id)
        return False
    return True


__all__ = ["publish_purge", "purged_frames"]
