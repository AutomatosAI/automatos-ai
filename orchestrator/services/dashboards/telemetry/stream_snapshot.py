"""PRD-300 dashboards review (LV-12, LV-13): a live stream's first frame, and its end when the server stops.

**The snapshot.** A stream's frame numbers are one worker's own, so a tab that reconnects to another worker could
skip or repeat frames by its ``Last-Event-ID``. Instead each stream starts with a snapshot: one ``updateDataModel``
at ``/feeds`` holding the stored state of every live (datasource) feed of the dashboard's shown version
(``snapshot_message``), sent with no ``id``, so the tab is right whichever worker it lands on and its frame count
is left as it was. Each state is the one the ticker pushes (``feed_states.tool_state``); a live feed's state is the
same for every viewer. The page merges it over its other feeds (``mergeStreamFeeds``), and frames that follow
replace one feed's state each.

**The end.** uvicorn waits for open responses before it stops, and an open stream never ends by itself, so a
deploy waited on every open tab. ``install_stream_drain`` chains a handler onto the process's SIGTERM and SIGINT:
the signal still reaches the server's own handler, and first every open stream of this worker is ended
(``DashboardStreamHub.end_streams``), so its response completes and the tab reconnects, to the next server, with
a snapshot. Installed once per process, from the main thread, by the telemetry ticker's start.
"""
from __future__ import annotations

import asyncio
import json
import logging
import signal
import threading
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import DashboardFeedValue
from services.a2ui_pages.catalogue import FEEDS_ROOT
from services.a2ui_pages.document import dashboard_surface_id, data_model_update
from services.dashboards.feed_states import datasource_sources, tool_state
from services.dashboards.feeds.definition import KIND_DATASOURCE, Feed
from services.dashboards.shown import feeds_by_key, shown_document

logger = logging.getLogger(__name__)

FEEDS_PATH = "/" + FEEDS_ROOT
SNAPSHOT_EVENT = "updateDataModel"
DRAIN_SIGNALS = (signal.SIGTERM, signal.SIGINT)
Handler = Callable[[int, Any], None]


def snapshot_message(db: Session, workspace_id: Any, dashboard_id: Any, now: datetime) -> Optional[Dict[str, Any]]:
    """One ``updateDataModel`` at ``/feeds`` with every live feed's stored state, or None when the shown version has
    none (or nothing is shown). Writes nothing."""
    feeds = [feed for feed in feeds_by_key(shown_document(db, workspace_id, dashboard_id)).values()
             if isinstance(feed, Feed) and feed.kind == KIND_DATASOURCE]
    if not feeds:
        return None
    rows = {row.feed_key: row for row in db.query(DashboardFeedValue).filter(
        DashboardFeedValue.workspace_id == workspace_id, DashboardFeedValue.dashboard_id == dashboard_id,
        DashboardFeedValue.feed_kind == KIND_DATASOURCE)}
    sources = datasource_sources(db, workspace_id, feeds)
    states = {feed.key: tool_state(rows.get(feed.key), feed, sources[feed.key], now) for feed in feeds}
    return data_model_update(dashboard_surface_id(dashboard_id), FEEDS_PATH, states)


def snapshot_sse(message: Dict[str, Any]) -> str:
    """The snapshot as one SSE frame, with no ``id`` (module docstring)."""
    body = json.dumps({"messages": [message]}, separators=(",", ":"), default=str)
    return f"event: {SNAPSHOT_EVENT}\ndata: {body}\n\n"


def _chained(previous: Any, on_drain: Callable[[], None], loop: asyncio.AbstractEventLoop) -> Handler:
    """A signal handler that ends this worker's streams on the loop, then hands the signal to ``previous``: called
    when it is a handler, the default action when it was the default, nothing more when it was ignored."""

    def handler(signum: int, frame: Any) -> None:
        loop.call_soon_threadsafe(on_drain)
        if callable(previous):
            previous(signum, frame)
        elif previous == signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

    return handler


def install_stream_drain(on_drain: Callable[[], None], loop: asyncio.AbstractEventLoop) -> bool:
    """Chain ``on_drain`` onto SIGTERM and SIGINT (module docstring). False, and nothing installed, off the main
    thread, where Python allows no signal handler."""
    if threading.current_thread() is not threading.main_thread():
        logger.info("[dashboards] live streams are not ended on a stop signal: not on the main thread")
        return False
    for signum in DRAIN_SIGNALS:
        signal.signal(signum, _chained(signal.getsignal(signum), on_drain, loop))
    return True


__all__ = ["DRAIN_SIGNALS", "SNAPSHOT_EVENT", "install_stream_drain", "snapshot_message", "snapshot_sse"]
