"""PRD-300 dashboards review (LV-9): a tool feed the timer stopped after its failures, told to the managers once.

``feed_claims.schedule_after`` stops a tool feed whose runs failed ``config.DASHBOARD_FEED_STOP_AFTER_FAILURES``
times in a row (or more, when a refresh came during the run that reached the limit, or the limit was lowered).
``feed_claims.settle_run`` says when the run it stored stopped a feed that did not show a stop before, and only
then the timer asks ``stop_notice`` for the notice and sends it, whether the run was stored as it was or as
``NOT_STORED_SENTENCE``. So the managers hear of a stop once: a refresh that runs a stopped feed again and fails
again stops it with one failure more and says nothing; a good run sets failures back to 0, so a later stop is told
again.

The notice goes the way a dashboard's alert goes (``telemetry.alert_handoff``): to each active member who may
manage the workspace, through the ``NotificationDispatcher``, as ``FEED_STOPPED_EVENT``, linked to the dashboard.
Its words are core's own: the feed's key and the dashboard's title, never what the app answered.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard, DashboardFeedValue
from services.dashboards.feed_claims import Claimed, is_stopped

logger = logging.getLogger(__name__)

FEED_STOPPED_EVENT = "dashboard_feed_stopped"
LINK_TYPE = "dashboard"
NOTICE_STATUS = "warning"
TITLE = "A feed of {dashboard} stopped"
MESSAGE = ("The feed {key} of the dashboard {dashboard} failed {failures} times in a row, so it is no longer run on "
           "its timer. Its tile shows the last data it had. Refresh the dashboard to run it again, or change what "
           "it reads.")


@dataclass(frozen=True)
class StopNotice:
    """Who to tell that a feed stopped, and what: the workspace, the dashboard, the managers' ids, title, message."""

    workspace_id: Any
    dashboard_id: Any
    recipients: Tuple[int, ...]
    title: str
    message: str


def stop_notice(db: Session, item: Claimed) -> Optional[StopNotice]:
    """The notice that the feed stopped, when its row is still stopped and for the same definition, else None.
    Asked only when ``feed_claims.settle_run`` said the run just stored stopped it (module docstring). Writes
    nothing."""
    from services.dashboards.telemetry.alert_handoff import active_workspace_managers

    row = (db.query(DashboardFeedValue)
           .filter(DashboardFeedValue.workspace_id == item.workspace_id,
                   DashboardFeedValue.dashboard_id == item.dashboard_id,
                   DashboardFeedValue.feed_key == item.feed.key)
           .first())
    if row is None or row.definition_digest != item.feed.digest or not is_stopped(row):
        return None
    dashboard = db.get(Dashboard, item.dashboard_id)
    title = dashboard.title if dashboard is not None else str(item.dashboard_id)
    said = {"dashboard": title, "key": item.feed.key, "failures": int(row.failures)}
    return StopNotice(workspace_id=item.workspace_id, dashboard_id=item.dashboard_id,
                      recipients=tuple(active_workspace_managers(db, item.workspace_id)),
                      title=TITLE.format(**said), message=MESSAGE.format(**said))


async def tell_managers(notice: StopNotice) -> None:
    """Send the notice to each recipient through the dispatcher, on a session of its own, closed after."""
    from core.database.database import SessionLocal
    from core.services.notification_dispatcher import NotificationDispatcher

    db = SessionLocal()
    try:
        dispatcher = NotificationDispatcher(db, notice.workspace_id)
        for user_id in notice.recipients:
            await dispatcher.dispatch(event_type=FEED_STOPPED_EVENT, title=notice.title, message=notice.message,
                                      link_type=LINK_TYPE, link_id=str(notice.dashboard_id), status=NOTICE_STATUS,
                                      user_id=user_id)
    finally:
        db.close()


__all__ = ["FEED_STOPPED_EVENT", "MESSAGE", "StopNotice", "TITLE", "stop_notice", "tell_managers"]
