"""Activity feed handler for PlatformActionExecutor."""

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.activity_key_view import feed_as_a_key_reads
from modules.tools.discovery.read_bounds import bounded_whole_number

logger = logging.getLogger(__name__)


def _reader(params: Dict[str, Any]) -> Optional[int]:
    """The person the call is made for: ``_driving_user_id``, which the platform executor injects (and strips
    from what the model wrote) for this action; None for a call made for no one."""
    reader = params.get("_driving_user_id")
    return reader if isinstance(reader, int) and not isinstance(reader, bool) else None


@feed_as_a_key_reads  # PRD-299 US-301: a key reads the kinds its scopes open, a chat by its title
async def get_activity_feed(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Unified activity feed -- chats, recipe runs, routines.

    Its chats are the asker's own and the workspace's visitor conversations; a call made for no one gets
    the visitor conversations alone (``services.activity_chat_reader``).
    """
    from services.activity_service import ActivityService

    period = params.get("period", "7d")
    type_csv = params.get("type", "")
    types = [t.strip() for t in type_csv.split(",") if t.strip()] if type_csv else None
    limit = bounded_whole_number(params.get("limit"), 20, 50)

    service = ActivityService(db, workspace_id)
    feed = service.get_feed(types=types, period=period, limit=limit, reader_id=_reader(params))

    return {
        "success": True,
        "period": period,
        "items": feed.get("items", []),
        "total": feed.get("total", 0),
        "message": f"Showing {len(feed.get('items', []))} activities from the last {period}.",
    }
