"""PRD-316: a change is written out and waits for a signature, so the people who approve things are told.

It is the ``approval_pending`` notice every other approval card sends, linked to the card. Tapping it opens the
change; no button in a notification, a chat or a phone can approve it.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from services.changes import states
from services.notification_events.soon import send_soon

logger = logging.getLogger(__name__)

EVENT_TYPE = "approval_pending"
TITLE = "A change to {resource} needs your signature"
MESSAGE = "{ticket}: {template}, {risk} risk. Open it in Automatos to read the exact change and sign it."


def announce(change: Any) -> None:
    """Tell the approvers about a change that has just been drafted; nothing for one in any other state."""
    if change.state != states.DRAFTED or change.approval_grant_id is None:
        return
    asked = change.asked
    notice = {
        "event_type": EVENT_TYPE, "title": TITLE.format(resource=asked["resource"]),
        "message": MESSAGE.format(ticket=asked["ticket"], template=asked["template"], risk=change.risk),
        "link_type": "approval_grant", "link_id": str(change.approval_grant_id), "status": "action_required",
    }
    send_soon(_dispatch(str(change.workspace_id), notice), what="change to sign")


async def _dispatch(workspace_id: str, notice: Dict[str, Any]) -> None:
    """Send the notice on a session of its own: the change is already committed, whatever happens here."""
    from core.database.database import SessionLocal
    from core.services.notification_dispatcher import NotificationDispatcher

    db = SessionLocal()
    try:
        await NotificationDispatcher(db, workspace_id).dispatch(**notice)
        db.commit()
    except Exception:  # noqa: BLE001 -- a notice never undoes the change it is about
        logger.exception("[changes] the notice of a change to sign was not sent")
        db.rollback()
    finally:
        db.close()
