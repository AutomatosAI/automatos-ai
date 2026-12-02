"""PRD-286 Wave 5 (US-505, decision D5): the owner is told once when an app's sign-in expires.

``expired_connections.mark_expired`` calls ``notify_expired`` only for the change from ``active``
to ``expired``, so the three detectors never send three. One ``app_sign_in_expired`` notification
goes out through the platform's ``NotificationDispatcher``, the way a social post waiting for
approval does (``modules/socials/notify.py``):

* the bell entry names the app, is marked as needing action (``action_required``, as an approval
  is) and links to it: ``link_type='app_connection'``, ``link_id`` the app's name in lower case;
  the bell opens ``/tools?app=<link_id>``;
* the event is in the ``needs_answer`` push type (``services/push/payload.py``), so each person's
  switch for that type governs the phone.

A notification is a courtesy, never part of the write: it runs after the status is committed,
on its own session, and a failure is logged, never raised into the detector.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional, Set

logger = logging.getLogger(__name__)

EVENT_TYPE = "app_sign_in_expired"
LINK_TYPE = "app_connection"
STATUS = "action_required"
TITLE = "{app}'s sign-in has expired"
MESSAGE = "Reconnect {app} on Tools & Integrations so its agents can use it again."

# Scheduled dispatches, held until done so the loop does not drop them.
_PENDING: Set["asyncio.Task[None]"] = set()


def _default_session_factory() -> Callable[[], Any]:
    from core.database.database import SessionLocal

    return SessionLocal


def _shown(db: Any, app: str) -> str:
    """The app's display name from the catalogue, else its name in words ('GOOGLE_DRIVE' → 'Google Drive')."""
    from core.models.composio_cache import ComposioAppCache

    named = db.query(ComposioAppCache.display_name).filter(ComposioAppCache.app_name == app).scalar()
    return str(named).strip() if named and str(named).strip() else app.replace("_", " ").title()


async def dispatch_expired(workspace_id: Any, app_name: str, *,
                           session_factory: Optional[Callable[[], Any]] = None) -> None:
    """Send the one ``app_sign_in_expired`` notification for the app, on its own session; one
    commit. Never raises: a failure is logged. The dispatcher never commits: closing the session
    without this commit would roll the bell row back."""
    from core.services.notification_dispatcher import NotificationDispatcher

    app = (app_name or "").upper()
    try:
        db = (session_factory or _default_session_factory())()
    except Exception:
        logger.exception("[EXPIRED] no session for the notice of %s in workspace %s", app, workspace_id)
        return
    try:
        shown = _shown(db, app)
        await NotificationDispatcher(db, str(workspace_id)).dispatch(
            event_type=EVENT_TYPE, title=TITLE.format(app=shown), message=MESSAGE.format(app=shown),
            link_type=LINK_TYPE, link_id=app.lower(), status=STATUS,
        )
        db.commit()
    except Exception:
        logger.exception("[EXPIRED] the notice of %s in workspace %s was not sent", app, workspace_id)
        db.rollback()
    finally:
        db.close()


def notify_expired(workspace_id: Any, app_name: str) -> None:
    """Send the notice without holding up the caller: on the running loop as a tracked task, or
    inline when there is none (a thread: the webhook's, the executor's check, the daily check).
    Never raises."""
    coro = dispatch_expired(workspace_id, app_name)
    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(coro)
            return
        task = loop.create_task(coro)
        _PENDING.add(task)
        task.add_done_callback(_PENDING.discard)
    except Exception:
        coro.close()
        logger.exception("[EXPIRED] the notice of %s in workspace %s could not be scheduled", app_name, workspace_id)


__all__ = ["EVENT_TYPE", "LINK_TYPE", "MESSAGE", "STATUS", "TITLE", "dispatch_expired", "notify_expired"]
