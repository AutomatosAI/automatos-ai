"""Scheduled work that nothing can pay for says so (PRD-319 US-104).

The three timers (Playbook schedules, scheduled tasks and check-ins) ask :func:`background_allowed_or_say` in
place of the credit rule itself. It answers as the rule does, and the first refusal of an outage sends the
workspace one notice. What may be paid for is the rule's alone (``services.credits.routing``).

The memory is the process's own, ready again once any timer finds the work allowed, which also marks the
workspace's unread notice read: it is no longer true. A process that has not told the workspace (another web worker,
or one just started) sends nothing while the notice is still unread. If a restart during an outage loses the memory
and the old notice stays unread, the next outage may send nothing.
"""
from __future__ import annotations

import logging
from typing import Any, Set

from sqlalchemy import text

logger = logging.getLogger(__name__)

EVENT_TYPE = "scheduled_work_unpaid"
TITLE = "Scheduled work is not running"
TRIAL_REASON = "The trial pays for work you start, not for timers."
USED_UP_REASON = "Your credits are used up, so timers do not run."
CAP_REASON = "This workspace has reached its monthly credit limit, so timers do not run."
OWN_KEY_WAY_OUT = "Add your own AI key in Settings > Models."

# The predicate of ix_notifications_unread_ws (alembic prd128), so the read is one indexed probe.
_UNREAD = text(
    "SELECT 1 FROM notifications WHERE workspace_id = CAST(:ws AS uuid) AND event_type = :event "
    "AND read_at IS NULL AND dismissed_at IS NULL LIMIT 1")

_MARK_READ = text(
    "UPDATE notifications SET read_at = NOW() WHERE workspace_id = CAST(:ws AS uuid) AND event_type = :event "
    "AND read_at IS NULL AND dismissed_at IS NULL")

# One sender for a workspace at a time, held until its notice is committed. It does not wait for another worker's.
_SENDING = text("SELECT pg_try_advisory_xact_lock(hashtext(:event), hashtext(:ws))")

# The workspaces already told of the outage they are in.
_told: Set[str] = set()
# Those whose notice, this worker's or another's, is still to be marked read once the work is allowed.
_to_clear: Set[str] = set()


def background_allowed_or_say(db: Any, workspace_id: Any) -> bool:
    """``services.credits.routing.background_allowed``, and a notice when a workspace's timers stop.

    A check that fails raises as before, for the caller to let the work run. A notice that fails is logged and
    tried again at the next refusal; it never changes the answer.
    """
    from services.credits.routing import background_allowed

    allowed = background_allowed(db, workspace_id)
    if allowed:
        _told.discard(str(workspace_id))
        _clear(str(workspace_id))
    else:
        _say_once(str(workspace_id))
    return allowed


def _clear(workspace_id: str) -> None:
    """Marks the notice read, once, if there is one to clear: any other allowed run costs nothing."""
    if workspace_id in _to_clear and _mark_read(workspace_id):
        _to_clear.discard(workspace_id)


def _mark_read(workspace_id: str) -> bool:
    """The outage is over: its notice, if still unread, is marked read, in a session of its own. False when that
    failed, for the next allowed check to try again."""
    try:
        from core.database.database import SessionLocal

        db = SessionLocal()
        try:
            db.execute(_MARK_READ, {"ws": workspace_id, "event": EVENT_TYPE})
            db.commit()
            return True
        finally:
            db.close()
    except Exception:  # noqa: BLE001 — a notice never stops or starts a run
        logger.exception("[unpaid-work] the notice for workspace %s was not marked read", workspace_id)
        return False


def _say_once(workspace_id: str) -> None:
    if workspace_id in _told:
        return
    try:
        from core import editions
        from services.notification_events.soon import send_soon

        if not editions.current().billing:
            return
        _told.add(workspace_id)
        _to_clear.add(workspace_id)
        send_soon(_send(workspace_id), what=EVENT_TYPE)
    except Exception:  # noqa: BLE001 — a notice never stops or starts a run
        _told.discard(workspace_id)
        logger.exception("[unpaid-work] the notice for workspace %s was not sent", workspace_id)


async def _send(workspace_id: str) -> None:
    """Writes the notice in a session of its own and commits it: the dispatcher does not."""
    try:
        from core.database.database import SessionLocal
        from core.services.notification_dispatcher import NotificationDispatcher

        db = SessionLocal()
        try:
            if not db.execute(_SENDING, {"ws": workspace_id, "event": EVENT_TYPE}).scalar():
                _told.discard(workspace_id)  # another worker is sending it: look again at the next refusal
                return
            if db.execute(_UNREAD, {"ws": workspace_id, "event": EVENT_TYPE}).first():
                return
            sent = await NotificationDispatcher(db, workspace_id).dispatch(
                event_type=EVENT_TYPE, title=TITLE, message=_message(db, workspace_id),
                link_type="model_key", status="warning",
            )
            db.commit()
        finally:
            db.close()
        if workspace_id not in _told:  # the credit came back while this was being sent
            _to_clear.add(workspace_id)
            _clear(workspace_id)
        elif sent.get("undelivered"):
            _told.discard(workspace_id)
    except Exception:  # noqa: BLE001 — a notice never stops or starts a run
        _told.discard(workspace_id)
        logger.exception("[unpaid-work] the notice for workspace %s was not sent", workspace_id)


def _message(db: Any, workspace_id: str) -> str:
    """Why the timers stopped, and the way out this install has."""
    from core.llm.key_resolver import own_keys_readable

    reason = _reason(db, workspace_id)
    return f"{reason} {OWN_KEY_WAY_OUT}" if own_keys_readable() else reason


def _reason(db: Any, workspace_id: str) -> str:
    from services.credits.routing import can_pay, workspace_funding

    if can_pay(workspace_funding(db, workspace_id, background=True), 1):
        return CAP_REASON  # the credits are there: only a product's monthly cap stops it
    if can_pay(workspace_funding(db, workspace_id), 1):
        return TRIAL_REASON
    return USED_UP_REASON
