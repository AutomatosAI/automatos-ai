"""A room's Watch, checked later under the room's rule (PRD-289 §5.3, §5.11).

Each seam below changes nothing for a Watch that is no room's (``services.rooms.watches.is_a_rooms_watch``):

* **The check** (``checked_in_its_room``, on ``WatchTicker._check_watch``): the room's re-check first
  (``watches.why_the_watch_does_not_run``). When it fails, the Watch is closed on the cancel path with the reason,
  the decision step does not run, and the agent says so in the room while it is still a member there. When it
  passes, the whole check runs under the room's mark, ``later`` set, and ``core.read_only_call.reading_only()``,
  as a check-in's calls do: what it reads keeps no side record of its own (a search's log row, a document's
  ``last_accessed``); its verdict, events and post are no such record and are written as before.
* **The cancelled report** (``said_in_its_room``, on ``watch_service._say_cancelled_in_chat``): the same re-check,
  and the report is said under the room's mark. A producer may call it from inside another room's turn: the
  room's mark is set for the report alone, and the outer mark is back afterwards (``room_turn`` resets it).
* **Its notices** (``told_in_its_room_only``, on ``watch_notifications.dispatch_watch_notification``): a room's
  Watch rings no bell, and so sends no push, Telegram or Slack message (all of them leave the
  ``NotificationDispatcher``); its verdicts, actions and escalations are posted into the room alone.
* **No work from a later run** (``no_rerun_in_a_later_run``, ``no_action_in_a_later_run``,
  ``no_escalation_in_a_later_run``): in a room's later run a Playbook re-run, a Mission action, a ticket re-run and
  an escalation do nothing, say why, and park no grant, card or status change.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Optional

from core.read_only_call import reading_only
from core.security.room_turn import in_a_later_room_run, room_turn

logger = logging.getLogger(__name__)

ORIGIN = "watcher"
LINK = "watch"
POSTED = ("watch_verdict", "watch_action", "watch_escalation")  # the notices a chat hears, as on main
CLOSED_NOTE = "I closed watch {watch_id} and did not check it: {reason}."
CLOSED_VERDICT = "Closed: {reason}."
UNREPORTED_NOTE = "Watch {watch_id} ended, and I did not report on it: {reason}."
NOTHING_LATER = "Work that runs later from a room starts no more work, so nothing was run. Ask in the room."

Check = Callable[..., Awaitable[None]]


def _is_a_rooms_watch(db: Any, watch: Any) -> bool:
    # Read here, not at import: the watch services import these decorators as they load.
    from services.rooms.watches import is_a_rooms_watch

    return is_a_rooms_watch(db, watch)


def _run_and_reason(db: Any, watch: Any) -> tuple:
    """The room's Watch as a later run, and why it is not run now (None when it is)."""
    from services.rooms.watches import the_watch_run, why_the_watch_does_not_run

    run = the_watch_run(db, watch)
    return run, why_the_watch_does_not_run(db, watch, run)


def _note(db: Any, run: Any, text: str, watch: Any) -> None:
    from services.rooms.later_runs import note_in_the_room

    note_in_the_room(db, run, text, origin=ORIGIN, link_type=LINK, link_id=str(watch.id))


def _closed(db: Any, watch: Any, run: Any, reason: str) -> None:
    """The room's Watch closed on the cancel path with ``reason``, and the agent's note in the room."""
    from services.watch_service import WatchService

    logger.warning("[Watch] room watch %s closed, not checked: %s", watch.id, reason)
    WatchService.cancel_watch(db, watch.workspace_id, watch.id, reason=CLOSED_VERDICT.format(reason=reason))
    watch.final_verdict = CLOSED_VERDICT.format(reason=reason)
    db.flush()
    _note(db, run, CLOSED_NOTE.format(watch_id=watch.id, reason=reason), watch)


def checked_in_its_room(check: Check) -> Check:
    """Wrap ``WatchTicker._check_watch(self, db, watch, now)``: a room's Watch is re-checked, then checked under
    the room's later mark and ``reading_only()``, or closed with its reason; any other Watch is checked as before."""
    @functools.wraps(check)
    async def wrapped(self: Any, db: Any, watch: Any, now: Any) -> None:
        if not _is_a_rooms_watch(db, watch):
            return await check(self, db, watch, now)
        run, reason = _run_and_reason(db, watch)
        if reason is not None:
            _closed(db, watch, run, reason)
            return None
        with room_turn(run.mark()), reading_only():
            return await check(self, db, watch, now)
    return wrapped


def said_in_its_room(say: Callable[..., None]) -> Callable[..., None]:
    """Wrap ``_say_cancelled_in_chat(db, watch, target_type, target_id, summary)``: a room's report is said under
    the room's later mark after the re-check, or replaced by the agent's note; any other is said as before."""
    @functools.wraps(say)
    def wrapped(db: Any, watch: Any, target_type: str, target_id: str, summary: Optional[str]) -> None:
        if not _is_a_rooms_watch(db, watch):  # a read that fails is raised, never taken as "say nothing"
            return say(db, watch, target_type, target_id, summary)
        try:
            return _said_in_the_room(db, watch, lambda: say(db, watch, target_type, target_id, summary))
        except Exception:  # noqa: BLE001 -- as the report it wraps: a failed report never breaks the close
            logger.exception("[Watch] the cancelled report for room watch %s failed", getattr(watch, "id", "?"))
            return None
    return wrapped


def _said_in_the_room(db: Any, watch: Any, say: Callable[[], None]) -> None:
    """``say()`` under the room's later mark after the re-check; else the agent's note of why not."""
    run, reason = _run_and_reason(db, watch)
    if reason is not None:
        _note(db, run, UNREPORTED_NOTE.format(watch_id=watch.id, reason=reason), watch)
        return
    with room_turn(run.mark()):
        say()


def _posted_in_the_room(db: Any, watch: Any, event_type: str, title: str, message: Optional[str]) -> bool:
    """A room's notice: into the room alone, as its agent, for the person it was set for (the door refuses it
    outside the room's mark); no bell."""
    if event_type not in POSTED:
        logger.info("[Watch] room watch %s: %s is not posted and rings no bell", getattr(watch, "id", "?"), event_type)
        return True
    if not getattr(watch, "origin_chat_id", None):  # a marked Watch with no room: no chat is ever its fallback
        logger.info("[Watch] room watch %s names no room: %s is not posted", getattr(watch, "id", "?"), event_type)
        return True
    from services.chat_messenger import deliver_background_message

    deliver_background_message(
        db, workspace_id=watch.workspace_id, text=f"{title}\n\n{message}" if message else title,
        source={"origin": ORIGIN, "event": event_type}, chat_id=str(watch.origin_chat_id),
        clerk_user_id=getattr(watch, "created_by", None), link_type=LINK, link_id=str(watch.id),
        author_agent_id=getattr(watch, "owner_agent_id", None))
    return True


def told_in_its_room_only(dispatch: Callable[..., Awaitable[bool]]) -> Callable[..., Awaitable[bool]]:
    """Wrap ``dispatch_watch_notification(db, watch, *, event_type, title, message, status)``: a room's Watch is
    told in its room alone; any other as before. Whether it is a room's is read first, and a failed read is
    raised; a failed room post never raises, as the seam it wraps."""
    @functools.wraps(dispatch)
    async def wrapped(db: Any, watch: Any, *, event_type: str, title: str, message: Optional[str],
                      status: str = "ok") -> bool:
        if not _is_a_rooms_watch(db, watch):  # a read that fails is raised, never taken as "ring nothing"
            return await dispatch(db, watch, event_type=event_type, title=title, message=message, status=status)
        try:
            return _posted_in_the_room(db, watch, event_type, title, message)
        except Exception:  # noqa: BLE001 -- as the seam it wraps: a notice never breaks the check
            logger.exception("[Watch] room post failed for watch %s", getattr(watch, "id", "?"))
            return False
    return wrapped


def no_rerun_in_a_later_run(rerun: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap ``watch_rerun.request_rerun``: in a room's later run nothing is launched and no grant is parked."""
    @functools.wraps(rerun)
    async def wrapped(db: Any, **kwargs: Any) -> Any:
        if not in_a_later_room_run():
            return await rerun(db, **kwargs)
        from core.services.approval_policy import ApprovalDecision
        from services.watch_rerun import RerunOutcome

        logger.info("[Watch] no re-run in a room's later run")
        decision = ApprovalDecision(auto_approve=False, reason=NOTHING_LATER, policy="room", ceiling=None,
                                    estimated_cost=0.0, countdown_seconds=None)
        return RerunOutcome(launched=False, execution_id=None, grant_id=None, decision=decision,
                            message=NOTHING_LATER)
    return wrapped


def no_action_in_a_later_run(act: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap ``watch_actions.run_mission_action`` / ``run_board_task_action``: in a room's later run nothing is run,
    escalated or parked."""
    @functools.wraps(act)
    async def wrapped(db: Any, watch: Any, action: str, **kwargs: Any) -> Any:
        if not in_a_later_room_run():
            return await act(db, watch, action, **kwargs)
        from services.watch_actions import WatchActionOutcome

        logger.info("[Watch] no %s for watch %s in a room's later run", action, getattr(watch, "id", "?"))
        return WatchActionOutcome(action=action, detail=NOTHING_LATER, error=NOTHING_LATER)
    return wrapped


def no_escalation_in_a_later_run(escalate: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    """Wrap ``watch_actions.escalate_watch_now(db, watch, *, reason)``: in a room's later run no board card is
    raised, no notice is sent and the Watch's status does not change; on any other run it escalates as before."""
    @functools.wraps(escalate)
    async def wrapped(db: Any, watch: Any, *, reason: str) -> None:
        if not in_a_later_room_run():
            return await escalate(db, watch, reason=reason)
        logger.info("[Watch] no escalation for watch %s in a room's later run: %s", getattr(watch, "id", "?"),
                    reason)
        return None
    return wrapped


__all__ = [
    "CLOSED_NOTE",
    "CLOSED_VERDICT",
    "NOTHING_LATER",
    "POSTED",
    "UNREPORTED_NOTE",
    "checked_in_its_room",
    "no_action_in_a_later_run",
    "no_escalation_in_a_later_run",
    "no_rerun_in_a_later_run",
    "said_in_its_room",
    "told_in_its_room_only",
]
