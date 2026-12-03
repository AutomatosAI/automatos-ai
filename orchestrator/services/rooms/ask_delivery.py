"""Claiming a turn of a chain of asks, and the re-check before it (PRD-289 Wave 2, §5.5, US-201, US-203).

Each runs on a session of its own, once the room is had for the turn (``services.rooms.ask_jobs``), and answers
whether the turn runs; each fails closed (a failure is logged and the turn does not run; the ask's expiry ends a
still-waiting ask).

* ``claimed_and_checked`` (an asked turn): the ask claimed atomically (``delivered_at``), committed; then the
  re-check (``ask_checks.refusal_now``). A failure refuses the ask with its reason (the room's event with it) and
  leaves the asking agent's note in the room, when it is still a member.
* ``follow_up_claimed`` (the asker's turn a late reply starts): under the lock on the person's message, then the
  ask's: past the chain limit (``chain_limit``) or failing the re-check, the ask's line gets the reason and no
  turn runs; otherwise ``followed_up_at`` is set and committed, so the follow-up runs once and is counted.

Each locks the room's row (KEY SHARE) before any message or ask row it locks, the order a room's delete takes them
in (``ask_checks.lock_the_room_row``).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import text

from core.database.database import SessionLocal
from core.models.agent_asks import ASK_ANSWERED, ASK_REFUSED, REASON_CHAIN_LIMIT, REASON_NOT_IN_ROOM
from services.board_events import notify_room_event
from services.rooms.ask_checks import chain_is_full, lock_the_chain, lock_the_room_row, refusal_now
from services.rooms.ask_states import changed, end_ask, locked_ask
from services.rooms.audit import ACTOR_SYSTEM, ROOM_ASK_REFUSED
from services.rooms.later_runs import the_room
from services.rooms.members import is_active_agent
from services.rooms.messages import save_room_message
from services.rooms.one_transaction import HeldOpen
from services.rooms.roster import UNNAMED_AGENT, names_of

logger = logging.getLogger(__name__)

NOTE_ORIGIN = "agent_ask_note"
NOT_DELIVERED = "{agent} could not take this ask, so it did not answer."
_CLAIM = text("UPDATE agent_asks SET delivered_at = clock_timestamp() "
              "WHERE id = CAST(:id AS uuid) AND delivered_at IS NULL AND state = 'waiting' RETURNING id")


def _note(db: Any, room: Any, seen: Any) -> None:
    """The asking agent's note under its ask: the asked agent did not take it. Nothing when the asking agent is
    no longer an active member of the room."""
    if not is_active_agent(db, room.id, int(seen.from_agent_id)):
        return
    name = names_of(db, [], [seen.to_agent_id])[1].get(seen.to_agent_id) or UNNAMED_AGENT
    saved = save_room_message(HeldOpen(db), room, [{"type": "text", "text": NOT_DELIVERED.format(agent=name)}],
                              author_agent_id=int(seen.from_agent_id), reply_to_message_id=seen.message_id,
                              source={"origin": NOTE_ORIGIN, "ask_id": seen.id})
    notify_room_event(db, workspace_id=room.workspace_id, chat_id=room.id, message_id=saved.id)


def _checked(db: Any, seen: Any) -> bool:
    room = the_room(db, seen.workspace_id, seen.room_id) if lock_the_room_row(db, seen.room_id) else None
    reason = REASON_NOT_IN_ROOM if room is None else refusal_now(
        db, room, root_user_id=seen.root_user_id, answering_agent_id=seen.to_agent_id,
        other_agent_id=seen.from_agent_id)
    if reason is None:
        return True
    if end_ask(db, seen.id, state=ASK_REFUSED, reason=reason) is not None and room is not None:
        _note(db, room, seen)
    db.commit()
    return False


def claimed_and_checked(seen: Any) -> bool:
    """Whether the asked agent's turn runs now: the ask claimed by this delivery, and the re-check passed."""
    db = SessionLocal()
    try:
        if db.execute(_CLAIM, {"id": seen.id}).first() is None:
            db.rollback()
            return False
        db.commit()
        return _checked(db, seen)
    except Exception:  # noqa: BLE001 — fails closed: logged, and the turn does not run
        logger.exception("[rooms] ask %s could not be claimed or checked", seen.id)
        db.rollback()
        return False
    finally:
        db.close()


def _follow_up_refusal(db: Any, seen: Any) -> Optional[str]:
    room = the_room(db, seen.workspace_id, seen.room_id)
    if room is None:
        return REASON_NOT_IN_ROOM
    if chain_is_full(db, seen.root_message_id):
        return REASON_CHAIN_LIMIT
    return refusal_now(db, room, root_user_id=seen.root_user_id, answering_agent_id=seen.from_agent_id,
                       other_agent_id=seen.to_agent_id)


def _claim_follow_up(db: Any, seen: Any) -> bool:
    if not lock_the_room_row(db, seen.room_id) or not lock_the_chain(db, seen.room_id, seen.root_message_id):
        return False
    ask = locked_ask(db, seen.id)
    if ask is None or ask.state != ASK_ANSWERED or ask.waits or ask.followed_up_at is not None:
        return False
    reason = _follow_up_refusal(db, seen)
    if reason is not None:
        ask.reason = reason
        changed(db, ask, action=ROOM_ASK_REFUSED, actor_type=ACTOR_SYSTEM)
        db.commit()
        return False
    ask.followed_up_at = datetime.now(timezone.utc)
    db.commit()
    return True


def follow_up_claimed(seen: Any) -> bool:
    """Whether the asker's follow-up turn runs now: claimed once, within the chain limit, re-checked."""
    db = SessionLocal()
    try:
        claimed = _claim_follow_up(db, seen)
        if not claimed:
            db.rollback()
        return claimed
    except Exception:  # noqa: BLE001 — fails closed: logged, and the turn does not run
        logger.exception("[rooms] the follow-up of ask %s could not be claimed", seen.id)
        db.rollback()
        return False
    finally:
        db.close()


__all__ = ["NOTE_ORIGIN", "NOT_DELIVERED", "claimed_and_checked", "follow_up_claimed"]
