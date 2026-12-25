"""How an ask's state changes after it is made (PRD-289 Wave 2, §5.5, US-201, US-202, US-205).

Every change reads the ask's row under a row lock, changes it only from the states it may change from, writes
an audit row (ids only) and sends the room's event for the ask's message (``room_changed``, so its line in the
room changes state). Each is written in the caller's transaction and the caller commits, except
``end_ask_or_raise`` and ``end_ask_now``, which run on a session of their own.

* ``end_ask``: a still-``waiting`` ask ``refused`` (at delivery) or ``timed_out`` (the asker's wait ran out,
  its turn stopped, or its expiry came), with its reason code; the server is the actor.
* ``mark_answered``: a ``waiting`` or ``timed_out`` ask ``answered`` by a reply message; the replying agent is
  the actor. A ``waiting`` ask whose asker does not wait wakes its asker: the follow-up turn's job is queued
  in the same transaction (``services.rooms.ask_jobs.queue_follow_up``). A ``timed_out`` ask starts nothing.
* ``settle_from_the_turn``: what the asked agent's turn saved settles its ask: a reply answers it; a failure's
  note refuses a still-waiting ask (``could_not_answer``): a note is not an answer.
* ``still_waited_for``: whether an ask whose asker waits still waits, under its row lock: the asked turn saves its
  reply only then (``services.rooms.turns.RoomReplies``).
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from consumers.chatbot.model_history import is_failed_turn_note
from core.database.database import SessionLocal
from core.models.agent_asks import (ASK_ANSWERED, ASK_REFUSED, ASK_TIMED_OUT, ASK_WAITING, REASON_COULD_NOT_ANSWER,
                                    AgentAsk)
from core.models.core import Chat
from services.board_events import notify_room_event
from services.rooms.ask_store import ask_details
from services.rooms.audit import (ACTOR_AGENT, ACTOR_SYSTEM, ROOM_AGENT_REPLIED, ROOM_ASK_REFUSED, ROOM_ASK_TIMED_OUT,
                                  audited_unsaved)

logger = logging.getLogger(__name__)

ANSWERABLE = (ASK_WAITING, ASK_TIMED_OUT)


def _uuid(value: Any) -> Optional[uuid.UUID]:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


def locked_ask(db: Any, ask_id: Any) -> Optional[AgentAsk]:
    """The ask's row, locked until the caller's transaction ends; None when there is none."""
    wanted = _uuid(ask_id)
    if wanted is None:
        return None
    return db.query(AgentAsk).filter(AgentAsk.id == wanted).with_for_update().populate_existing().first()


def still_waited_for(db: Any, room_id: Any, ask_id: Any) -> bool:
    """Whether the ask still waits, read under its row lock (taken after the room's KEY SHARE lock, the order a
    room's delete takes: ``ask_checks.lock_the_room_row``), held until the caller's transaction ends."""
    from services.rooms.ask_checks import lock_the_room_row

    if not lock_the_room_row(db, room_id):
        return False
    ask = locked_ask(db, ask_id)
    return ask is not None and ask.state == ASK_WAITING


def changed(db: Any, ask: AgentAsk, *, action: str, actor_type: str, actor_agent_id: Optional[int] = None) -> None:
    """The ask's change written down: its audit row (the acting agent's id, or none for the server's change)
    and the room's event for its message."""
    db.flush()
    room = db.get(Chat, ask.chat_id)
    audited_unsaved(db, room, actor_type=actor_type, action=action,
                    details={**ask_details(ask), "actorAgentId": actor_agent_id})
    notify_room_event(db, workspace_id=ask.workspace_id, chat_id=ask.chat_id, message_id=ask.message_id)


def end_ask(db: Any, ask_id: Any, *, state: str, reason: str,
            only_from: Iterable[str] = (ASK_WAITING,)) -> Optional[AgentAsk]:
    """``state`` (``refused`` or ``timed_out``) with ``reason`` for an ask still in ``only_from``; the changed
    row, or None when it was not changed (gone, or in another state by now). The caller commits."""
    ask = locked_ask(db, ask_id)
    if ask is None or ask.state not in tuple(only_from):
        return None
    ask.state, ask.reason = state, reason
    changed(db, ask, action=ROOM_ASK_TIMED_OUT if state == ASK_TIMED_OUT else ROOM_ASK_REFUSED,
            actor_type=ACTOR_SYSTEM)
    return ask


def end_ask_or_raise(ask_id: Any, *, state: str, reason: str) -> None:
    """``end_ask`` on a session of its own, committed. A failure is rolled back and raised: for the expiry job,
    which the queue then runs again, as nothing after it would end the ask."""
    db = SessionLocal()
    try:
        end_ask(db, ask_id, state=state, reason=reason)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def end_ask_now(ask_id: Any, *, state: str, reason: str) -> None:
    """``end_ask_or_raise`` for the asker's wait: a failure is logged with its trace and never raised into the
    turn that waited; the ask's expiry ends it later."""
    try:
        end_ask_or_raise(ask_id, state=state, reason=reason)
    except Exception:  # noqa: BLE001 — logged; never raised into the turn that waited
        logger.exception("[rooms] ask %s could not be ended as %s", ask_id, state)


def mark_answered(db: Any, ask: AgentAsk, reply: Any) -> None:
    """``ask`` (locked, ``waiting`` or ``timed_out``) answered by ``reply``, its replying agent the actor; a
    waiting ask whose asker does not wait queues its asker's follow-up turn. The caller commits."""
    was = ask.state
    ask.state, ask.reply_message_id, ask.answered_at = ASK_ANSWERED, reply.id, datetime.now(timezone.utc)
    changed(db, ask, action=ROOM_AGENT_REPLIED, actor_type=ACTOR_AGENT, actor_agent_id=ask.to_agent_id)
    if was == ASK_WAITING and not ask.waits:
        from services.rooms.ask_jobs import queue_follow_up

        queue_follow_up(db, ask)


def settle_from_the_turn(db: Any, ask_id: Any, saved: Any) -> None:
    """The asked agent's turn saved ``saved`` (its reply, or its failure note): the ask answered by a reply, or
    refused (``could_not_answer``) by a note while it still waits. Nothing for an ask already answered or ended
    otherwise. The caller commits."""
    ask = locked_ask(db, ask_id)
    if ask is None or ask.reply_message_id is not None or ask.state not in ANSWERABLE:
        return
    if not is_failed_turn_note(getattr(saved, "source", None)):
        mark_answered(db, ask, saved)
    elif ask.state == ASK_WAITING:
        ask.state, ask.reason = ASK_REFUSED, REASON_COULD_NOT_ANSWER
        changed(db, ask, action=ROOM_ASK_REFUSED, actor_type=ACTOR_SYSTEM)


__all__ = ["ANSWERABLE", "changed", "end_ask", "end_ask_now", "end_ask_or_raise", "locked_ask", "mark_answered",
           "settle_from_the_turn", "still_waited_for"]
