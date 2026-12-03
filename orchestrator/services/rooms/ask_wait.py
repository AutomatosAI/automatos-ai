"""An asker waiting for its reply inside its own turn (PRD-289 Wave 2, §5.5, US-202, US-203).

``wait_for_reply`` waits the way ``platform_wait_for_task`` waits: it reads the ask afresh (a session of its own
for each read) every ``POLL_SECONDS``, says so on the turn's stream between reads (``services.turn_progress``),
and gives up after at most ``AGENT_ASK_MAX_WAIT_SECONDS``. It holds no lock and no transaction while it sleeps,
and each read runs in a thread (``asyncio.to_thread``), off the event loop.

* Answered, refused or timed out by someone else: the outcome, with the reply's text (bounded to
  ``REPLY_SHOWN_MAX_CHARS``) and the replying agent's name when it was answered.
* The time is up: a still-waiting ask is set ``timed_out`` (``no_reply``) and the room's event is sent.
* The asker's turn is stopped while it waits (``CancelledError``, e.g. Stop on the person's post) or the wait
  fails: the ``finally`` sets a still-waiting ask ``timed_out`` (``no_reply``), so no ask is left waiting on a
  turn that is gone. That write is synchronous, with no ``await``, so a cancellation cannot interrupt it. A job
  that has not claimed that ask finds it no longer waiting and runs nothing; an asked turn already running inside
  the wait saves no reply once the ask no longer waits (``services.rooms.turns.RoomReplies``).

Two agents that wait on each other each end: every wait is bounded, and the ask each waits on times out.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from config import config
from core.database.database import SessionLocal
from core.models.agent_asks import ASK_TIMED_OUT, ASK_WAITING, REASON_NO_REPLY, AgentAsk
from core.models.core import Message
from services import turn_progress
from services.rooms.ask_states import end_ask_now
from services.rooms.roster import UNNAMED_AGENT, names_of
from services.rooms.views import parts_text

POLL_SECONDS = 2.0
REPLY_SHOWN_MAX_CHARS = 6000  # within the tool result's budget (consumers.chatbot.tool_cut, 2000 tokens)
CUT = "…"
WAITING_LINE = "Waiting for {agent} to answer…"


@dataclass(frozen=True)
class Outcome:
    """Where an ask stands for its waiting asker."""

    state: Optional[str]
    reason: Optional[str] = None
    reply_text: Optional[str] = None
    replied_by: Optional[str] = None


def _bounded(words: str) -> str:
    return words if len(words) <= REPLY_SHOWN_MAX_CHARS else words[: REPLY_SHOWN_MAX_CHARS - 1] + CUT


def _reply(db: Any, ask: AgentAsk) -> Outcome:
    message = db.get(Message, ask.reply_message_id) if ask.reply_message_id else None
    if message is None:
        return Outcome(ask.state, ask.reason)
    author = message.author_agent_id
    name = names_of(db, [], [author])[1].get(author) if author is not None else None
    return Outcome(ask.state, ask.reason, _bounded(parts_text(message.parts)), name or UNNAMED_AGENT)


def read_outcome(ask_id: str) -> Outcome:
    """The ask as it stands now, read on a session of its own (None state when it is gone)."""
    db = SessionLocal()
    try:
        ask = db.query(AgentAsk).filter(AgentAsk.id == uuid.UUID(str(ask_id))).first()
        return Outcome(None) if ask is None else _reply(db, ask)
    finally:
        db.close()


def _out_of_time(ask_id: str) -> Outcome:
    end_ask_now(ask_id, state=ASK_TIMED_OUT, reason=REASON_NO_REPLY)
    return read_outcome(ask_id)


async def _read(ask_id: str) -> Outcome:
    return await asyncio.to_thread(read_outcome, ask_id)


def wait_limit(seconds: Any) -> float:
    """The seconds a wait lasts: what the asker asked for, at most ``AGENT_ASK_MAX_WAIT_SECONDS``."""
    try:
        wanted = float(seconds)
    except (TypeError, ValueError):
        wanted = 0.0
    return max(0.0, min(wanted, float(config.AGENT_ASK_MAX_WAIT_SECONDS)))


async def wait_for_reply(ask_id: str, seconds: Any, *, turn_id: Optional[str], agent_name: str) -> Outcome:
    """Wait for the ask's reply inside the asker's turn (see the module docstring); the outcome."""
    limit, started, ended = wait_limit(seconds), time.monotonic(), False
    try:
        outcome = await _read(ask_id)
        while outcome.state == ASK_WAITING and time.monotonic() - started < limit:
            await turn_progress.emit(turn_id, WAITING_LINE.format(agent=agent_name))
            await asyncio.sleep(max(0.0, min(POLL_SECONDS, limit - (time.monotonic() - started))))
            outcome = await _read(ask_id)
        if outcome.state == ASK_WAITING:
            outcome = await asyncio.to_thread(_out_of_time, ask_id)
        ended = True
        return outcome
    finally:
        if not ended:  # synchronous, no await: a cancellation cannot interrupt it
            end_ask_now(ask_id, state=ASK_TIMED_OUT, reason=REASON_NO_REPLY)


__all__ = ["Outcome", "POLL_SECONDS", "REPLY_SHOWN_MAX_CHARS", "WAITING_LINE", "read_outcome", "wait_for_reply",
           "wait_limit"]
