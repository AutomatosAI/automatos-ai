"""The job that delivers an ask, wakes its asker, and ends it when nobody answered (PRD-289 Wave 2, §5.5, US-201).

One kind on the durable queue (``core.jobs``), ``room_ask.deliver``, with three steps, each keyed so it is queued
once per ask:

* **ask** (key: the ask's id; queued with the ask, in its transaction): the asked agent's turn in the room
  (``services.rooms.ask_turns``). Once the room is had, the ask is claimed atomically (``delivered_at`` set
  only while it is unset and the ask still waits, and committed): no row back means another delivery has it,
  or it no longer waits, and the agent is NOT run, so a job delivered twice runs the agent once. Then the
  re-check, fresh from the database (``services.rooms.ask_checks.refusal_now``): a failure refuses the ask with
  its reason, sends the room's event and leaves the asking agent's note in the room. The turn acts for the
  person whose message started the chain, never as a super admin, under the mark with the ask's message as
  the message it answers; its reply answers the ask's message and settles the ask
  (``services.rooms.ask_states.settle_from_the_turn``).
* **answer** (key ``answer:<ask id>``; queued when an ask whose asker does not wait is answered): the asker's
  turn, answering the reply's message, for the same person. Claimed once (``followed_up_at``), under the lock
  on the person's message, and counted against the chain limit: past it, no turn, and the ask's line says
  ``chain_limit``; a failed re-check leaves its reason on the line the same way.
* **expire** (key ``expire:<ask id>``; queued with the ask, to run ``AGENT_ASK_EXPIRES_SECONDS`` later): a
  still-waiting ask ``timed_out`` (``no_reply``), so an ask whose turn died never stays waiting.

A turn that needs the room's lock and cannot have it in time raises ``RoomStillBusy``: the queue retries the job
by its backoff. The kind may run ``AGENT_ASK_MAX_HOPS + 1`` jobs at once, per worker and per workspace, so a
chain of waiting asks (each holding a slot while its turn waits on the next) never starves itself.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, Optional

from config import config
from core.database.database import SessionLocal
from core.jobs.queue import enqueue
from core.jobs.registry import job_handler
from core.models.agent_asks import ASK_ANSWERED, ASK_TIMED_OUT, ASK_WAITING, REASON_NO_REPLY, AgentAsk
from services.rooms import turns as room_turns
from services.rooms.ask_turns import one_asked_turn
from services.rooms.roster import UNNAMED_AGENT, names_of
from services.rooms.turn_input import ANSWERED, ASKED

logger = logging.getLogger(__name__)

ASK_KIND = "room_ask.deliver"
STEP_ASK, STEP_ANSWER, STEP_EXPIRE = "ask", "answer", "expire"
ANSWER_KEY = "answer:{ask_id}"
EXPIRE_KEY = "expire:{ask_id}"
SLOTS = max(1, int(config.AGENT_ASK_MAX_HOPS) + 1)


class RoomStillBusy(RuntimeError):
    """The room's lock could not be had for a turn of an ask: the queue retries the job."""


@dataclass(frozen=True)
class AskSeen:
    """An ask as a job reads it before its turn: plain values, never a session's row."""

    id: str
    workspace_id: str
    room_id: str
    from_agent_id: int
    to_agent_id: int
    message_id: str
    reply_message_id: Optional[str]
    root_message_id: str
    root_user_id: Optional[int]
    waits: bool


def queue_delivery(db: Any, ask: AgentAsk) -> None:
    """The ask's delivery and its expiry, in the caller's transaction (they exist only if it commits)."""
    payload = {"ask_id": str(ask.id)}
    enqueue(db, ASK_KIND, {**payload, "step": STEP_ASK}, workspace_id=ask.workspace_id, key=str(ask.id))
    expires = datetime.now(timezone.utc) + timedelta(seconds=int(config.AGENT_ASK_EXPIRES_SECONDS))
    enqueue(db, ASK_KIND, {**payload, "step": STEP_EXPIRE}, workspace_id=ask.workspace_id,
            key=EXPIRE_KEY.format(ask_id=ask.id), run_at=expires)


def queue_follow_up(db: Any, ask: AgentAsk) -> None:
    """The asker's turn a late reply starts, in the caller's transaction."""
    enqueue(db, ASK_KIND, {"ask_id": str(ask.id), "step": STEP_ANSWER}, workspace_id=ask.workspace_id,
            key=ANSWER_KEY.format(ask_id=ask.id))


def _seen(ask: AgentAsk) -> AskSeen:
    return AskSeen(id=str(ask.id), workspace_id=str(ask.workspace_id), room_id=str(ask.chat_id),
                   from_agent_id=int(ask.from_agent_id), to_agent_id=int(ask.to_agent_id),
                   message_id=str(ask.message_id),
                   reply_message_id=str(ask.reply_message_id) if ask.reply_message_id else None,
                   root_message_id=str(ask.root_message_id), root_user_id=ask.root_user_id, waits=bool(ask.waits))


def read_ask(ask_id: str, *, state: str) -> Optional[AskSeen]:
    """The ask, when it exists and is in ``state``; None otherwise. On a session of its own."""
    db = SessionLocal()
    try:
        wanted = uuid.UUID(str(ask_id))
        ask = db.query(AgentAsk).filter(AgentAsk.id == wanted, AgentAsk.state == state).first()
        return _seen(ask) if ask is not None else None
    except ValueError:
        return None
    finally:
        db.close()


def plan_for(seen: AskSeen, *, answering_agent_id: int, message_id: str, role: str) -> room_turns.RoomTurnPlan:
    """The plan of one turn of the chain: ``answering_agent_id`` answers ``message_id``, for the chain's person,
    never as a super admin."""
    db = SessionLocal()
    try:
        name = names_of(db, [], [answering_agent_id])[1].get(answering_agent_id) or UNNAMED_AGENT
    finally:
        db.close()
    return room_turns.RoomTurnPlan(
        workspace_id=seen.workspace_id, room_id=seen.room_id, message_id=message_id,
        asker_id=int(seen.root_user_id or 0), asker_is_super_admin=False,
        agents=(room_turns.AgentCall(answering_agent_id, name),),
        ask_id=seen.id if role == ASKED else None, ask_role=role)


async def run_turn(plan: room_turns.RoomTurnPlan, *, held: bool, ready: Callable[[], Awaitable[bool]]) -> None:
    """One turn of the chain, drained (nobody reads its frames: the room's event shows its reply). An agent
    whose turn started and left neither a reply nor a note gets its note (``after_the_turns``)."""
    progress, started, cancelled = room_turns.Progress(), False, False
    try:
        async for _frame in one_asked_turn(plan, progress, held=held, ready=ready):
            started = True
    except room_turns.RoomBusy:
        raise RoomStillBusy(f"room {plan.room_id} is busy") from None
    except asyncio.CancelledError:
        cancelled = True
        raise
    finally:
        if started:
            await room_turns.after_the_turns(plan, progress)(completed=not cancelled, cancelled=cancelled,
                                                             client_gone=False)


async def deliver(ask_id: str) -> None:
    """The ``ask`` step: the asked agent's turn, once (see the module docstring)."""
    seen = read_ask(ask_id, state=ASK_WAITING)
    if seen is None:
        return
    from services.rooms.ask_delivery import claimed_and_checked

    plan = plan_for(seen, answering_agent_id=seen.to_agent_id, message_id=seen.message_id, role=ASKED)

    async def ready() -> bool:
        return claimed_and_checked(seen)

    await run_turn(plan, held=not seen.waits, ready=ready)


async def follow_up(ask_id: str) -> None:
    """The ``answer`` step: the asker's turn a late reply starts, once, within the chain limit."""
    seen = read_ask(ask_id, state=ASK_ANSWERED)
    if seen is None or seen.waits or seen.reply_message_id is None:
        return
    from services.rooms.ask_delivery import follow_up_claimed

    plan = plan_for(seen, answering_agent_id=seen.from_agent_id, message_id=seen.reply_message_id, role=ANSWERED)

    async def ready() -> bool:
        return follow_up_claimed(seen)

    await run_turn(plan, held=True, ready=ready)


async def expire(ask_id: str) -> None:
    """The ``expire`` step: a still-waiting ask times out."""
    from services.rooms.ask_states import end_ask_now

    end_ask_now(ask_id, state=ASK_TIMED_OUT, reason=REASON_NO_REPLY)


_STEPS: Dict[str, Callable[[str], Awaitable[None]]] = {STEP_ASK: deliver, STEP_ANSWER: follow_up, STEP_EXPIRE: expire}


@job_handler(ASK_KIND, concurrency=SLOTS, workspace_concurrency=SLOTS)
async def run_ask_job(job: Any) -> None:
    """One step of one ask, by its payload ``{ask_id, step}``. A payload naming no known step does nothing."""
    payload = job.payload if isinstance(job.payload, dict) else {}
    step, ask_id = _STEPS.get(str(payload.get("step"))), payload.get("ask_id")
    if step is None or not ask_id:
        logger.warning("[rooms] job %s names no ask step: %s", getattr(job, "id", None), sorted(payload))
        return
    await step(str(ask_id))


__all__ = ["ANSWER_KEY", "ASK_KIND", "AskSeen", "EXPIRE_KEY", "RoomStillBusy",
           "SLOTS", "STEP_ANSWER", "STEP_ASK", "STEP_EXPIRE", "deliver", "expire", "follow_up", "plan_for",
           "queue_delivery", "queue_follow_up", "read_ask", "run_ask_job", "run_turn"]
