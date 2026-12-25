"""The jobs that deliver an ask, wake its asker, and end it when nobody answered (PRD-289 Wave 2, §5.5, US-201).

Two kinds on the durable queue (``core.jobs``), each step keyed so it is queued once per ask:

* ``room_ask.deliver``, two steps that run an agent's turn:

  * **ask** (key: the ask's id; queued with the ask, in its transaction): the asked agent's turn in the room
    (``services.rooms.ask_turns``). Once the room is had, the ask is claimed atomically (``delivered_at`` set only
    while it is unset and the ask still waits, and committed): no row back means another delivery has it, or it no
    longer waits, and the agent is NOT run, so a job delivered twice runs the agent once. Then the re-check, fresh
    from the database (``services.rooms.ask_checks.refusal_now``): a failure refuses the ask with its reason, sends
    the room's event and leaves the asking agent's note in the room. The turn acts for the person whose message
    started the chain, never as a super admin, under the mark with the ask's message as the message it answers;
    its reply answers the ask's message and settles the ask (``services.rooms.ask_states.settle_from_the_turn``).
  * **answer** (key ``answer:<ask id>``; queued when an ask whose asker does not wait is answered): the asker's
    turn, answering the reply's message, for the same person. Claimed once (``followed_up_at``), under the lock on
    the person's message, and counted against the chain limit: past it, no turn, and the ask's line says
    ``chain_limit``; a failed re-check leaves its reason on the line the same way.

* ``room_ask.expire`` (key ``expire:<ask id>``; queued with the ask, to run ``AGENT_ASK_EXPIRES_SECONDS`` later): a
  still-waiting ask ``timed_out`` (``no_reply``), so an ask whose turn died never stays waiting; the room's event for
  the ask's message says so. An expiry that fails is raised, and the queue runs it again. A kind of its own with
  slots of its own (``EXPIRE_SLOTS``): an expiry never waits behind turns that sit on a busy room.

**An asked turn inside its asker's wait.** An asker that waits holds the room's lock for its own turn while it
waits, so the asked turn takes no lock only when all three hold: the ask waits; a turn has the room, in this
process (``services.rooms.in_flight.room_in_flight``) or in another worker
(``services.rooms.room_lock.held_by_any_worker``), as the asker's does while it waits; and the ask is younger than
``AGENT_ASK_MAX_WAIT_SECONDS`` plus ``WAIT_GRACE_SECONDS`` (``inside_the_askers_wait``). That turn runs for at most
what is left of the asker's wait plus the grace and is cancelled when it passes; it sets and clears no marker of
the room's (they are the asker's). Its reply is saved only while the ask still waits
(``services.rooms.turns.RoomReplies``). Every other turn takes the room's lock like a mention's turn; one that
cannot have it in time raises ``RoomStillBusy``: the queue retries the job by its backoff.

**Rooms switched off.** With ``ROOMS_ENABLED`` off, ``deliver`` and ``follow_up`` run nothing and post nothing;
the expiry still ends a waiting ask as ``no_reply``.

**Off the event loop.** Every read and claim on a synchronous session runs in a thread (``asyncio.to_thread``).

The deliver kind may run ``AGENT_ASK_MAX_HOPS + 1`` jobs at once, per worker and per workspace, so a chain of
waiting asks (each holding a slot while its turn waits on the next) never starves itself.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, Optional

from sqlalchemy import func

from config import config
from core.database.database import SessionLocal
from core.jobs.queue import enqueue
from core.jobs.registry import job_handler
from core.models.agent_asks import ASK_ANSWERED, ASK_TIMED_OUT, ASK_WAITING, REASON_NO_REPLY, AgentAsk
from services.rooms import turns as room_turns
from services.rooms.ask_turns import one_asked_turn
from services.rooms.in_flight import room_in_flight
from services.rooms.room_lock import held_by_any_worker
from services.rooms.roster import UNNAMED_AGENT, names_of
from services.rooms.turn_input import ANSWERED, ASKED

logger = logging.getLogger(__name__)

ASK_KIND = "room_ask.deliver"
EXPIRE_KIND = "room_ask.expire"
STEP_ASK, STEP_ANSWER = "ask", "answer"
ANSWER_KEY = "answer:{ask_id}"
EXPIRE_KEY = "expire:{ask_id}"
SLOTS = max(1, int(config.AGENT_ASK_MAX_HOPS) + 1)
EXPIRE_SLOTS = 2  # an expiry is one short write: two at a time, apart from the turns' slots
# Seconds an asked turn inside its asker's wait may run past that wait: the asker ends the ask when its wait is
# up, and the turn is cancelled this long after (its reply is no longer saved by then).
WAIT_GRACE_SECONDS = 10.0


class RoomStillBusy(RuntimeError):
    """The room's lock could not be had for a turn of an ask: the queue retries the job."""


@dataclass(frozen=True)
class AskSeen:
    """An ask as a job reads it before its turn: plain values, never a session's row. ``age_seconds``: how long
    ago it was made, by the database's clock."""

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
    age_seconds: float = 0.0


def queue_delivery(db: Any, ask: AgentAsk) -> None:
    """The ask's delivery and its expiry, in the caller's transaction (they exist only if it commits)."""
    payload = {"ask_id": str(ask.id)}
    enqueue(db, ASK_KIND, {**payload, "step": STEP_ASK}, workspace_id=ask.workspace_id, key=str(ask.id))
    expires = datetime.now(timezone.utc) + timedelta(seconds=int(config.AGENT_ASK_EXPIRES_SECONDS))
    enqueue(db, EXPIRE_KIND, payload, workspace_id=ask.workspace_id, key=EXPIRE_KEY.format(ask_id=ask.id),
            run_at=expires)


def queue_follow_up(db: Any, ask: AgentAsk) -> None:
    """The asker's turn a late reply starts, in the caller's transaction."""
    enqueue(db, ASK_KIND, {"ask_id": str(ask.id), "step": STEP_ANSWER}, workspace_id=ask.workspace_id,
            key=ANSWER_KEY.format(ask_id=ask.id))


def _seen(ask: AgentAsk, age: Any) -> AskSeen:
    return AskSeen(id=str(ask.id), workspace_id=str(ask.workspace_id), room_id=str(ask.chat_id),
                   from_agent_id=int(ask.from_agent_id), to_agent_id=int(ask.to_agent_id),
                   message_id=str(ask.message_id),
                   reply_message_id=str(ask.reply_message_id) if ask.reply_message_id else None,
                   root_message_id=str(ask.root_message_id), root_user_id=ask.root_user_id, waits=bool(ask.waits),
                   age_seconds=float(age or 0.0))


def read_ask(ask_id: str, *, state: str) -> Optional[AskSeen]:
    """The ask, when it exists and is in ``state``; None otherwise. On a session of its own (synchronous: called
    through ``asyncio.to_thread`` from the jobs)."""
    db = SessionLocal()
    try:
        wanted = uuid.UUID(str(ask_id))
        age = func.extract("epoch", func.clock_timestamp() - AgentAsk.created_at)
        row = db.query(AgentAsk, age).filter(AgentAsk.id == wanted, AgentAsk.state == state).first()
        return _seen(*row) if row is not None else None
    except ValueError:
        return None
    finally:
        db.close()


def plan_for(seen: AskSeen, *, answering_agent_id: int, message_id: str, role: str) -> room_turns.RoomTurnPlan:
    """The plan of one turn of the chain: ``answering_agent_id`` answers ``message_id``, for the chain's person,
    never as a super admin. Synchronous (it reads the agent's name): called through ``asyncio.to_thread``."""
    db = SessionLocal()
    try:
        name = names_of(db, [], [answering_agent_id])[1].get(answering_agent_id) or UNNAMED_AGENT
    finally:
        db.close()
    asked = role == ASKED
    return room_turns.RoomTurnPlan(
        workspace_id=seen.workspace_id, room_id=seen.room_id, message_id=message_id,
        asker_id=int(seen.root_user_id or 0), asker_is_super_admin=False,
        agents=(room_turns.AgentCall(answering_agent_id, name),),
        ask_id=seen.id if asked else None, ask_role=role, ask_waits=asked and seen.waits)


async def inside_the_askers_wait(seen: AskSeen) -> Optional[float]:
    """The seconds an asked turn may run with no lock of its own, inside its waiting asker's turn: what is left of
    the asker's longest wait plus ``WAIT_GRACE_SECONDS``. None when the turn takes the room's lock: the ask does
    not wait, the ask is older than that wait and its grace, or no turn has the room, in this worker or another."""
    left = float(config.AGENT_ASK_MAX_WAIT_SECONDS) + WAIT_GRACE_SECONDS - float(seen.age_seconds)
    if not seen.waits or left <= 0:
        return None
    return left if room_in_flight(seen.room_id) or await held_by_any_worker(seen.room_id) else None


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


async def _inside_the_wait(plan: room_turns.RoomTurnPlan, seconds: float,
                           ready: Callable[[], Awaitable[bool]]) -> None:
    """The asked turn with no lock of its own, cancelled after ``seconds``."""
    try:
        await asyncio.wait_for(run_turn(plan, held=False, ready=ready), timeout=seconds)
    except asyncio.TimeoutError:
        logger.info("[rooms] ask %s: its turn ran past its asker's wait and was stopped", plan.ask_id)


async def deliver(ask_id: str) -> None:
    """The ``ask`` step: the asked agent's turn, once (see the module docstring)."""
    if not config.ROOMS_ENABLED:
        return
    seen = await asyncio.to_thread(read_ask, ask_id, state=ASK_WAITING)
    if seen is None:
        return
    from services.rooms.ask_delivery import claimed_and_checked

    plan = await asyncio.to_thread(plan_for, seen, answering_agent_id=seen.to_agent_id, message_id=seen.message_id,
                                   role=ASKED)

    async def ready() -> bool:
        return await asyncio.to_thread(claimed_and_checked, seen)

    seconds = await inside_the_askers_wait(seen)
    if seconds is None:
        await run_turn(plan, held=True, ready=ready)
    else:
        await _inside_the_wait(plan, seconds, ready)


async def follow_up(ask_id: str) -> None:
    """The ``answer`` step: the asker's turn a late reply starts, once, within the chain limit."""
    if not config.ROOMS_ENABLED:
        return
    seen = await asyncio.to_thread(read_ask, ask_id, state=ASK_ANSWERED)
    if seen is None or seen.waits or seen.reply_message_id is None:
        return
    from services.rooms.ask_delivery import follow_up_claimed

    plan = await asyncio.to_thread(plan_for, seen, answering_agent_id=seen.from_agent_id,
                                   message_id=seen.reply_message_id, role=ANSWERED)

    async def ready() -> bool:
        return await asyncio.to_thread(follow_up_claimed, seen)

    await run_turn(plan, held=True, ready=ready)


async def expire(ask_id: str) -> None:
    """The expiry: a still-waiting ask times out (whether rooms are on or off). A failure is raised, so the queue
    runs the job again: no other job ends the ask."""
    from services.rooms.ask_states import end_ask_or_raise

    await asyncio.to_thread(end_ask_or_raise, ask_id, state=ASK_TIMED_OUT, reason=REASON_NO_REPLY)


_STEPS: Dict[str, Callable[[str], Awaitable[None]]] = {STEP_ASK: deliver, STEP_ANSWER: follow_up}


def _ask_id_of(job: Any) -> Optional[str]:
    payload = job.payload if isinstance(job.payload, dict) else {}
    ask_id = payload.get("ask_id")
    return str(ask_id) if ask_id else None


@job_handler(ASK_KIND, concurrency=SLOTS, workspace_concurrency=SLOTS)
async def run_ask_job(job: Any) -> None:
    """One turn step of one ask, by its payload ``{ask_id, step}``. A payload naming no known step does nothing."""
    payload = job.payload if isinstance(job.payload, dict) else {}
    step, ask_id = _STEPS.get(str(payload.get("step"))), _ask_id_of(job)
    if step is None or not ask_id:
        logger.warning("[rooms] job %s names no ask step: %s", getattr(job, "id", None), sorted(payload))
        return
    await step(ask_id)


@job_handler(EXPIRE_KIND, concurrency=EXPIRE_SLOTS, workspace_concurrency=EXPIRE_SLOTS)
async def run_expire_job(job: Any) -> None:
    """One ask's expiry, by its payload ``{ask_id}``. A payload naming no ask does nothing."""
    ask_id = _ask_id_of(job)
    if not ask_id:
        logger.warning("[rooms] expiry job %s names no ask", getattr(job, "id", None))
        return
    await expire(ask_id)


__all__ = ["ANSWER_KEY", "ASK_KIND", "AskSeen", "EXPIRE_KEY", "EXPIRE_KIND", "EXPIRE_SLOTS", "RoomStillBusy",
           "SLOTS", "STEP_ANSWER", "STEP_ASK", "WAIT_GRACE_SECONDS", "deliver", "expire", "follow_up",
           "inside_the_askers_wait", "plan_for", "queue_delivery", "queue_follow_up", "read_ask", "run_ask_job",
           "run_expire_job", "run_turn"]
