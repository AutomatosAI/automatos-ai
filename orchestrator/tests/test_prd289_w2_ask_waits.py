"""PRD-289 Wave 2 (§5.5, US-202): an asker that waits for its reply inside its own turn.

* A wait that is answered returns the reply inside the asker's turn, while the asker's turn holds the room, and
  the asked agent's turn takes no second lock (the room's lock is taken once, by the asker's turn).
* A wait that runs out sets the ask ``timed_out`` (``no_reply``); a delivery after it runs nothing.
* An asker's turn stopped while it waits leaves the ask ``timed_out``.
* Two agents that wait on each other: every wait ends, and no turn is left running.

Real Postgres, the room ``world``, the agent stand-in. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from types import SimpleNamespace as NS

import pytest

from core.models.agent_asks import ASK_ANSWERED, ASK_TIMED_OUT, ASK_WAITING, REASON_NO_REPLY
from core.security.room_turn import current_room_turn, room_turn
from core.session_queue import SessionQueue
from modules.tools.discovery import handlers_room_asks
from services.chat_turns import TurnRegistry
from services.rooms import ask_jobs
from services.rooms import turns as room_turns
from services.rooms.in_flight import room_in_flight
from tests.helpers_prd289_asks import (BODY, ask_rows, ask_tables, asks, mark, posted, queued,  # noqa: F401
                                       the_ask)
from tests.helpers_prd289_rooms import db_session, rooms_on, world  # noqa: F401
from tests.helpers_prd289_turns import FakeAgent, turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns, asks, ask_tables)
WAIT_S = 5
BOUND_S = 20


class _LocalOnly(TurnRegistry):
    def _client(self):
        return None


@pytest.fixture(autouse=True)
def room_lock(monkeypatch) -> NS:
    """A process-local registry, and a session queue that records each time the room's lock is taken."""
    local, queue, taken = _LocalOnly(), SessionQueue(), []
    real_acquire = queue.acquire

    def _acquire(key):
        taken.append(key)
        return real_acquire(key)

    monkeypatch.setattr(queue, "acquire", _acquire)
    for where in ("services.chat_turns", "services.rooms.turns", "services.rooms.ask_turns"):
        monkeypatch.setattr(f"{where}.get_turn_registry", lambda: local)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda: queue)
    return NS(taken=taken, held=False)


def _askers_plan(world, root):
    return room_turns.RoomTurnPlan(str(world.home), str(world.room.id), root, world.ed.pk, False,
                                   (room_turns.AgentCall(world.scout, "Scout"),))


async def _the_ask_made(world) -> str:
    while not ask_rows(world):
        await asyncio.sleep(0)
    return str(ask_rows(world)[0].id)


def _waiting_call(world, root, seconds):
    """Scout's ``platform_ask_agent`` with a wait, started as a task under Scout's mark."""
    with room_turn(mark(world, world.scout, root)):
        return asyncio.ensure_future(handlers_room_asks.ask_agent(
            world.db, world.home, {"_agent_id": world.scout, "to": "Ada", "body": BODY, "wait_seconds": seconds}))


async def _asks_while_holding_the_room(world, lock, root, seconds, deliver):
    """Scout's turn holds the room and asks Ada with a wait; the delivery job runs meanwhile when ``deliver``."""
    async with room_turns.holding_the_room(_askers_plan(world, root)):
        lock.held = True
        waiting = _waiting_call(world, root, seconds)
        ask_id = await _the_ask_made(world)
        if deliver:
            await ask_jobs.deliver(ask_id)
        answer = await waiting
        lock.held = False
    return answer, ask_id


def test_a_wait_that_is_answered_returns_the_reply_inside_the_askers_turn_without_a_second_lock(world, asks,
                                                                                                room_lock):
    seen = []
    asks.script[asks.ada] = lambda db: seen.append((room_lock.held, len(room_lock.taken), room_in_flight(
        str(world.room.id))))
    root = posted(world)

    answer, ask_id = asyncio.run(_asks_while_holding_the_room(world, room_lock, root, WAIT_S, deliver=True))

    assert seen == [(True, 1, True)], "the asked turn ran while the asker's turn held the room, taking no lock"
    assert room_lock.taken == [f"{world.home}:{world.room.id}"]
    assert answer["success"] is True and answer["state"] == ASK_ANSWERED
    assert (answer["reply"], answer["replied_by"]) == (f"answer from {asks.ada}", "Ada")
    ask = the_ask(world, ask_id)
    assert (ask.waits, ask.state) == (True, ASK_ANSWERED)
    assert all(not job.idempotency_key.startswith("answer:") for job in queued(world)), "a waiting asker is not woken"


def test_a_wait_that_runs_out_times_the_ask_out_and_a_late_delivery_runs_nothing(world, asks, room_lock):
    root = posted(world)

    answer, ask_id = asyncio.run(_asks_while_holding_the_room(world, room_lock, root, 0.05, deliver=False))

    assert answer["success"] is False and (answer["state"], answer["reason"]) == (ASK_TIMED_OUT, REASON_NO_REPLY)
    asyncio.run(ask_jobs.deliver(ask_id))
    assert asks.calls == [] and the_ask(world, ask_id).state == ASK_TIMED_OUT


def test_an_asker_stopped_while_it_waits_leaves_the_ask_timed_out(world, asks):
    root = posted(world)

    async def _stopped():
        waiting = _waiting_call(world, root, WAIT_S)
        ask_id = await _the_ask_made(world)
        assert the_ask(world, ask_id).state == ASK_WAITING
        waiting.cancel()
        with suppress(asyncio.CancelledError):
            await waiting
        return ask_id

    ask_id = asyncio.run(_stopped())

    ask = the_ask(world, ask_id)
    assert (ask.state, ask.reason) == (ASK_TIMED_OUT, REASON_NO_REPLY)


class _AsksBack(FakeAgent):
    """Ada's turn asks Scout back, with a short wait, before it answers; every other agent as ``FakeAgent``."""

    asked_back = []

    async def stream_response_with_agent(self, *, agent_id, **kwargs):
        if agent_id == self.ada:
            turn = current_room_turn()
            self.asked_back.append(await handlers_room_asks.ask_agent(self.db, self.workspace_id, {
                "_agent_id": turn.agent_id, "to": "Scout", "body": "And what do you think?", "wait_seconds": 0.1}))
        async for chunk in super().stream_response_with_agent(agent_id=agent_id, **kwargs):
            yield chunk


def test_two_agents_that_wait_on_each_other_each_end_and_no_turn_is_left_running(world, asks, room_lock,
                                                                                 monkeypatch):
    _AsksBack.ada, _AsksBack.asked_back = asks.ada, []
    monkeypatch.setattr("services.rooms.turns.streaming_service",
                        lambda db, workspace_id: _AsksBack(db, workspace_id, asks.calls, asks.script))
    root = posted(world)
    started = time.monotonic()

    answer, _ = asyncio.run(_asks_while_holding_the_room(world, room_lock, root, WAIT_S, deliver=True))

    assert time.monotonic() - started < BOUND_S
    [back] = _AsksBack.asked_back
    assert (back["state"], back["reason"]) == (ASK_TIMED_OUT, REASON_NO_REPLY)
    assert answer["state"] == ASK_ANSWERED
    assert {ask.state for ask in ask_rows(world)} == {ASK_ANSWERED, ASK_TIMED_OUT}
    assert not room_in_flight(str(world.room.id)), "no turn is left running"
