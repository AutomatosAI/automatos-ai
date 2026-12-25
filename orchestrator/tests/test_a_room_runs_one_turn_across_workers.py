"""One agent's turn at a time in a room, when the API runs several workers.

Each "worker" here has a session queue of its own, so nothing but the lock the workers share keeps two turns apart:

* two workers' turns never overlap, and the lock is gone after both;
* the first worker that waits has the next turn, before one that asks later;
* a wait that runs out is ``RoomBusy`` and leaves the holder's lock alone;
* a turn whose lock ran out clears neither the next turn's lock nor its "answering" marker;
* the lock is renewed while its turn runs;
* with no Redis, or one that cannot be reached, the turn runs as it does with one worker.

The shared Redis is a stand-in (``tests/helpers_room_lock.py``); no database.
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any, List

import pytest

from core.session_queue import SessionQueue
from services.chat_turns import _INFLIGHT_KEY
from services.rooms import room_lock
from services.rooms import turns as room_turns
from services.rooms.room_lock import RoomHold, held_by_any_worker
from tests.helpers_room_lock import SharedRedis, SharedRegistry, Unreachable, lock_of

QUICK_POLL_S = 0.005
TURN_S = 0.03
ANOTHERS = "another turn's token"


@pytest.fixture
def workers(monkeypatch):
    """Set the Redis every worker shares; each turn then runs as if on a worker of its own."""
    def _share(client: Any) -> Any:
        registry = SharedRegistry(client)
        for where in ("services.chat_turns", "services.rooms.turns"):
            monkeypatch.setattr(f"{where}.get_turn_registry", lambda: registry)
        return client

    monkeypatch.setattr(room_turns, "get_session_queue", SessionQueue)  # a new queue each time: another process's
    monkeypatch.setattr(room_lock, "POLL_S", QUICK_POLL_S)
    return _share


def _plan() -> room_turns.RoomTurnPlan:
    return room_turns.RoomTurnPlan(str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4()), 1, False, ())


async def _a_turn(plan: room_turns.RoomTurnPlan, name: str, said: List[str]) -> None:
    async with room_turns.holding_the_room(plan):
        said.append(f"{name} starts")
        await asyncio.sleep(TURN_S)
        said.append(f"{name} ends")


def test_two_workers_turns_in_one_room_never_overlap(workers):
    shared, plan, said = workers(SharedRedis()), _plan(), []

    async def _both() -> None:
        await asyncio.gather(_a_turn(plan, "first", said), _a_turn(plan, "second", said))

    asyncio.run(_both())

    assert said in (["first starts", "first ends", "second starts", "second ends"],
                    ["second starts", "second ends", "first starts", "first ends"])
    assert shared.values == {}, "no lock, place or marker is left behind"


def test_the_first_worker_that_waits_has_the_next_turn():
    shared = SharedRedis()
    running, waiting, later = (RoomHold(shared, "room", token) for token in ("running", "waiting", "later"))

    async def _in_order() -> List[bool]:
        took = [await running.take(), await waiting.take()]
        await running.let_go()
        return [*took, await later.take(), await waiting.take()]

    assert asyncio.run(_in_order()) == [True, False, False, True]


def test_a_wait_that_runs_out_is_a_busy_room_and_leaves_the_holders_lock(workers, monkeypatch):
    shared, plan, said = workers(SharedRedis()), _plan(), []
    shared.values[lock_of(plan.room_id)] = ANOTHERS
    monkeypatch.setattr(room_turns, "ROOM_WAIT_S", TURN_S)

    with pytest.raises(room_turns.RoomBusy):
        asyncio.run(_a_turn(plan, "late", said))

    assert said == []
    assert shared.values[lock_of(plan.room_id)] == ANOTHERS


def test_a_turn_whose_lock_ran_out_leaves_the_next_turns_lock_and_marker(workers):
    shared, plan = workers(SharedRedis()), _plan()
    marker = _INFLIGHT_KEY.format(chat_id=plan.room_id)

    async def _outlived() -> None:
        async with room_turns.holding_the_room(plan):
            shared.values[lock_of(plan.room_id)] = ANOTHERS

    asyncio.run(_outlived())

    assert shared.values[lock_of(plan.room_id)] == ANOTHERS
    assert marker in shared.values, "the room is still answering: the marker is the next turn's"


def test_the_lock_is_renewed_while_its_turn_runs(workers, monkeypatch):
    shared, plan = workers(SharedRedis()), _plan()
    monkeypatch.setattr(room_lock, "RENEW_EVERY_S", QUICK_POLL_S)

    asyncio.run(_a_turn(plan, "long", []))

    assert lock_of(plan.room_id) in shared.renewed


@pytest.mark.parametrize("client", [None, Unreachable()], ids=["no Redis", "Redis cannot be reached"])
def test_a_turn_still_runs_without_the_shared_lock(workers, client):
    workers(client)
    plan, said = _plan(), []

    asyncio.run(_a_turn(plan, "only", said))

    assert said == ["only starts", "only ends"]
    assert asyncio.run(held_by_any_worker(plan.room_id)) is False
