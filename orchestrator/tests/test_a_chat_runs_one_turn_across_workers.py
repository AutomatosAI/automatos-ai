"""One turn at a time in a chat, when the API runs several workers.

Two tabs, or a phone and the web app, reach different worker processes, and each process kept only its own turns in
order: both turns ran at once and neither read the other's reply. The queue every process uses
(``get_session_queue``) now also takes the lock the workers share.

Each "worker" here is a queue of its own on one shared Redis (``tests/helpers_room_lock.py``); no database.
"""
from __future__ import annotations

import asyncio
from typing import Any, List

import pytest

from core import session_queue
from core.session_queue import STILL_ANSWERING, SessionQueue
from services.rooms import room_lock
from tests.helpers_room_lock import SharedRedis, SharedRegistry, Unreachable, lock_of

CHAT = "ws-1:chat-1"
TURN_S = 0.03


@pytest.fixture
def workers(monkeypatch):
    """``workers(client)``: a function that starts one more worker's queue, on the Redis ``client``."""
    def _on(client: Any) -> Any:
        monkeypatch.setattr("services.chat_turns.get_turn_registry", lambda registry=SharedRegistry(client): registry)
        monkeypatch.setattr(room_lock, "POLL_S", 0.005)
        return _another_process

    def _another_process() -> SessionQueue:
        monkeypatch.setattr(session_queue, "_instance", None)
        return session_queue.get_session_queue()

    return _on


async def _turn(queue: SessionQueue, name: str, said: List[str], key: str = CHAT) -> None:
    async with queue.acquire(key):
        said.append(f"{name} starts")
        await asyncio.sleep(TURN_S)
        said.append(f"{name} ends")


def _both(first: SessionQueue, second: SessionQueue, other_key: str = CHAT) -> List[str]:
    said: List[str] = []

    async def run() -> None:
        await asyncio.gather(_turn(first, "web", said), _turn(second, "phone", said, other_key))

    asyncio.run(run())
    return said


def test_two_workers_turns_of_one_chat_never_overlap(workers):
    shared = SharedRedis()
    worker = workers(shared)

    said = _both(worker(), worker())

    assert said in (["web starts", "web ends", "phone starts", "phone ends"],
                    ["phone starts", "phone ends", "web starts", "web ends"])
    assert shared.values == {}, "nothing is left behind to hold the next turn up"


def test_two_chats_still_run_side_by_side(workers):
    worker = workers(SharedRedis())

    assert _both(worker(), worker(), "ws-1:chat-2")[:2] == ["web starts", "phone starts"]


@pytest.mark.parametrize("client", [None, Unreachable()], ids=["no redis", "redis does not answer"])
def test_without_redis_a_worker_keeps_its_own_turns_in_order(workers, client):
    queue = workers(client)()

    assert _both(queue, queue) == ["web starts", "web ends", "phone starts", "phone ends"]


def test_a_chat_busy_on_another_worker_says_so_and_leaves_its_lock(workers, monkeypatch):
    shared = SharedRedis()
    shared.values[lock_of(CHAT)] = "another turn's token"
    monkeypatch.setattr(session_queue, "_ACQUIRE_TIMEOUT", TURN_S)
    queue, said = workers(shared)(), []

    with pytest.raises(asyncio.TimeoutError, match="still answering an earlier message") as busy:
        asyncio.run(_turn(queue, "late", said))

    assert str(busy.value) == STILL_ANSWERING and said == []
    assert shared.values[lock_of(CHAT)] == "another turn's token"
    assert queue.locked_sessions == 0, "this worker's own lock is let go"


def test_a_turns_own_timeout_is_not_taken_for_a_busy_chat(workers):
    async def run() -> None:
        async with workers(SharedRedis())().acquire(CHAT):
            raise asyncio.TimeoutError("the model did not answer")

    with pytest.raises(asyncio.TimeoutError, match="the model did not answer"):
        asyncio.run(run())
