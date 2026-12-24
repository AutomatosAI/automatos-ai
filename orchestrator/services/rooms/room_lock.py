"""The room's lock across worker processes: one agent's turn at a time in a room, whichever worker runs it.

A lock in one process's memory keeps that process's turns in order, and an install runs several API workers. So
``services.rooms.turns.holding_the_room`` takes this lock for a room's turn, a Redis key of the room's, under the
room's own id: ``held_by_any_worker`` reads that key. The session queue (``core.session_queue``) takes the same kind
of lock for its sessions, under the session's key.

* **Whose it is.** The key holds a random token made for the turn. It is renewed and deleted only while it still
  holds that token (each a script Redis runs whole), so a turn never lets go of another turn's lock.
* **How long.** It lasts ``LOCK_TTL_S`` and is renewed every ``RENEW_EVERY_S`` while the turn runs, so the lock of a
  worker that died lets the room go by itself.
* **Whose turn is next.** The first worker that finds the room taken puts its token in a second, short-lived key and
  keeps it there while it waits. The room, once free, goes to that worker: a post with several agents, or a busy
  worker, cannot take the room again and again while another waits.
* **Without Redis**, or when it cannot be reached (``MAX_FAILURES`` tries), the turn runs under its own process's
  lock alone, as on an install with one worker. The failure is logged.

``held_by_any_worker`` says whether a turn holds the room now: a delivery reads it to know that the asker, which
waits inside its own turn on another worker, has the room (``services.rooms.ask_jobs``).
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

from redis.exceptions import RedisError

from services import chat_turns

logger = logging.getLogger(__name__)

LOCK_KEY = "room:turn:lock:{room_id}"
NEXT_KEY = "room:turn:next:{room_id}"
LOCK_TTL_S = 60.0
RENEW_EVERY_S = 15.0
NEXT_TTL_S = 3.0  # longer than a waiter's poll, so its place lasts while it waits and lapses soon after it stops
POLL_S = 0.25
MAX_FAILURES = 3

# KEYS: the lock, the next place. ARGV: the turn's token, the lock's and the place's length in milliseconds.
# 1 when the lock is this turn's now, 0 when it must wait.
TAKE = """
local holder = redis.call('GET', KEYS[1])
if holder == ARGV[1] then return 1 end
local waiting = redis.call('GET', KEYS[2])
if waiting and waiting ~= ARGV[1] then return 0 end
if holder then
  redis.call('SET', KEYS[2], ARGV[1], 'PX', ARGV[3])
  return 0
end
redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
redis.call('DEL', KEYS[2])
return 1
"""
RENEW = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('PEXPIRE', KEYS[1], ARGV[2]) end
return 0
"""
LET_GO = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""

_UNREACHABLE = (RedisError, OSError, asyncio.TimeoutError)


def _client() -> Optional[Any]:
    """The turn markers' Redis client (it retries nothing, so a call here is bounded); None without Redis."""
    return chat_turns.get_turn_registry()._client()


async def _bounded(call: Any) -> Any:
    return await asyncio.wait_for(call, chat_turns.REDIS_OP_TIMEOUT_S)


def _ms(seconds: float) -> int:
    return int(seconds * 1000)


@dataclass(frozen=True)
class RoomHold:
    """One turn's hold on a room: the client it was taken through (None without Redis) and the turn's token."""

    client: Optional[Any]
    room_id: str
    token: str

    @property
    def _lock(self) -> str:
        return LOCK_KEY.format(room_id=self.room_id)

    async def take(self) -> bool:
        """Whether the lock is this turn's now; when it is not, this turn may have the next place."""
        keys = (self._lock, NEXT_KEY.format(room_id=self.room_id))
        return bool(await _bounded(self.client.eval(TAKE, len(keys), *keys, self.token, _ms(LOCK_TTL_S),
                                                    _ms(NEXT_TTL_S))))

    async def keep_renewed(self) -> None:
        """Renew the lock until cancelled, or until it is no longer this turn's (logged)."""
        while True:
            await asyncio.sleep(RENEW_EVERY_S)
            try:
                ours = await _bounded(self.client.eval(RENEW, 1, self._lock, self.token, _ms(LOCK_TTL_S)))
            except _UNREACHABLE:
                logger.warning("[rooms] the lock of room %s could not be renewed", self.room_id, exc_info=True)
                continue
            if not ours:
                logger.warning("[rooms] the lock of room %s ran out while its turn runs", self.room_id)
                return

    async def is_anothers(self) -> bool:
        """Whether another turn holds the room now, this turn's lock having run out."""
        if self.client is None:
            return False
        try:
            holder = await _bounded(self.client.get(self._lock))
        except _UNREACHABLE:
            logger.warning("[rooms] the lock of room %s could not be read", self.room_id, exc_info=True)
            return False
        return holder is not None and holder != self.token

    async def let_go(self) -> None:
        """Delete the lock when it is still this turn's; one that cannot be deleted runs out by itself."""
        try:
            await _bounded(self.client.eval(LET_GO, 1, self._lock, self.token))
        except _UNREACHABLE:
            logger.warning("[rooms] the lock of room %s could not be let go", self.room_id, exc_info=True)


async def _wait_for_it(hold: RoomHold, until: float) -> bool:
    """True once the lock is this turn's; False when Redis cannot be reached. ``asyncio.TimeoutError`` when the room
    is still another worker's at ``until`` (``time.monotonic``); it is asked for at least once."""
    failures = 0
    while True:
        try:
            if await hold.take():
                return True
            failures = 0
        except _UNREACHABLE:
            failures += 1
            logger.warning("[rooms] the lock of room %s could not be asked for", hold.room_id, exc_info=True)
            if failures >= MAX_FAILURES:
                return False
        if time.monotonic() >= until:
            raise asyncio.TimeoutError
        await asyncio.sleep(POLL_S)


@asynccontextmanager
async def across_workers(room_id: str, until: float) -> AsyncIterator[RoomHold]:
    """Hold the room against every other worker for the block. ``asyncio.TimeoutError`` when it could not be had by
    ``until`` (``time.monotonic``)."""
    hold = RoomHold(_client(), str(room_id), uuid.uuid4().hex)
    if hold.client is None:
        yield hold
        return
    renewing: Optional[asyncio.Task] = None
    try:
        if await _wait_for_it(hold, until):
            renewing = asyncio.create_task(hold.keep_renewed(), name=f"room-lock-renew:{room_id}")
        yield hold
    finally:  # also when the wait was cancelled: the last try may have taken the lock
        if renewing is not None:
            renewing.cancel()
        await hold.let_go()


async def held_by_any_worker(room_id: str) -> bool:
    """Whether a turn holds the room now, in any worker; False without Redis, or when it cannot be reached."""
    client = _client()
    if client is None:
        return False
    try:
        return bool(await _bounded(client.exists(LOCK_KEY.format(room_id=room_id))))
    except _UNREACHABLE:
        logger.warning("[rooms] the lock of room %s could not be read", room_id, exc_info=True)
        return False


__all__ = ["LOCK_KEY", "NEXT_KEY", "RoomHold", "across_workers", "held_by_any_worker"]
