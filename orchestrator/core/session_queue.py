"""
Session-Scoped Execution Queue
==============================

Ensures that concurrent requests for the SAME chat session are serialized.
Prevents race conditions where two parallel requests corrupt shared state
(message history, memory writes, tool execution).

Different sessions run in full parallel — only same-session requests queue.

The order holds across API workers: a request first waits for this process's lock,
then for the one every worker shares (``services.rooms.room_lock``, in Redis). Without
Redis, or while it cannot be reached, only this process's order holds, as on an install
with one worker.

Inspired by OpenClaw's "lane queues" pattern.

Usage:
    session_queue = get_session_queue()
    async with session_queue.acquire("ws123:chat456"):
        # Only one request per session executes here at a time
        response = await process_chat(...)
"""

import asyncio
import logging
import time
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from typing import Any, AsyncContextManager, Callable, Dict

logger = logging.getLogger(__name__)

# Stale lock cleanup threshold (seconds). Locks unused for this long get pruned.
_STALE_THRESHOLD = 300  # 5 minutes
_CLEANUP_INTERVAL = 60  # Run cleanup every 60 seconds
_ACQUIRE_TIMEOUT = 120  # Max wait time for a session, both locks together (seconds)
# What the person reads when the wait ran out (the stream's error frame carries it).
STILL_ANSWERING = "This chat is still answering an earlier message. Wait for it to finish, then send yours again."

# Holds a session against the other workers: (session key, the time.monotonic() to wait until).
AcrossWorkers = Callable[[str, float], AsyncContextManager[Any]]


def _this_process_only(session_key: str, until: float) -> AsyncContextManager[Any]:
    return nullcontext()


def _every_worker(session_key: str, until: float) -> AsyncContextManager[Any]:
    from services.rooms.room_lock import across_workers

    return across_workers(session_key, until)


class _SessionSlot:
    """A single session's lock + last-used timestamp."""
    __slots__ = ("lock", "last_used")

    def __init__(self):
        self.lock = asyncio.Lock()
        self.last_used = time.monotonic()

    def touch(self):
        self.last_used = time.monotonic()


class SessionQueue:
    """
    Per-session serial execution queue.

    Each unique session key gets its own asyncio.Lock.
    Requests with the same key wait in FIFO order.
    Different keys execute concurrently.
    ``across_workers`` holds the session against the other worker processes as well.
    """

    def __init__(self, across_workers: AcrossWorkers = _this_process_only):
        self._across_workers = across_workers
        self._slots: Dict[str, _SessionSlot] = {}
        self._slots_lock = asyncio.Lock()  # Protects the dict itself
        self._last_cleanup = time.monotonic()

    @asynccontextmanager
    async def acquire(self, session_key: str):
        """
        Acquire exclusive access for a session.

        Args:
            session_key: Unique session identifier (e.g. "{workspace_id}:{chat_id}")

        Yields:
            None — the block inside `async with` has exclusive session access.

        Raises:
            asyncio.TimeoutError: If the session could not be had within the timeout.
        """
        until = time.monotonic() + _ACQUIRE_TIMEOUT
        slot = await self._get_or_create_slot(session_key)

        try:
            await asyncio.wait_for(slot.lock.acquire(), timeout=_ACQUIRE_TIMEOUT)
        except asyncio.TimeoutError:
            raise self._timed_out(session_key) from None

        slot.touch()
        try:
            async with AsyncExitStack() as held:
                try:
                    await held.enter_async_context(self._across_workers(session_key, until))
                except asyncio.TimeoutError:
                    raise self._timed_out(session_key) from None
                logger.debug("[SessionQueue] Acquired lock for session %s", session_key)
                yield
        finally:
            slot.lock.release()
            slot.touch()
            logger.debug("[SessionQueue] Released lock for session %s", session_key)

        # Periodic cleanup (non-blocking)
        await self._maybe_cleanup()

    @staticmethod
    def _timed_out(session_key: str) -> asyncio.TimeoutError:
        """The wait's end, logged, in words a person can read."""
        logger.error("[SessionQueue] Timeout acquiring lock for session %s after %ds", session_key, _ACQUIRE_TIMEOUT)
        return asyncio.TimeoutError(STILL_ANSWERING)

    async def _get_or_create_slot(self, session_key: str) -> _SessionSlot:
        """Get existing slot or create a new one (thread-safe)."""
        async with self._slots_lock:
            if session_key not in self._slots:
                self._slots[session_key] = _SessionSlot()
                logger.debug("[SessionQueue] Created slot for session %s (total=%d)", session_key, len(self._slots))
            return self._slots[session_key]

    async def _maybe_cleanup(self):
        """Prune stale slots that haven't been used recently."""
        now = time.monotonic()
        if now - self._last_cleanup < _CLEANUP_INTERVAL:
            return

        async with self._slots_lock:
            self._last_cleanup = now
            stale_keys = [
                k for k, slot in self._slots.items()
                if not slot.lock.locked() and (now - slot.last_used) > _STALE_THRESHOLD
            ]
            for key in stale_keys:
                del self._slots[key]

            if stale_keys:
                logger.info(
                    "[SessionQueue] Cleaned up %d stale sessions (remaining=%d)",
                    len(stale_keys), len(self._slots),
                )

    @property
    def active_sessions(self) -> int:
        """Number of currently tracked sessions."""
        return len(self._slots)

    @property
    def locked_sessions(self) -> int:
        """Number of sessions with an active lock."""
        return sum(1 for slot in self._slots.values() if slot.lock.locked())


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_instance: SessionQueue | None = None


def get_session_queue() -> SessionQueue:
    """This process's SessionQueue, which also keeps its sessions in order with the other workers'."""
    global _instance
    if _instance is None:
        _instance = SessionQueue(across_workers=_every_worker)
        logger.info("[SessionQueue] Initialized global session queue")
    return _instance
