"""Read a provider's blocking stream in a worker thread, and stop it when nobody listens any more.

The SDK's stream is a blocking iterator, so it is read in a thread and each piece crosses to the
event loop through a queue. When the turn is stopped (its task is cancelled) or the listener
raises, the reader is told to stop: it sees that at its next piece and closes the response, which
ends the generation at the provider. It is not waited for: on a stalled connection its next piece
can be as late as the client's read timeout, and Stop must not hang on that.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import Executor
from typing import Any, Awaitable, Callable, Optional, TypeVar

from .base import start_blocking

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
# The end of the pieces on the queue between the reader thread and the event loop.
_END = object()


def _ended(task: "asyncio.Future[Any]") -> None:
    """Read a finished reader's exception, so one nobody awaits any more (its caller was cancelled,
    or its listener raised) never warns "exception was never retrieved"."""
    if not task.cancelled() and task.exception() is not None:
        logger.debug("A stream nobody waits for ended with %s", type(task.exception()).__name__)


async def read_live(read: Callable[[Callable[[Any], None], Callable[[], bool]], _T],
                    heard: Callable[[Any], Awaitable[None]], *, executor: Optional[Executor] = None) -> _T:
    """Run ``read(emit, stopped)`` in a worker thread and await ``heard(piece)`` for each piece it
    emits, in order. Returns what ``read`` returned, or raises what it raised, after its last piece
    was heard.

    ``read`` asks ``stopped()`` between pieces and closes its stream when that is true: the caller
    was cancelled, ``heard`` raised, or the event loop is gone. ``executor`` is the pool the thread
    comes from (``start_blocking``'s own when None)."""
    loop, handoff, stop = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()

    def emit(piece: Any) -> None:
        try:
            loop.call_soon_threadsafe(handoff.put_nowait, piece)
        except RuntimeError:  # the loop is closed (a call that ended): nobody listens
            stop.set()

    async def produce() -> _T:
        try:
            return await start_blocking(read, emit, stop.is_set, executor=executor)
        finally:
            handoff.put_nowait(_END)

    producer = asyncio.ensure_future(produce())
    producer.add_done_callback(_ended)
    try:
        while (piece := await handoff.get()) is not _END:
            await heard(piece)
        return await producer
    finally:
        stop.set()


__all__ = ["read_live"]
