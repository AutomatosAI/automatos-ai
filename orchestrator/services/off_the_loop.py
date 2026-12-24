"""A blocking read, off the event loop, for work that Stop can cancel.

A chat turn reads its conversation and its lane through a synchronous session. On the event loop such
a read holds up every other stream of the worker, so it runs in a thread. ``asyncio.to_thread`` alone
is not enough for a turn: a cancelled turn would go on to close its session while the thread still
uses it. ``off_the_loop`` lets the thread finish first, then lets the cancellation through.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def off_the_loop(function: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """``function(*args, **kwargs)`` in a thread, with the caller's context variables. When the caller
    is cancelled, the cancellation is raised once the thread has ended."""
    work = asyncio.ensure_future(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        await _ended(work)
        raise


async def _ended(work: "asyncio.Future[Any]") -> None:
    """Wait for ``work``, however often the caller is cancelled meanwhile. Its error is logged: the
    caller was cancelled and raises that instead."""
    while not work.done():
        try:
            await asyncio.wait([work])
        except asyncio.CancelledError:
            continue
    if not work.cancelled() and work.exception() is not None:
        logger.warning("[off_the_loop] a cancelled turn's read failed", exc_info=work.exception())


__all__ = ["off_the_loop"]
