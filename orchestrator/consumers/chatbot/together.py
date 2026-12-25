"""Several waits made at the same time, answered in the order they were asked.

For the reads a chat turn makes before its first model call, which do not need one another. Each
call runs in a task of its own, so calls given here must not share a database session: a session is
for one task at a time.
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, List, Optional

LEFT_WAIT_SECONDS = 1.0   # how long a failed or stopped group waits for the calls it cancelled


async def together(*calls: Callable[[], Awaitable[Any]], at_once: Optional[int] = None,
                   finish_seconds: float = 0.0) -> List[Any]:
    """Every call's answer, in the order given, at most ``at_once`` of them running (None: all).
    The first failure is raised as it is, no further call begins, and the calls still running are
    cancelled, once they had ``finish_seconds`` to end by themselves; so are all of them, at once,
    when the caller is. One call alone is awaited in place."""
    if len(calls) < 2:
        return [await call() for call in calls]
    room, failed = asyncio.Semaphore(at_once or len(calls)), False

    async def one(call: Callable[[], Awaitable[Any]]) -> Any:
        nonlocal failed
        async with room:
            if failed:  # another call's failure made this room: the answer is wanted no more
                raise asyncio.CancelledError
            try:
                return await call()
            except Exception:
                failed = True
                raise

    tasks = [asyncio.create_task(one(call)) for call in calls]
    try:
        return list(await asyncio.gather(*tasks))
    except Exception:
        if finish_seconds:
            await asyncio.wait(tasks, timeout=finish_seconds)
        raise
    finally:
        left = [task for task in tasks if not task.done()]
        for task in left:
            task.cancel()
        if left:
            await asyncio.wait(left, timeout=LEFT_WAIT_SECONDS)


__all__ = ["together"]
