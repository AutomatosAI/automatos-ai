"""A chat turn's own tasks end when the turn does.

The turn runs each model call and its tool loop in a task beside it (``turn_task``), so their frames
are sent while they work. A Stop cancels the turn, not a task the turn only listens to: the loop went
on calling tools and the model for a reply nobody would see.

Whoever opens the turn's database session ends those tasks before closing it (``ends_its_tasks``):
a chat's turn (``api.chat``) and a room's (``services.rooms``). It is not left to the generators in
between: a Stop may land in any of them, and one that is dropped rather than closed is cleaned up
only later. A turn nobody opened that way (a widget) keeps its tasks. A voice call ends its own
(``api.voice_retell``): the tool call under way finishes, since a caller who speaks over Auto did not
ask for it to be cut short, and nothing follows it.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any, AsyncIterator, Coroutine, List, Optional

logger = logging.getLogger(__name__)

#: How long an ended turn waits for the tasks it cancelled.
END_WAIT_SECONDS = 2.0

_tasks: ContextVar[Optional[List["asyncio.Task[Any]"]]] = ContextVar("chat_turn_tasks", default=None)


def turn_task(work: Coroutine[Any, Any, Any]) -> "asyncio.Task[Any]":
    """``work`` as a task of the turn running here, ended with it."""
    task = asyncio.create_task(work)
    tasks = _tasks.get()
    if tasks is not None:
        tasks.append(task)
    return task


@asynccontextmanager
async def ends_its_tasks() -> AsyncIterator[None]:
    """Around one turn: when it ends, however it ends, the tasks of it still running are cancelled and
    waited for, for a moment. After a turn that reached its end there are none. A thread such a task
    started ends on its own timeout, as it always did."""
    before, mine = _tasks.get(), []
    _tasks.set(mine)
    try:
        yield
    finally:
        _tasks.set(before)
        await _end([task for task in mine if not task.done()])


async def _end(running: List["asyncio.Task[Any]"]) -> None:
    if not running:
        return
    for task in running:
        task.cancel()
    ended, still_running = await asyncio.wait(running, timeout=END_WAIT_SECONDS)
    if still_running:
        logger.warning("[chat] %d task(s) still stopping after their turn ended", len(still_running))
    for task in ended:
        if not task.cancelled() and task.exception() is not None:
            logger.warning("[chat] a task failed as its turn ended", exc_info=task.exception())


__all__ = ["ends_its_tasks", "turn_task"]
