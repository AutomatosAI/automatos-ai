"""The tasks a chat turn starts, and how they end with it.

A turn runs its model call and its tool loop in tasks of their own, so their frames can be sent
while they run. Stop cancels the turn, not those tasks: left alone they went on calling the model
and running tools after the person pressed Stop, on a session the turn had already closed.

* ``begins`` starts such a task and keeps it on the turn's chat service.
* ``TurnWork.stop`` ends it. A model call is cancelled at once. A tool call that has already gone
  out may finish (an email half sent is worse than one sent), for at most ``CALL_OUT_SECONDS``;
  after it the work ends, so no further call and no further round starts.
* ``ends_its_work_with_the_turn`` stops whatever is still running when the turn ends, however it
  ends: answered, failed, stopped or closed early.

A tool call that goes out runs on a session of its own (``modules.tools.tool_router``), so it can
outlive the turn's session. Everything else the work does on the turn's session is over once
``stop`` returns or the call comes back.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from contextlib import aclosing
from typing import Any, AsyncGenerator, Awaitable, Callable, Coroutine, Tuple

logger = logging.getLogger(__name__)

Stream = Callable[..., AsyncGenerator[Any, None]]

CALL_OUT_SECONDS = 20.0   # how long a tool call already out may take once the turn has stopped
STOP_WAIT_SECONDS = 1.0   # how long a turn's end waits for a cancelled task to stop


class TurnWork:
    """One task a turn started."""

    def __init__(self, what: str, work: Coroutine[Any, Any, Any]) -> None:
        self._what = what
        self._calls_out = 0
        self._stopping = False
        self._collected = False
        self._task = asyncio.create_task(work)
        self._task.add_done_callback(self._ended)

    @property
    def running(self) -> bool:
        return not self._task.done()

    async def result(self) -> Any:
        """What the work returned; what it raised is raised here."""
        self._collected = True
        return await self._task

    async def sends_out(self, call: Callable[..., Awaitable[Any]], **given: Any) -> Any:
        """``await call(**given)``, a call that may finish once it has gone out. A turn that is
        stopping sends none, and one that stopped meanwhile goes no further than this call."""
        if self._stopping:
            raise asyncio.CancelledError(f"{self._what}: the turn was stopped")
        self._calls_out += 1
        try:
            answer = await call(**given)
        except Exception as error:
            if not self._stopping:
                raise
            logger.warning("[turn-work] %s: the call that was out failed after Stop", self._what, exc_info=True)
            raise asyncio.CancelledError(f"{self._what}: the turn was stopped") from error
        finally:
            self._calls_out -= 1
        if self._stopping:
            raise asyncio.CancelledError(f"{self._what}: the turn was stopped")
        return answer

    def tell_to_stop(self) -> bool:
        """Ask the work to end. True when it was cancelled just now, so it is worth a moment's wait;
        False when it had ended, was told before, or has a call out that may finish."""
        if self._task.done():
            self._say_what_nobody_collected()
            return False
        if self._stopping:
            return False
        self._stopping = True
        # The event loop keeps only a weak reference to a task. Until this one ends, the timer holds it,
        # and the timer goes with its loop: a task never outlives a loop that closed (a voice turn has
        # one of its own), so its sessions are given back.
        too_long = asyncio.get_running_loop().call_later(CALL_OUT_SECONDS, self._task.cancel)
        self._task.add_done_callback(lambda _task: too_long.cancel())
        if self._calls_out:
            logger.info("[turn-work] %s stops after the call that is out", self._what)
            return False
        self._task.cancel()
        return True

    async def stopped(self) -> None:
        """Wait, for a moment, until the cancelled work has ended."""
        _ended, running = await asyncio.wait({self._task}, timeout=STOP_WAIT_SECONDS)
        if running:
            logger.warning("[turn-work] %s is still stopping after the turn ended", self._what)

    async def stop(self) -> None:
        """End the work with the turn. Does nothing for work that has already ended."""
        if self.tell_to_stop():
            await self.stopped()

    def _ended(self, task: "asyncio.Task[Any]") -> None:
        if self._stopping:
            self._say_what_nobody_collected()

    def _say_what_nobody_collected(self) -> None:
        """Log a failure that no caller will be handed (the turn ended before it asked)."""
        if self._collected or self._task.cancelled():
            return
        error = self._task.exception()
        if error is not None:
            self._collected = True
            logger.warning("[turn-work] %s failed as the turn ended", self._what, exc_info=error)


def _still_running(chat: Any) -> Tuple[TurnWork, ...]:
    return tuple(work for work in getattr(chat, "_turn_work", None) or () if work.running)


def begins(chat: Any, what: str, work: Coroutine[Any, Any, Any]) -> TurnWork:
    """Start ``work`` as a task of the turn ``chat`` is answering. ``what`` names it in the log."""
    begun = TurnWork(what, work)
    chat._turn_work = (*_still_running(chat), begun)
    return begun


async def _stop_all(chat: Any) -> None:
    """Every task is told first, so none runs on while another is waited for."""
    told = [work for work in _still_running(chat) if work.tell_to_stop()]
    for work in told:
        await work.stopped()


def ends_its_work_with_the_turn(turn: Stream) -> Stream:
    """Wrap ``StreamingChatService.stream_response_with_agent``: when the turn ends, however it
    ends, the work it started is stopped. The turn is closed here first, in the same task."""
    @functools.wraps(turn)
    async def wrapped(chat: Any, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        try:
            async with aclosing(turn(chat, *args, **kwargs)) as chunks:
                async for chunk in chunks:
                    yield chunk
        finally:
            await _stop_all(chat)
    return wrapped


__all__ = ["CALL_OUT_SECONDS", "STOP_WAIT_SECONDS", "TurnWork", "begins", "ends_its_work_with_the_turn"]
