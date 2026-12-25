"""Concurrent background runner for coordinator agent steps (PRD-320 US-406).

The coordinator tick prepares dispatched agent steps on its own session and
hands them to ``CoordinatorStepRunner`` instead of awaiting them inline. Each
step runs in its own ``asyncio.Task`` bounded by a global concurrency cap so
agent steps of different runs never queue behind each other.

Design invariants:
- No shared SQLAlchemy ``Session``: each step executes its LLM/tool loop on its
  own agent session (``mission_step_runs.py``) and records its result +
  reconciles its run on a fresh ``SessionLocal`` via ``on_finished``.
- Explicit session ownership: ``CoordinatorStepRunner`` owns each launched
  step's agent session and closes it exactly once on completion, error,
  cancellation, or pre-start ``cancel_all()``.
- No double-dispatch: in-flight task IDs are tracked both per-runner and in a
  refcounted process-wide registry so overlapping ticks never dispatch the same
  step twice and stall detection skips steps actively running in this process.
- Per-run serialisation: ``acquire_run_lock(run_id)`` uses refcounted locks so
  entries are never evicted while waiters exist and never leak when idle.
- Dispatch slot capping: ``with_dispatch_slot_limit`` caps intra-run bursts to
  ``remaining_capacity()`` so excess tasks stay ``QUEUED`` for fresh Rule 12
  checks on the next tick.
- Clean shutdown: ``cancel_all()`` cancels all in-flight tasks, closes any
  unclaimed sessions, and awaits all tracked cleanup tasks.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Iterator, Optional, Set

from config import config
from core.observability.work_links import run_linked
from modules.tools.discovery.workflow_step_tools import a_step_of
from services.mission_step_runs import as_a_result, save_and_close
from services.pdlc.workflow_sandbox import run_step_with_workflow_sandbox

logger = logging.getLogger(__name__)

# Process-wide refcounted registry of task IDs actively executing in a
# background step. Read by MissionReconciler._detect_and_recover_stalls so
# long-running steps (e.g. max power mode >300s) are not falsely stalled while
# alive here, and multiple CoordinatorService instances never clobber each other.
_LIVE_TASK_COUNTS: Dict[Any, int] = {}

# Per-dispatch slot cap propagated via asyncio.to_thread into MissionDispatcher.
_dispatch_slot_limit: ContextVar[Optional[int]] = ContextVar(
    "coordinator_dispatch_slot_limit", default=None,
)

RunIoFn = Callable[[Dict[str, Any]], Awaitable[Any]]
OnFinishedFn = Callable[[Any, Any, int, Dict[str, Any]], Awaitable[None]]


@dataclass
class _RefLock:
    """An ``asyncio.Lock`` paired with an active waiter/holder reference count."""

    lock: asyncio.Lock
    refs: int = 0


def is_step_in_flight(task_id: Any) -> bool:
    """Whether ``task_id`` is actively running in a background step of this process."""
    return _LIVE_TASK_COUNTS.get(task_id, 0) > 0


def _increment_live(task_id: Any) -> None:
    _LIVE_TASK_COUNTS[task_id] = _LIVE_TASK_COUNTS.get(task_id, 0) + 1


def _decrement_live(task_id: Any) -> None:
    remaining = _LIVE_TASK_COUNTS.get(task_id, 0) - 1
    if remaining <= 0:
        _LIVE_TASK_COUNTS.pop(task_id, None)
    else:
        _LIVE_TASK_COUNTS[task_id] = remaining


@contextlib.contextmanager
def with_dispatch_slot_limit(limit: Optional[int]) -> Iterator[None]:
    """Bound ``MissionDispatcher.dispatch_ready`` slots for the current context."""
    token = _dispatch_slot_limit.set(limit)
    try:
        yield
    finally:
        _dispatch_slot_limit.reset(token)


def current_dispatch_slot_limit() -> Optional[int]:
    """Return the active dispatch slot cap for this context, or None if unbounded."""
    return _dispatch_slot_limit.get()


async def await_db_thread(func: Callable[..., Any], *args: Any) -> Any:
    """Run a short DB op on a worker thread and wait for it to settle on cancel.

    Prevents ``finally: db.close()`` from racing a still-running worker thread
    on the same SQLAlchemy ``Session`` when the outer task is cancelled.
    """
    op = asyncio.create_task(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(op)
    except asyncio.CancelledError:
        await asyncio.gather(op, return_exceptions=True)
        raise


class CoordinatorStepRunner:
    """Tracks and bounds background agent-step tasks across coordinator runs."""

    def __init__(self, max_concurrent: Optional[int] = None) -> None:
        cap = config.WORKFLOW_RUNS_AT_ONCE if max_concurrent is None else max_concurrent
        self._max_concurrent = max(1, int(cap))
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._in_flight: Dict[Any, asyncio.Task[None]] = {}
        self._unclaimed_sessions: Dict[Any, Any] = {}
        self._run_locks: Dict[Any, _RefLock] = {}
        self._cleanup_tasks: Set[asyncio.Task[None]] = set()

    def _ensure_loop_primitives(self) -> asyncio.Semaphore:
        """Bind semaphore and locks to the current running loop when idle."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._semaphore is None:
            if not self._in_flight:
                self._run_locks.clear()
            self._loop = loop
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        return self._semaphore

    @contextlib.asynccontextmanager
    async def acquire_run_lock(self, run_id: Any) -> AsyncIterator[None]:
        """Acquire ``run_id``'s lock with refcounting so idle entries never leak."""
        self._ensure_loop_primitives()
        entry = self._run_locks.get(run_id)
        if entry is None:
            entry = _RefLock(lock=asyncio.Lock())
            self._run_locks[run_id] = entry
        entry.refs += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.refs -= 1
            if entry.refs == 0 and self._run_locks.get(run_id) is entry:
                self._run_locks.pop(run_id, None)

    def is_run_busy(self, run_id: Any) -> bool:
        """Whether a background step or tick is currently holding ``run_id``'s lock."""
        entry = self._run_locks.get(run_id)
        return bool(entry is not None and entry.lock.locked())

    def remaining_capacity(self) -> int:
        """How many additional background agent steps may be dispatched right now."""
        return max(0, self._max_concurrent - len(self._in_flight))

    def has_capacity(self) -> bool:
        """Whether another background agent step may be dispatched now."""
        return self.remaining_capacity() > 0

    def in_flight_count(self) -> int:
        """Number of background agent steps currently running."""
        return len(self._in_flight)

    def in_flight_task_ids(self) -> Set[Any]:
        """Snapshot of task IDs currently running in the background."""
        return set(self._in_flight)

    def launch(
        self,
        *,
        step: Dict[str, Any],
        run_id: Any,
        agent_id: int,
        workflow: bool,
        links: Any,
        run_io: RunIoFn,
        on_finished: OnFinishedFn,
    ) -> bool:
        """Start ``step`` in a background task. Returns False if already in flight."""
        task_id = step["task"].id
        session = step.get("session")
        if task_id in self._in_flight or is_step_in_flight(task_id):
            logger.warning("Task %s is already in flight; skipping duplicate launch", task_id)
            self._schedule_session_close(session)
            return False

        self._ensure_loop_primitives()
        # Runner owns session teardown directly so pre-start cancellation or a
        # synchronous error in run_io never leaks or double-closes the session.
        step_for_io = {**step, "session": None} if session is not None else step
        try:
            bg_task = asyncio.create_task(
                self._run_step(
                    step=step_for_io,
                    run_id=run_id,
                    agent_id=agent_id,
                    workflow=workflow,
                    links=links,
                    run_io=run_io,
                    on_finished=on_finished,
                ),
                name=f"coordinator-step-{task_id}",
            )
        except BaseException:
            self._schedule_session_close(session)
            raise

        if session is not None:
            self._unclaimed_sessions[task_id] = session
        _increment_live(task_id)
        self._in_flight[task_id] = bg_task
        bg_task.add_done_callback(lambda _done, tid=task_id: self._on_task_done(tid))
        return True

    async def settle(self) -> None:
        """Wait for all currently in-flight background steps and cleanups to finish."""
        while pending := list(self._in_flight.values()):
            await asyncio.gather(*pending, return_exceptions=True)
        while cleanup := list(self._cleanup_tasks):
            await asyncio.gather(*cleanup, return_exceptions=True)

    async def cancel_all(self) -> None:
        """Cancel all in-flight background steps and close any remaining sessions."""
        while pending := list(self._in_flight.values()):
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        for task_id in list(self._in_flight):
            self._release_in_flight(task_id)
        for task_id in list(self._unclaimed_sessions):
            session = self._unclaimed_sessions.pop(task_id, None)
            if session is not None:
                await await_db_thread(save_and_close, session)
        while cleanup := list(self._cleanup_tasks):
            await asyncio.gather(*cleanup, return_exceptions=True)

    async def _execute_step_io(
        self,
        *,
        step: Dict[str, Any],
        workflow: bool,
        links: Any,
        run_io: RunIoFn,
        agent_id: Optional[int] = None,
    ) -> Any:
        task_id = step["task"].id
        try:
            async with self._ensure_loop_primitives():
                with a_step_of(workflow):
                    return await run_linked(
                        run_step_with_workflow_sandbox(
                            step, workflow=workflow, run_io=run_io, agent_id=agent_id,
                        ),
                        links,
                    )
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 — captured as step failure
            return exc
        finally:
            await self._close_owned_session(task_id)

    async def _run_step(
        self,
        *,
        step: Dict[str, Any],
        run_id: Any,
        agent_id: int,
        workflow: bool,
        links: Any,
        run_io: RunIoFn,
        on_finished: OnFinishedFn,
    ) -> None:
        task_id = step["task"].id
        outcome = await self._execute_step_io(
            step=step, workflow=workflow, links=links, run_io=run_io, agent_id=agent_id,
        )
        result = as_a_result(task_id, outcome)
        try:
            with a_step_of(False):
                async with self.acquire_run_lock(run_id):
                    await on_finished(run_id, task_id, agent_id, result)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — logged; one step never kills the loop
            logger.exception("Background step %s of run %s failed to record result", task_id, run_id)

    async def _close_owned_session(self, task_id: Any) -> None:
        session = self._unclaimed_sessions.pop(task_id, None)
        if session is not None:
            await await_db_thread(save_and_close, session)

    def _release_in_flight(self, task_id: Any) -> None:
        if self._in_flight.pop(task_id, None) is not None:
            _decrement_live(task_id)

    def _on_task_done(self, task_id: Any) -> None:
        self._release_in_flight(task_id)
        session = self._unclaimed_sessions.pop(task_id, None)
        if session is not None:
            self._schedule_session_close(session)

    def _schedule_session_close(self, session: Any) -> None:
        if session is None:
            return
        try:
            cleanup = asyncio.create_task(
                asyncio.to_thread(save_and_close, session),
                name="coordinator-session-cleanup",
            )
        except RuntimeError:
            save_and_close(session)
            return
        self._cleanup_tasks.add(cleanup)
        cleanup.add_done_callback(self._cleanup_tasks.discard)


__all__ = [
    "CoordinatorStepRunner",
    "await_db_thread",
    "current_dispatch_slot_limit",
    "is_step_in_flight",
    "with_dispatch_slot_limit",
]
