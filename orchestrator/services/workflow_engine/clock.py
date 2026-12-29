"""PRD-320 US-103: the engine's own scheduler job.

It is apart from the Missions tick, which takes runs one after another and waits for their agents. Each run here is moved in a
task of its own, with a database session of its own, and the tick waits for none of them."""
from __future__ import annotations

import asyncio
import functools
import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set
from uuid import UUID

from sqlalchemy import String, and_, cast, exists, func, or_
from sqlalchemy.dialects.postgresql import JSONPATH
from sqlalchemy.orm import Session

from config import config
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import RunState, TaskState
from core.models.workflow_definitions import OPEN_STATES, WorkflowRun
from services.workflow_engine import due, event_bridge, move, notices, signals, webhook_deliveries
from services.workflow_engine.calls import make
from services.workflow_engine.moving import Claim

logger = logging.getLogger(__name__)

JOB_ID = "workflow_tick"
PURGE_INTERVAL_SECONDS = 3600.0
# A run's own Mission says more than the run does when someone paused, resumed or stopped it from the Missions side.
_NOT_THE_SAME = or_(OrchestrationRun.id.is_(None), OrchestrationRun.state != WorkflowRun.state)
# A step has an agent at work whose task has ended. The step names its task, so an old try's task does not count.
_ITS_AGENT_HAS_ENDED = and_(WorkflowRun.state == RunState.RUNNING.value, exists().where(
    OrchestrationTask.run_id == WorkflowRun.mission_id,
    OrchestrationTask.state.in_((TaskState.VERIFIED.value, TaskState.FAILED.value, TaskState.SKIPPED.value)),
    func.jsonb_path_exists(WorkflowRun.record, cast('$.steps.* ? (@.state == "working" && @.task == $task)', JSONPATH),
                           func.jsonb_build_object("task", cast(OrchestrationTask.id, String)))))


class WorkflowClock:
    """The runs that this process is moving now, and the calls it is making."""

    def __init__(self, sessions: Optional[Callable[[], Session]] = None) -> None:
        self._sessions = sessions
        self._moving: Dict[UUID, asyncio.Task] = {}
        self._calls: Set[asyncio.Task] = set()
        self._room = asyncio.Semaphore(config.WORKFLOW_RUNS_AT_ONCE)
        self._last_purge_at = 0.0

    async def start(self, scheduler: Any) -> None:
        scheduler.add_job(self.tick, "interval", seconds=config.WORKFLOW_TICK_SECONDS, id=JOB_ID, replace_existing=True,
                          max_instances=1, coalesce=True)
        logger.info("[workflows] runs are moved every %ds", config.WORKFLOW_TICK_SECONDS)

    async def tick(self) -> int:
        """Start what is due, drain events, sweep claimed signals, and move runs."""
        await self._start_what_is_due()
        await self._maybe_purge_deliveries()
        await self._drain_events_and_signals()
        try:
            due = await asyncio.to_thread(self._with_session, runs_to_look_at)
        except Exception:  # noqa: BLE001 -- the next tick looks again
            logger.exception("[workflows] the runs to move could not be read")
            return 0
        started = [run_id for run_id in due if run_id not in self._moving]
        for run_id in started:
            task = asyncio.create_task(self._move(run_id))
            self._moving[run_id] = task
            task.add_done_callback(lambda _done, run_id=run_id: self._moving.pop(run_id, None))
        return len(started)

    async def _maybe_purge_deliveries(self) -> None:
        now_mono = time.monotonic()
        if self._last_purge_at and (now_mono - self._last_purge_at) < PURGE_INTERVAL_SECONDS:
            return
        self._last_purge_at = now_mono
        try:
            deleted = await asyncio.to_thread(self._with_session, self._purge_deliveries)
            if deleted:
                logger.info("[workflows] purged %d expired webhook delivery rows", deleted)
        except Exception:  # noqa: BLE001 -- next hourly sweep retries
            logger.exception("[workflows] expired webhook deliveries could not be purged")

    @staticmethod
    def _purge_deliveries(db: Session) -> int:
        deleted = webhook_deliveries.purge_expired_deliveries(db)
        db.commit()
        return deleted

    async def _dispatch_moved(self, moved: move.Moved) -> None:
        for claim in moved.claims:
            task = asyncio.create_task(self._call(claim))
            self._calls.add(task)
            task.add_done_callback(self._calls.discard)
        await notices.send(self._open_session, moved)

    async def _drain_events_and_signals(self) -> None:
        try:
            drain_res = await asyncio.to_thread(self._with_session, event_bridge.drain_outbox)
            for moved in (drain_res.get("moved") if isinstance(drain_res, dict) else ()):
                await self._dispatch_moved(moved)
            for moved in await asyncio.to_thread(self._with_session, signals.sweep_claimed_waiters):
                await self._dispatch_moved(moved)
            await asyncio.to_thread(self._with_session, _purge_outbox)
        except Exception:  # noqa: BLE001 — next tick retries
            logger.exception("[workflows] event outbox drain or signal sweep failed")

    async def _start_what_is_due(self) -> None:
        try:
            for start_id in await asyncio.to_thread(self._with_session, due.to_look_at):
                await asyncio.to_thread(self._with_session, functools.partial(self._look, start_id=start_id))
        except Exception:  # noqa: BLE001 -- the next tick looks again, and the runs that are open go on
            logger.exception("[workflows] what is due could not be read")

    @staticmethod
    def _look(db: Session, start_id: UUID) -> None:
        try:
            due.look(db, start_id)
        except Exception:  # noqa: BLE001 -- one workflow's fault holds up no other; nothing of this look was saved, and its page says so
            logger.exception("[workflows] %s could not start what is due", start_id)
            db.rollback()
            due.could_not(db, start_id)

    async def settle(self) -> None:
        """Wait for all that is going on now. For tests, and for a clean stop."""
        while going := [*self._moving.values(), *self._calls]:
            await asyncio.gather(*going)

    async def _move(self, run_id: UUID) -> None:
        async with self._room:
            await self._then(run_id, lambda db: move.advance(db, run_id))

    async def _call(self, claim: Claim) -> None:
        """Holds no place among the runs: a check that never answers holds up only its own step."""
        outcome = await make(claim)
        await self._then(claim.run_id, lambda db: move.record_call(db, claim, outcome))

    async def _then(self, run_id: UUID, work: Callable[[Session], move.Moved]) -> None:
        try:
            moved = await asyncio.to_thread(self._with_session, work)
        except Exception:  # noqa: BLE001 -- one run's fault stops no other run; it is looked at again
            logger.exception("[workflows] run %s could not be moved", run_id)
            await self._say_that_it_broke(run_id)
            return
        for claim in moved.claims:
            task = asyncio.create_task(self._call(claim))
            self._calls.add(task)
            task.add_done_callback(self._calls.discard)
        await notices.send(self._open_session, moved)

    async def _say_that_it_broke(self, run_id: UUID) -> None:
        try:
            await asyncio.to_thread(self._with_session, lambda db: move.could_not(db, run_id))
        except Exception:  # noqa: BLE001 -- the database is what is wrong, most likely, and then every run says so in the log
            logger.exception("[workflows] run %s could not be marked", run_id)

    def _open_session(self) -> Session:
        if self._sessions is None:
            from core.database.database import SessionLocal

            return SessionLocal()
        return self._sessions()

    def _with_session(self, work: Callable[[Session], Any]) -> Any:
        db = self._open_session()
        try:
            return work(db)
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()


def runs_to_look_at(db: Session) -> List[UUID]:
    """The open runs that are due, whose agent has ended, or whose Mission was paused, resumed or ended by someone. And those that
    ended while nobody knew what became of a change. A run that could not be moved waits for its time, whatever the news.
    Longest due first."""
    past = WorkflowRun.look_again_at <= datetime.now(timezone.utc)
    news = and_(or_(_NOT_THE_SAME, _ITS_AGENT_HAS_ENDED), ~WorkflowRun.waits.contains([{"step": move.ENGINE}]))
    going = db.query(WorkflowRun.id).outerjoin(OrchestrationRun, OrchestrationRun.id == WorkflowRun.mission_id).filter(
        WorkflowRun.state.in_(OPEN_STATES), or_(WorkflowRun.look_again_at.is_(None), past, news))
    over = db.query(WorkflowRun.id).filter(WorkflowRun.state.notin_(OPEN_STATES), past)
    return [row.id for one in (going, over) for row in one.order_by(WorkflowRun.look_again_at.nullsfirst())]


_clock: Optional[WorkflowClock] = None


def get_workflow_clock() -> WorkflowClock:
    """The process's one clock."""
    global _clock
    if _clock is None:
        _clock = WorkflowClock()
    return _clock


def _purge_outbox(db: Session) -> int:
    count = event_bridge.purge_processed_outbox(db)
    if count:
        db.commit()
    return count


assert (RunState.RUNNING.value, RunState.PAUSED.value) == OPEN_STATES  # _NOT_THE_SAME compares the two words
