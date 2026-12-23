"""Reading a stored prompt's test runs (PRD-294 §4.5): the latest run on a version, a run as the screen
reads it, a run's cost, and closing a run that stopped.

**A run that stopped.** The runner gives a run ``RUN_TIME_LIMIT`` from when it was started (its wait in the
queue included); past it the runner itself fails the run. A run still queued or running ``RUN_STALE_AFTER``
after it was started is one no process is running any more (the server restarted, or no job worker took
it): ``close_stopped_runs`` fails it with one sentence, when the prompt's runs are next read or a run of it
is next started. This module reads only models: ``prompt_versions`` reads it to know whether a draft was
tested.

The runs of a workspace's own prompts (PRD-307 §4.3) have the same columns in a table of their own; each read
takes it as ``runs``.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional
from uuid import UUID

from sqlalchemy import func, update
from sqlalchemy.orm import Session

from core.models.core import LLMUsage
from core.models.system_prompts import (
    RUN_ACTIVE_STATES,
    RUN_DONE,
    RUN_FAILED,
    RUN_QUEUED,
    RUN_RUNNING,
    PromptRunRoute,
    PromptRunSummary,
    SystemPromptTestRun,
    SystemPromptVersion,
)

EXECUTION_PREFIX = "prompt_test"
RUN_TIME_LIMIT = timedelta(minutes=30)
RUN_STALE_AFTER = RUN_TIME_LIMIT + timedelta(minutes=15)
NEVER_STARTED = "The run never started: no job worker took it. Start it again."
STOPPED = "The run stopped before it finished (the server restarted). Start it again."
_NO_SYNC = {"synchronize_session": False}
NO_NAMES: Mapping[int, str] = MappingProxyType({})


def execution_id(run_id: object) -> str:
    """The ``llm_usage.execution_id`` of every model call a run makes, so the run's spend can be summed."""
    return f"{EXECUTION_PREFIX}:{run_id}"


def run_cost(db: Session, run_id: object) -> float:
    """The sum of the run's ``llm_usage.total_cost``, its answers' calls and its judge's alike."""
    total = (db.query(func.coalesce(func.sum(LLMUsage.total_cost), 0.0))
             .filter(LLMUsage.execution_id == execution_id(run_id)).scalar())
    return float(total or 0.0)


def close_stopped_runs(db: Session, prompt_id: Optional[UUID] = None, now: Optional[datetime] = None) -> int:
    """Fail every run (of ``prompt_id``, or of any prompt) still queued or running ``RUN_STALE_AFTER`` after
    it was started; how many. Commits."""
    return close_stopped(db, SystemPromptTestRun, *(() if prompt_id is None else (SystemPromptTestRun.prompt_id == prompt_id,)),
                         now=now)


def close_stopped(db: Session, runs: Any, *where: Any, now: Optional[datetime] = None) -> int:
    """``close_stopped_runs`` over the table ``runs``, on the runs ``where`` picks."""
    moment = now or datetime.utcnow()
    closed = 0
    for state, why in ((RUN_QUEUED, NEVER_STARTED), (RUN_RUNNING, STOPPED)):
        statement = update(runs).where(runs.state == state, runs.started_at < moment - RUN_STALE_AFTER, *where)
        closed += int(db.execute(statement.values(state=RUN_FAILED, error=why, finished_at=moment),
                                 execution_options=_NO_SYNC).rowcount or 0)
    db.commit()
    return closed


def latest_runs(db: Session, version_ids: Iterable[UUID], runs: Any = SystemPromptTestRun) -> Dict[UUID, Any]:
    """The latest run (by when it was started) of each version that has one."""
    wanted = list(version_ids)
    if not wanted:
        return {}
    rows = db.query(runs).filter(runs.draft_version_id.in_(wanted)).order_by(runs.started_at.asc()).all()
    return {row.draft_version_id: row for row in rows}  # the last one written wins: the latest


def finished_run(db: Session, version_id: UUID, runs: Any = SystemPromptTestRun) -> Any:
    """The latest run on ``version_id`` that finished (``done``), or None: Make live without it is D18's."""
    return (db.query(runs).filter(runs.draft_version_id == version_id, runs.state == RUN_DONE)
            .order_by(runs.started_at.desc()).first())


def draft_is_being_tested(db: Session, version_id: UUID, runs: Any = SystemPromptTestRun) -> bool:
    """Whether a run of the draft ``version_id`` is queued or running (deleting the draft would cascade it)."""
    return db.query(runs.id).filter(
        runs.draft_version_id == version_id, runs.state.in_(RUN_ACTIVE_STATES)).first() is not None


def version_numbers(db: Session, prompt_id: UUID) -> Dict[UUID, int]:
    """Each version of the prompt's number, by its id."""
    rows = (db.query(SystemPromptVersion.id, SystemPromptVersion.version_number)
            .filter(SystemPromptVersion.prompt_id == prompt_id).all())
    return {version_id: number for version_id, number in rows}


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def run_summary(run: Any, numbers: Mapping[UUID, int],
                names: Mapping[int, str] = NO_NAMES) -> PromptRunSummary:
    """The run without its per-case results, with its two versions' numbers and, from ``names`` (``users.id`` to
    display name, read once for a whole answer), the name of the person who started it."""
    return PromptRunSummary(
        id=str(run.id), state=run.state,
        started_by_name=names.get(run.started_by) if run.started_by is not None else None,
        draft_version_id=str(run.draft_version_id), draft_version_number=numbers.get(run.draft_version_id),
        live_version_id=str(run.live_version_id) if run.live_version_id else None,
        live_version_number=numbers.get(run.live_version_id) if run.live_version_id else None,
        route=PromptRunRoute(service=run.route_service, provider=run.route_provider, model=run.route_model),
        started_by=run.started_by, started_at=run.started_at.isoformat(), finished_at=_iso(run.finished_at),
        error=run.error, cases_run=run.cases_run, answers_changed=run.answers_changed,
        draft_passed=run.draft_passed, draft_failed=run.draft_failed, live_passed=run.live_passed,
        live_failed=run.live_failed, total_cost=float(run.total_cost or 0.0),
    )


__all__ = [
    "EXECUTION_PREFIX", "NEVER_STARTED", "NO_NAMES", "RUN_STALE_AFTER", "RUN_TIME_LIMIT", "STOPPED", "close_stopped", "close_stopped_runs",
    "draft_is_being_tested", "execution_id", "finished_run", "latest_runs", "run_cost", "run_summary", "version_numbers",
]
