"""PRD-320 US-103: move one run as far as it can go now.

``advance`` locks the run's row, goes through its steps once in order, and commits. It makes no outside call: it returns the
claims, which the caller makes with no lock held, and ``record_call`` saves each answer. So one run never holds up another, and
two workers never make one call twice."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.orchestration import OrchestrationRun
from core.models.orchestration_enums import TERMINAL_RUN_STATES, RunState
from core.models.workflow_definitions import OPEN_STATES, PAUSED, RUNNING, STOPPED, WorkflowRun, WorkflowVersion
from modules.coordination.limit_pause import pause_at_limit
from services.budgets.holds import limit_reached
from services.workflow_engine import agents, approvals, ends, journal, notices, outside, work
from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.spec import Step, kind_of
from services.workflow_engine.format.values import look_up, seconds
from services.workflow_engine.moving import Claim, Moving, Refused, StepFailed

logger = logging.getLogger(__name__)


@dataclass
class Moved:
    """What is left to do once the run is saved: calls to make, and people to tell."""

    claims: List[Claim] = field(default_factory=list)
    tell: List[int] = field(default_factory=list)
    ended: Optional[UUID] = None


def advance(db: Session, run_id: UUID, *, now: Optional[datetime] = None) -> Moved:
    """Move the run, and commit. Nothing happens when another worker has it."""
    moving = hold(db, run_id, now, skip_locked=True)
    if moving is None:
        db.rollback()
        return Moved()
    if _follow_the_mission(moving):
        _steps(moving)
    return _save(moving)


def record_call(db: Session, claim: Claim, outcome: outside.Outcome, *, now: Optional[datetime] = None) -> Moved:
    """Save what an outside call did, and commit. Then move on, unless the run was paused or stopped meanwhile."""
    moving = hold(db, claim.run_id, now)
    if moving is None or not outside.record(moving, claim, outcome):
        db.rollback()
        return Moved()
    if moving.run.state in OPEN_STATES and _follow_the_mission(moving):
        _steps(moving)
    return _save(moving)


def hold(db: Session, run_id: UUID, now: Optional[datetime] = None, *, skip_locked: bool = False) -> Optional[Moving]:
    """The run with its row locked, or None. ``skip_locked``: also None when another worker has it, or it has ended."""
    query = db.query(WorkflowRun).filter(WorkflowRun.id == run_id)
    if skip_locked:
        query = query.filter(WorkflowRun.state.in_(OPEN_STATES))
    run = query.populate_existing().with_for_update(skip_locked=skip_locked).first()
    if run is None:
        return None
    version = db.get(WorkflowVersion, (run.definition_id, run.version))
    mission = db.get(OrchestrationRun, run.mission_id, populate_existing=True) if run.mission_id else None
    return Moving(db, run, mission, version.body, now or datetime.now(timezone.utc))


def _save(moving: Moving) -> Moved:
    run = moving.run
    if run.state in OPEN_STATES:
        _say_what_it_waits_for(moving)
        latest = moving.now + timedelta(seconds=config.WORKFLOW_LOOK_AGAIN_SECONDS)
        run.look_again_at = max(moving.now, min([latest, *moving.looks]))
    moving.db.flush()
    moved = Moved(moving.claims, [card.id for card in moving.tell], None if run.state in OPEN_STATES else run.id)
    moving.db.commit()
    return moved


# --- the Mission underneath ---------------------------------------------------------------------------------------------

def _follow_the_mission(moving: Moving) -> bool:
    """Whether steps may start now. A pause, a stop and the end of the Mission can come from anywhere that works on
    Missions, so its state is read each time (rule 12)."""
    run, mission = moving.run, moving.mission
    if mission is None or RunState(mission.state) in TERMINAL_RUN_STATES:
        ends.end(moving, STOPPED, _why_it_ended(mission))
        return False
    if mission.state == RunState.RUNNING.value:
        reason = limit_reached(moving.db, run.workspace_id)
        if reason is not None:
            pause_at_limit(moving.db, mission, reason)
    run.state = RUNNING if mission.state == RunState.RUNNING.value else PAUSED
    return run.state == RUNNING


def _why_it_ended(mission: Optional[OrchestrationRun]) -> str:
    if mission is None:
        return "Its Mission was deleted"
    return "Stopped" if mission.state == RunState.CANCELLED.value else f"Its Mission ended: {mission.stop_detail or mission.state}"


# --- the steps -------------------------------------------------------------------------------------------------------------

def _steps(moving: Moving) -> None:
    """Go through the steps once, each after all that it comes after."""
    try:
        for step_id in moving.graph.order:
            _step(moving, moving.step(step_id))
            if moving.state(step_id) == journal.FAILED:
                ends.end(moving, ends.FAILED, f"{moving.step(step_id)['title']}: {moving.entry(step_id)['why']}")
                return
    except Refused as no:
        ends.end(moving, STOPPED, str(no))
        return
    if all(moving.state(one) in journal.OVER for one in moving.graph.order):
        ends.end(moving, ends.FINISHED, "Finished")
        return
    notices.remind(moving)


def _step(moving: Moving, step: Step) -> None:
    state = moving.state(step["id"])
    if state in journal.OVER or state is None and not _ready(moving, step):
        return
    if state is None and _is_off(moving, step):
        return
    try:
        _GO[kind_of(step)](moving, step)
    except StepFailed as problem:
        moving.fails(step["id"], str(problem))


def _ready(moving: Moving, step: Step) -> bool:
    return all(moving.state(one) in journal.OVER for one in step.get("after", []))


def _is_off(moving: Moving, step: Step) -> bool:
    """Off the path: its rule does not hold, or all that comes before it is off."""
    after = step.get("after", [])
    if after and all(moving.state(one) == journal.OFF for one in after):
        moving.write(step["id"], state=journal.OFF, ended=moving.now.isoformat(), why="Everything before it was skipped")
        return True
    if "when" not in step:
        return False
    facts = moving.facts()
    seen = rules.seen(step["when"], lambda path: look_up(path, facts))
    holds = rules.holds(step["when"], lambda path: look_up(path, facts))
    moving.write(step["id"], rule=seen)
    if not holds:
        moving.write(step["id"], state=journal.OFF, ended=moving.now.isoformat(), why="; ".join(seen))
    return not holds


def _wait(moving: Moving, step: Step) -> None:
    wait, entry = step["wait"], moving.entry(step["id"])
    until = journal.moment(entry.get("until")) or _end_of(moving, wait)
    last = kinds.as_time(moving.filled(wait["no_later_than"])) if "no_later_than" in wait else None
    if last is not None and max(moving.now, until) > last:
        raise StepFailed(f"It is too late. It had to be no later than {last.isoformat()}")
    if moving.now >= until:
        moving.done(step["id"], {"at": moving.now.isoformat()})
        return
    moving.write(step["id"], until=until.isoformat())
    moving.waits(step["id"], f"Waiting until {until.isoformat()}", look=until)


def _end_of(moving: Moving, wait: Mapping[str, Any]) -> datetime:
    if "until" in wait:
        return kinds.as_time(moving.filled(wait["until"]))
    length = moving.filled(wait["for"])
    try:
        return moving.now + timedelta(seconds=seconds(length))
    except (ValueError, OverflowError) as problem:
        raise StepFailed(f"{length!r} is not a length of time") from problem


_GO: Dict[str, Callable[[Moving, Step], None]] = {
    "wait": _wait, "approval": approvals.go, "check": outside.go, "people": work.go, "agent": agents.go}


# --- for a list of runs -----------------------------------------------------------------------------------------------------

def _say_what_it_waits_for(moving: Moving) -> None:
    found = [{"step": one, "title": moving.step(one)["title"], "why": entry["why"], "since": entry["since"],
              **{name: entry[name] for name in ("stuck", "error") if name in entry}}
             for one in moving.graph.order if (entry := moving.entry(one)).get("state") == journal.WAITING]
    moving.run.waits = found
    moving.run.waiting_since = min((datetime.fromisoformat(one["since"]) for one in found), default=None)
