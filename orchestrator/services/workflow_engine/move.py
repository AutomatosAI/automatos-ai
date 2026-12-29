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

from sqlalchemy import or_
from sqlalchemy.orm import Session

from config import config
from core.models.orchestration import OrchestrationRun
from core.models.orchestration_enums import TERMINAL_RUN_STATES, RunState
from core.models.workflow_definitions import OPEN_STATES, PAUSED, RUNNING, STOPPED, WorkflowRun, WorkflowVersion
from core.workspaces.audit import AuditService
from modules.coordination.limit_pause import pause_at_limit
from services.budgets.holds import limit_reached
from services.workflow_engine import agents, approvals, each, ends, journal, notices, outside, reads, repeat, signals, store, tell, words, work
from services.workflow_engine.calls import Outcome
from services.workflow_engine.format import BadWorkflow, kinds, rules, transform
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.format.safe_regex import RegexLimitError
from services.workflow_engine.format.spec import Body, Step, kind_of
from services.workflow_engine.format.values import look_up, seconds
from services.workflow_engine.marks import resource
from services.workflow_engine.moving import Claim, Moving, Refused, StepFailed

logger = logging.getLogger(__name__)

UNREADABLE: Body = {"facts": {}, "steps": []}
# The row of a run's waits that is about the engine itself, and not about one of its steps.
ENGINE = ""
BROKE = "This run could not be moved. The server's log says why. It is tried again every few minutes"


@dataclass
class Moved:
    """What is left to do once the run is saved: calls to make, and people to tell."""

    claims: List[Claim] = field(default_factory=list)
    tell: List[int] = field(default_factory=list)
    stand_ins: List[int] = field(default_factory=list)
    called_off: List[int] = field(default_factory=list)
    ended: Optional[UUID] = None
    # Who ended it, when a person did.
    by: Optional[int] = None


def advance(db: Session, run_id: UUID, *, now: Optional[datetime] = None) -> Moved:
    """Move the run, and commit. Nothing happens when another worker has it."""
    moving = hold(db, run_id, now, skip_locked=True)
    if moving is None:
        db.rollback()
        return Moved()
    if moving.run.state not in OPEN_STATES:
        outside.settle(moving)
    elif _follow_the_mission(moving):
        _steps(moving)
    else:
        _watch(moving)
    return _save(moving)


def record_call(db: Session, claim: Claim, outcome: Outcome, *, now: Optional[datetime] = None) -> Moved:
    """Save what an outside call did, and commit. Then move on, unless the run was paused or stopped meanwhile."""
    moving = hold(db, claim.run_id, now)
    record = outside.record if claim.read is None else reads.record
    if moving is None or not record(moving, claim, outcome):
        db.rollback()
        return Moved()
    if moving.run.state in OPEN_STATES and _follow_the_mission(moving):
        _steps(moving)
    return _save(moving)


def hold(db: Session, run_id: UUID, now: Optional[datetime] = None, *, skip_locked: bool = False) -> Optional[Moving]:
    """The run with its row locked, or None. ``skip_locked``: also None when another worker has it, or it has ended
    and nothing is left to find out."""
    query = db.query(WorkflowRun).filter(WorkflowRun.id == run_id)
    if skip_locked:
        query = query.filter(or_(WorkflowRun.state.in_(OPEN_STATES), WorkflowRun.look_again_at.isnot(None)))
    run = query.populate_existing().with_for_update(skip_locked=skip_locked).first()
    if run is None:
        return None
    version = db.get(WorkflowVersion, (run.definition_id, run.version))
    mission = db.get(OrchestrationRun, run.mission_id, populate_existing=True) if run.mission_id else None
    return Moving(db, run, mission, _body(version), now or datetime.now(timezone.utc))


def _body(version: WorkflowVersion) -> Body:
    """What the file says. A file that this version of Automatos cannot read any more has no steps, which ends its run."""
    try:
        return store.body_of(version)
    except BadWorkflow as problem:
        logger.warning("[workflows] version %s of %s cannot be read any more: %s", version.version, version.definition_id, problem)
        return {**UNREADABLE, "problem": str(problem)}


def could_not(db: Session, run_id: UUID, *, now: Optional[datetime] = None) -> None:
    """A look at this run broke. Say so on the run, where people see it, and look again in some minutes."""
    now = now or datetime.now(timezone.utc)
    run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).with_for_update(skip_locked=True).first()
    if run is not None and run.state in OPEN_STATES:
        since = next((wait["since"] for wait in run.waits if wait["step"] == ENGINE), now.isoformat())
        others = [wait for wait in run.waits if wait["step"] != ENGINE]
        run.waits = [{"step": ENGINE, "title": "The engine", "why": BROKE, "since": since, "stuck": True}, *others]
        run.waiting_since = run.waiting_since or now
    if run is not None:
        run.look_again_at = now + timedelta(seconds=config.WORKFLOW_LOOK_AGAIN_SECONDS)
    db.commit()


def _save(moving: Moving) -> Moved:
    run = moving.run
    if run.state in OPEN_STATES:
        _say_what_it_waits_for(moving)
        latest = moving.now + timedelta(seconds=config.WORKFLOW_LOOK_AGAIN_SECONDS)
        run.look_again_at = max(moving.now, min([latest, *moving.looks]))
    else:
        run.look_again_at = moving.unsettled()
    moving.db.flush()
    moved = left_to_do(moving)
    moving.db.commit()
    return moved


def left_to_do(moving: Moving, by: Optional[int] = None) -> Moved:
    """Read before the commit, which empties what was read."""
    tell, stand_ins, called_off = ([card.id for card in some] for some in (moving.tell, moving.stand_ins, moving.called_off))
    return Moved(moving.claims, tell, stand_ins, called_off, moving.run.id if moving.ended else None, by)


# --- the Mission underneath ---------------------------------------------------------------------------------------------

def _follow_the_mission(moving: Moving) -> bool:
    """Whether steps may start now. A pause, a stop and the end of the Mission can come from anywhere that works on
    Missions, so its state is read each time (rule 12)."""
    run, mission = moving.run, moving.mission
    if mission is None or RunState(mission.state) in TERMINAL_RUN_STATES:
        ends.end(moving, STOPPED, _why_it_ended(mission))
        return False
    if "problem" in moving.body:
        ends.end(moving, ends.FAILED, f"This version of Automatos cannot read its file any more: {moving.body['problem']}")
        return False
    if mission.state == RunState.RUNNING.value:
        reason = limit_reached(moving.db, run.workspace_id)
        if reason is not None:
            pause_at_limit(moving.db, mission, reason)
    state = RUNNING if mission.state == RunState.RUNNING.value else PAUSED
    if state == PAUSED and run.state == RUNNING:  # paused on the Missions side, or at the spending limit
        AuditService(moving.db).add(run.workspace_id, None, "workflow_run:paused", **resource(run),
                                    details={"version": run.version, "why": mission.stop_detail})
    elif state == RUNNING and run.state == PAUSED:  # and let go again there, or because the limit was raised
        AuditService(moving.db).add(run.workspace_id, None, "workflow_run:resumed", **resource(run), details={"version": run.version})
    run.state = state
    run.record = journal.paused(run, mission.stop_detail if state == PAUSED else None)
    return state == RUNNING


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
        ends.end(moving, ends.FINISHED, _how_it_finished(moving))
        return
    notices.remind(moving)


def _watch(moving: Moving) -> None:
    """A paused run starts nothing. What people were asked to sign for it can still be signed, so it is still followed, and is taken
    back when its time is over."""
    try:
        for step_id in moving.all_steps() if moving.run.state in OPEN_STATES else ():
            step, entry = moving.step(step_id), moving.entry(step_id)
            check = moving.checks.get(step.get("check", "")) if "check" in step else None
            if entry.get("unsettled") and entry.get("state") not in journal.OVER and check is not None and check.spec.changes and check.take_back is not None:
                _step(moving, step)
    except Refused as no:
        ends.end(moving, STOPPED, str(no))


def _how_it_finished(moving: Moving) -> str:
    """``Finished``, and which way it went: nobody should take a skipped release for one that was made, or a release that had to
    be followed by a ticket for one that went well."""
    def titles(which: Callable[[journal.Entry], bool]) -> List[str]:
        return [moving.step(one)["title"] for one in moving.graph.order if which(moving.entry(one))]
    chosen = titles(lambda entry: entry["state"] == journal.DONE and "rule" in entry)
    failed = titles(lambda entry: entry.get("gave", {}).get("failed") is True)
    skipped = titles(lambda entry: entry["state"] == journal.OFF)
    said = [f"{how}: {words.listed(names)}" for how, names in (("Failed", failed), ("Done because of a rule", chosen), ("Skipped", skipped)) if names]
    return ". ".join(["Finished", *said])


def _step(moving: Moving, step: Step) -> None:
    state = moving.state(step["id"])
    if state in journal.OVER or state is None and not _ready(moving, step):
        return
    try:
        if state is None and _is_off(moving, step):
            return
        how = _GO[kind_of(step)]
        each.go(moving, step, how) if "for_each" in step else how(moving, step)
    except (StepFailed, RegexLimitError, transform.TransformError) as problem:
        moving.fails(step["id"], str(problem))


def _ready(moving: Moving, step: Step) -> bool:
    parsed = repeat.parse_attempt_key(step["id"])
    if parsed is not None:
        rep_id, attempt, _ = parsed
        return all(moving.state(repeat.attempt_key(rep_id, attempt, one)) in journal.OVER for one in step.get("after", []))
    return all(moving.state(one) in journal.OVER for one in step.get("after", []))


def _is_off(moving: Moving, step: Step) -> bool:
    """Off the path: its rule does not hold, or all that comes before it is off."""
    after = step.get("after", [])
    parsed = repeat.parse_attempt_key(step["id"])
    deps = [repeat.attempt_key(parsed[0], parsed[1], one) for one in after] if parsed is not None else after
    if deps and all(moving.state(one) == journal.OFF for one in deps):
        moving.write(step["id"], state=journal.OFF, ended=moving.now.isoformat(), why="Everything before it was skipped")
        return True
    if "when" not in step:
        return False
    facts = moving.facts(step["id"])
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
        raise StepFailed(f"It is too late. It had to be no later than {words.moment(last)}")
    if moving.now >= until:
        moving.done(step["id"], {"at": moving.now.isoformat()})
        return
    moving.write(step["id"], until=until.isoformat())
    moving.waits(step["id"], f"Waiting until {words.moment(until)}", look=until)


def _end_of(moving: Moving, wait: Mapping[str, Any]) -> datetime:
    if "until" in wait:
        return kinds.as_time(moving.filled(wait["until"]))
    length = moving.filled(wait["for"])
    try:
        return moving.now + timedelta(seconds=seconds(length))
    except (ValueError, OverflowError) as problem:
        raise StepFailed(f"{length!r} is not a length of time") from problem


def _transform(moving: Moving, step: Step) -> None:
    try:
        gave = transform.evaluate_step(step["transform"], step["gives"], moving.facts(step["id"]))
    except (transform.TransformError, transform.TransformCompileError, WrongType) as problem:
        raise StepFailed(str(problem)) from problem
    moving.done(step["id"], gave)


def _repeat(moving: Moving, step: Step) -> None:
    repeat.go(moving, step, _step)


_GO: Dict[str, Callable[[Moving, Step], None]] = {
    "wait": _wait, "wait_for_signal": signals.enter_wait_for_signal, "approval": approvals.go,
    "check": outside.go, "people": work.go, "agent": agents.go,
    "tell": tell.go, "transform": _transform, "repeat": _repeat}


# --- for a list of runs -----------------------------------------------------------------------------------------------------

def _say_what_it_waits_for(moving: Moving) -> None:
    found = [{"step": one, "title": moving.step(one)["title"], "why": entry["why"], "since": entry["since"],
              **{name: entry[name] for name in ("stuck", "error") if name in entry}}
             for one in moving.graph.order if (entry := moving.entry(one)).get("state") == journal.WAITING]
    moving.run.waits = found
    moving.run.waiting_since = min((datetime.fromisoformat(one["since"]) for one in found), default=None)
