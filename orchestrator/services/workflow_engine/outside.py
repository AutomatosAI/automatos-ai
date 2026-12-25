"""An outside call: claimed and saved, then made with no database transaction open, then recorded.

A read is tried again a few times. For a change, the other system is always asked first whether the change is already there, so
a run that was killed after it, or before its answer was saved, finds it and does not repeat it (rule 8). A change that was sent
and never answered for is looked for before anything else is asked: a window that has closed since, a yes that has run out, and
the end of the run change nothing about what has already happened."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable, Mapping, Optional
from uuid import uuid4

from config import config
from core.models.approval_grants import GrantStatus
from core.models.workflow_definitions import OPEN_STATES
from services.workflow_engine import approvals, cards, changed, journal, words
from services.workflow_engine.checks.base import Call, CannotTell, Check, CheckFailed, NoAnswer
from services.workflow_engine.checks.here import GONE
from services.workflow_engine.format import rules
from services.workflow_engine.format.kinds import fit
from services.workflow_engine.format.spec import ROLES, Step
from services.workflow_engine.format.values import look_up, seconds
from services.workflow_engine.moving import Claim, Moving, StepFailed
from services.workflow_engine.people import person_in

logger = logging.getLogger(__name__)

# How long after its time limit a call still counts as being made. After that, whoever made it is taken for dead.
LATE = timedelta(seconds=30)
ADMINS = [f"role:{ROLES[1]}"]
ENDED_FIRST = "The run ended while this was being done"
NOT_THERE_AFTER_ALL = "The run ended, and this was not made"
STILL_NOT_KNOWN = "The run ended, and nobody knows whether this was made. Look there"
ANSWERED, FAILED, NO_ANSWER, CANNOT_TELL, NOT_THERE = "answered", "failed", "no answer", "cannot tell", "not there"


@dataclass(frozen=True)
class Outcome:
    how: str
    gave: Optional[Mapping[str, Any]] = None
    error: Optional[str] = None


# --- before the call: the run's row is locked --------------------------------------------------------------------------

def go(moving: Moving, step: Step) -> None:
    entry, check = moving.entry(step["id"]), moving.checks[step["check"]]
    if check.gone and not entry.get("unsettled"):
        raise StepFailed(GONE.format(name=step["check"]))
    if entry.get("asked") and not _admins_answered(moving, step):
        return
    entry = moving.entry(step["id"])
    waits_until = journal.moment((entry.get("call") or {}).get("until") or entry.get("again_at"))
    if waits_until is not None and moving.now < waits_until:
        moving.looks.append(waits_until)
        return
    if not check.spec.changes:
        _claim(moving, step, check, entry)
    elif entry.get("unsettled"):
        _claim(moving, step, check, entry, only_ask=True)
    elif approvals.cleared(moving, step):
        moving.write(step["id"], unsettled=True, acts_for=approvals.acts_for(moving, step), rests_on=approvals.rests_on(moving, step))
        _claim(moving, step, check, entry)


def settle(moving: Moving) -> None:
    """The run has ended. Find out what became of each change that was sent and never answered for, and make none."""
    for step_id in moving.graph.order:
        entry = moving.entry(step_id)
        if entry.get("unsettled") and entry.get("state") not in journal.OVER:
            due = journal.moment((entry.get("call") or {}).get("until") or entry.get("again_at"))
            if due is None or moving.now >= due:
                _claim(moving, moving.step(step_id), moving.checks[moving.step(step_id)["check"]], entry, only_ask=True)


def _claim(moving: Moving, step: Step, check: Check, entry: Mapping[str, Any], *, only_ask: bool = False) -> None:
    token, now = uuid4().hex, moving.now
    by = moving.entry(step["id"]).get("acts_for")
    call = Call(moving.run.workspace_id, moving.run.id, step["id"], moving.filled(step.get("with", {})), by)
    until = now + timedelta(seconds=check.timeout_seconds) + LATE
    moving.write(step["id"], state=journal.WORKING, began=entry.get("began") or now.isoformat(), why=None, since=None,
                 stuck=None, again_at=None, did_not_happen=None, call={"token": token, "until": until.isoformat(), "started": now.isoformat(),
                                                  "inputs": dict(call.inputs)})
    moving.looks.append(until)
    moving.claims.append(Claim(moving.run.id, check, token, call, only_ask, bool(entry.get("did_not_happen"))))


# --- the call: no lock, no transaction ----------------------------------------------------------------------------------

async def make(claim: Claim) -> Outcome:
    check = claim.check
    try:
        check.has_what_it_needs(claim.call.inputs)
        async with asyncio.timeout(check.timeout_seconds):
            gave = await _already(check, claim) if check.already is not None else None
            if gave is None and claim.only_ask:
                return Outcome(NOT_THERE)
            if gave is None:
                gave = await check.do(claim.call)
        return Outcome(ANSWERED, _typed(check, gave))
    except CheckFailed as problem:
        # That it cannot even be asked says nothing about a change that was sent before.
        return Outcome(CANNOT_TELL if claim.only_ask else FAILED, error=str(problem))
    except CannotTell as problem:
        return Outcome(CANNOT_TELL, error=str(problem))
    except NoAnswer as problem:
        return Outcome(NO_ANSWER, error=str(problem))
    except TimeoutError:
        return Outcome(NO_ANSWER, error=f"No answer in {check.timeout_seconds:g} seconds")
    except Exception:  # noqa: BLE001 -- a fault in one check is that step's error, with its trace in the log
        logger.exception("[workflows] %s broke in step %s of run %s", check.title, claim.call.step, claim.run_id)
        return Outcome(NO_ANSWER, error=f"{check.title} broke. The server's log says why")


async def _already(check: Check, claim: Claim) -> Optional[Mapping[str, Any]]:
    try:
        return await check.already(claim.call)
    except (NoAnswer, CannotTell):
        if claim.said_not:
            return None
        raise


def _typed(check: Check, gave: Mapping[str, Any]) -> Mapping[str, Any]:
    return {name: fit(gave[name], kind, name) for name, kind in check.spec.gives.items()}


# --- after the call: the run's row is locked again ------------------------------------------------------------------------

def record(moving: Moving, claim: Claim, outcome: Outcome) -> bool:
    """Save what the call did, also when the run was paused or stopped meanwhile. False when the call is not this step's any
    more: it came back after its claim ran out."""
    step_id = claim.call.step
    entry = moving.entry(step_id)
    if (entry.get("call") or {}).get("token") != claim.token:
        logger.warning("[workflows] a late answer for step %s of run %s was dropped", step_id, claim.run_id)
        return False
    step, check = moving.step(step_id), claim.check
    moving.write(step_id, call=None, last_call={"started": entry["call"]["started"], "inputs": entry["call"]["inputs"]})
    if outcome.how == ANSWERED:
        _answered(moving, step, check, dict(outcome.gave or {}))
    elif moving.run.state not in OPEN_STATES:
        _after_the_end(moving, step, check, outcome)
    else:
        _WHEN_NOT_ANSWERED[outcome.how](moving, step, check, outcome.error or outcome.how.capitalize())
    return True


def _not_there(moving: Moving, step: Step, check: Check, _error: str) -> None:
    moving.write(step["id"], unsettled=None, error=None)


def _failed(moving: Moving, step: Step, check: Check, error: str) -> None:
    if check.spec.changes:
        changed.not_made(moving, step, by=moving.entry(step["id"]).get("acts_for"), error=error)
    moving.write(step["id"], unsettled=None)
    moving.fails(step["id"], error)


def _after_the_end(moving: Moving, step: Step, check: Check, outcome: Outcome) -> None:
    """No answer, or a no, for a step of a run that has ended. A change is looked for a few times more."""
    entry, ended = moving.entry(step["id"]), moving.now.isoformat()
    if not entry.get("unsettled") or outcome.how in (FAILED, NOT_THERE):
        if entry.get("unsettled"):
            changed.not_made(moving, step, by=entry.get("acts_for"), error=outcome.error or NOT_THERE_AFTER_ALL)
        why = NOT_THERE_AFTER_ALL if check.spec.changes else ENDED_FIRST
        moving.write(step["id"], state=journal.STOPPED, ended=ended, error=outcome.error, why=why, unsettled=None)
        return
    tries = entry.get("tries", 0) + 1
    if outcome.how == CANNOT_TELL or tries >= config.WORKFLOW_CALL_TRIES:
        changed.nobody_knows(moving, step, by=entry.get("acts_for"), error=outcome.error)
        moving.write(step["id"], state=journal.STOPPED, ended=ended, error=outcome.error, why=STILL_NOT_KNOWN)
        return
    again = moving.now + timedelta(seconds=config.WORKFLOW_ASK_AGAIN_SECONDS * tries)
    moving.write(step["id"], tries=tries, error=outcome.error, again_at=again.isoformat())


def _answered(moving: Moving, step: Step, check: Check, gave: Mapping[str, Any]) -> None:
    if "until" in step and not rules.holds(step["until"], lambda path: look_up(path, gave)):
        moving.write(step["id"], so_far=dict(gave), error=None, tries=None)
        _ask_later(moving, step, "; ".join(rules.seen(step["until"], lambda path: look_up(path, gave))))
        return
    if "expect" in step and not rules.holds(step["expect"], lambda path: look_up(path, gave)):
        moving.write(step["id"], answer=dict(gave), so_far=None)
        moving.fails(step["id"], f"This is not as it has to be. {'; '.join(rules.seen(step['expect'], lambda path: look_up(path, gave)))}")
        return
    if check.spec.changes:
        changed.made(moving, step, by=moving.entry(step["id"]).get("acts_for"), gave=dict(gave))
    found = {"failed": False, "error": ""} if step.get("may_fail") else gave
    moving.done(step["id"], found, answer=dict(gave), so_far=None, tries=None, unsettled=None)


def _ask_later(moving: Moving, step: Step, why: str) -> None:
    """An ``until`` that does not hold yet, or that got no answer this time."""
    began = journal.moment(moving.entry(step["id"])["began"]) or moving.now
    patience = step.get("give_up_after", config.WORKFLOW_GIVE_UP_AFTER)
    if moving.now >= began + timedelta(seconds=seconds(patience)):
        moving.fails(step["id"], f"Gave up after {words.length(patience)}. {why}")
        return
    again = moving.now + timedelta(seconds=config.WORKFLOW_ASK_AGAIN_SECONDS)
    moving.write(step["id"], again_at=again.isoformat())
    moving.waits(step["id"], why, look=again)


def _no_answer(moving: Moving, step: Step, check: Check, error: str) -> None:
    tries = moving.entry(step["id"]).get("tries", 0) + 1
    moving.write(step["id"], tries=tries, error=error)
    if "until" in step:
        _ask_later(moving, step, error)
    elif tries < config.WORKFLOW_CALL_TRIES:
        again = moving.now + timedelta(seconds=config.WORKFLOW_ASK_AGAIN_SECONDS * tries)
        moving.write(step["id"], again_at=again.isoformat())
        moving.waits(step["id"], f"{error}. Trying again", look=again)
    elif check.spec.changes:
        _ask_admins(moving, step, check, error)
    else:
        moving.fails(step["id"], error)


# --- when nobody but a person can tell --------------------------------------------------------------------------------------

def _ask_admins(moving: Moving, step: Step, check: Check, error: Optional[str]) -> None:
    says = approvals.what(moving, step)["says"]
    card = moving.ask(step, cards.ASK, ADMINS, says=says, error=error, gives=dict(check.spec.gives))
    changed.nobody_knows(moving, step, by=moving.entry(step["id"]).get("acts_for"), error=error)
    moving.write(step["id"], asked=card.id, error=error, tries=None)
    moving.waits(step["id"], f"Nobody can tell whether this happened: {says}. Waiting for an owner or admin to look")


def _admins_answered(moving: Moving, step: Step) -> bool:
    """Whether the step may go on. "It happened" ends it, "it did not" lets it be made again."""
    card = next(one for one in moving.cards(step["id"]) if one.id == moving.entry(step["id"])["asked"])
    if card.status != GrantStatus.GRANTED.value:
        return False
    if card.details["answer"] == cards.HAPPENED:
        found = {"failed": False, "error": ""} if step.get("may_fail") else card.details["gave"]
        changed.made(moving, step, by=person_in(card.granted_by), gave=card.details["gave"], said_by_a_person=True)
        moving.done(step["id"], found, answer=card.details["gave"], asked=None, unsettled=None, said_by=person_in(card.granted_by))
        return False
    moving.write(step["id"], asked=None, unsettled=None, did_not_happen=True, again_at=None)
    return True


_WHEN_NOT_ANSWERED: Mapping[str, Callable[[Moving, Step, Check, str], None]] = {
    NOT_THERE: _not_there, FAILED: _failed, CANNOT_TELL: _ask_admins, NO_ANSWER: _no_answer}
