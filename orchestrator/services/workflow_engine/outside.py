"""An outside call: claimed and saved, then made with no database transaction open, then recorded.

A read is tried again a few times. For a change, the other system is always asked first whether the change is already there, so
a run that was killed after it, or before its answer was saved, finds it and does not repeat it (rule 8)."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Mapping, Optional
from uuid import uuid4

from config import config
from core.models.approval_grants import GrantStatus
from core.models.workflow_definitions import OPEN_STATES
from services.workflow_engine import approvals, cards, journal
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call, CannotTell, Check, CheckFailed, NoAnswer
from services.workflow_engine.format import rules
from services.workflow_engine.format.kinds import fit
from services.workflow_engine.format.spec import ROLES, Step
from services.workflow_engine.format.values import look_up, seconds
from services.workflow_engine.moving import Claim, Moving
from services.workflow_engine.people import person_in

logger = logging.getLogger(__name__)

# How long after its time limit a call still counts as being made. After that, whoever made it is taken for dead.
LATE = timedelta(seconds=30)
ADMINS = [f"role:{ROLES[1]}"]
NOT_KNOWN = "The run ended while this was being done"
ANSWERED, FAILED, NO_ANSWER, CANNOT_TELL = "answered", "failed", "no answer", "cannot tell"


@dataclass(frozen=True)
class Outcome:
    how: str
    gave: Optional[Mapping[str, Any]] = None
    error: Optional[str] = None


# --- before the call: the run's row is locked --------------------------------------------------------------------------

def go(moving: Moving, step: Step) -> None:
    entry, check = moving.entry(step["id"]), CATALOGUE[step["check"]]
    if entry.get("asked") and not _admins_answered(moving, step):
        return
    entry = moving.entry(step["id"])
    waits_until = journal.moment((entry.get("call") or {}).get("until") or entry.get("again_at"))
    if waits_until is not None and moving.now < waits_until:
        moving.looks.append(waits_until)
        return
    if check.spec.changes and not approvals.cleared(moving, step):
        return
    _claim(moving, step, check, entry)


def _claim(moving: Moving, step: Step, check: Check, entry: Mapping[str, Any]) -> None:
    token, now = uuid4().hex, moving.now
    by = approvals.acts_for(moving, step) if check.spec.changes else None
    call = Call(moving.run.workspace_id, moving.run.id, step["id"], moving.filled(step.get("with", {})), by)
    until = now + timedelta(seconds=check.timeout_seconds) + LATE
    moving.write(step["id"], state=journal.WORKING, began=entry.get("began") or now.isoformat(), acts_for=by, why=None, since=None,
                 stuck=None, again_at=None, call={"token": token, "until": until.isoformat(), "started": now.isoformat(),
                                                  "inputs": dict(call.inputs)})
    moving.looks.append(until)
    moving.claims.append(Claim(moving.run.id, step["check"], token, call, ask_first=not entry.get("did_not_happen")))


# --- the call: no lock, no transaction ----------------------------------------------------------------------------------

async def make(claim: Claim) -> Outcome:
    check = CATALOGUE[claim.check]
    try:
        async with asyncio.timeout(check.timeout_seconds):
            gave = await check.already(claim.call) if check.already is not None and claim.ask_first else None
            if gave is None:
                gave = await check.do(claim.call)
        return Outcome(ANSWERED, _typed(check, gave))
    except CheckFailed as problem:
        return Outcome(FAILED, error=str(problem))
    except CannotTell as problem:
        return Outcome(CANNOT_TELL, error=str(problem))
    except NoAnswer as problem:
        return Outcome(NO_ANSWER, error=str(problem))
    except TimeoutError:
        return Outcome(NO_ANSWER, error=f"No answer in {check.timeout_seconds:g} seconds")
    except Exception:  # noqa: BLE001 -- a fault in one check is that step's error, with its trace in the log
        logger.exception("[workflows] %s broke in step %s of run %s", claim.check, claim.call.step, claim.run_id)
        return Outcome(NO_ANSWER, error=f"{check.title} broke. The server's log says why")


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
    step, check = moving.step(step_id), CATALOGUE[claim.check]
    moving.write(step_id, call=None, last_call={"started": entry["call"]["started"], "inputs": entry["call"]["inputs"]})
    if outcome.how != ANSWERED and moving.run.state not in OPEN_STATES:
        moving.write(step_id, state=journal.STOPPED, ended=moving.now.isoformat(), error=outcome.error, why=NOT_KNOWN)
    elif outcome.how == ANSWERED:
        _answered(moving, step, dict(outcome.gave or {}))
    elif outcome.how == FAILED:
        moving.fails(step_id, outcome.error or "It failed")
    elif outcome.how == CANNOT_TELL:
        _ask_admins(moving, step, check, outcome.error)
    else:
        _no_answer(moving, step, check, outcome.error or "No answer")
    return True


def _answered(moving: Moving, step: Step, gave: Mapping[str, Any]) -> None:
    if "until" in step and not rules.holds(step["until"], lambda path: look_up(path, gave)):
        moving.write(step["id"], so_far=dict(gave), error=None, tries=None)
        _ask_later(moving, step, "; ".join(rules.seen(step["until"], lambda path: look_up(path, gave))))
        return
    found = {"failed": False, "error": ""} if step.get("may_fail") else gave
    moving.done(step["id"], found, answer=dict(gave), so_far=None, tries=None)


def _ask_later(moving: Moving, step: Step, why: str) -> None:
    """An ``until`` that does not hold yet, or that got no answer this time."""
    began = journal.moment(moving.entry(step["id"])["began"]) or moving.now
    patience = step.get("give_up_after", config.WORKFLOW_GIVE_UP_AFTER)
    if moving.now >= began + timedelta(seconds=seconds(patience)):
        moving.fails(step["id"], f"Gave up after {patience}. {why}")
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
    moving.write(step["id"], asked=card.id, error=error, tries=None)
    moving.waits(step["id"], f"Nobody can tell whether this happened: {says}. Waiting for an owner or admin to look")


def _admins_answered(moving: Moving, step: Step) -> bool:
    """Whether the step may go on. "It happened" ends it, "it did not" lets it be made again."""
    card = next(one for one in moving.cards(step["id"]) if one.id == moving.entry(step["id"])["asked"])
    if card.status != GrantStatus.GRANTED.value:
        return False
    if card.details["answer"] == cards.HAPPENED:
        found = {"failed": False, "error": ""} if step.get("may_fail") else card.details["gave"]
        moving.done(step["id"], found, answer=card.details["gave"], asked=None, said_by=person_in(card.granted_by))
        return False
    moving.write(step["id"], asked=None, did_not_happen=True, again_at=None)
    return True
