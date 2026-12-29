"""An outside call: claimed and saved, then made with no database transaction open (``calls``), then recorded.

A read is tried again a few times. For a change, the other system is always asked first whether the change is already there, so
a run that was killed after it, or before its answer was saved, finds it and does not repeat it (rule 8). A change that was sent
and never answered for is looked for before anything else is asked: a window that has closed since, a yes that has run out, and
the end of the run change nothing about what has already happened."""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any, Callable, Mapping, Optional
from uuid import uuid4

from config import config
from core.models.approval_grants import GrantStatus
from core.models.workflow_definitions import OPEN_STATES, PAUSED
from services.workflow_engine import approvals, cards, changed, journal, words
from services.workflow_engine.calls import ANSWERED, CANNOT_TELL, FAILED, NO_ANSWER, NOT_THERE, NOT_YET, Outcome
from services.workflow_engine.checks.base import Call, Check
from services.workflow_engine.checks.here import GONE
from services.workflow_engine.format import rules
from services.workflow_engine.format.safe_regex import RegexLimitError
from services.workflow_engine.format.spec import ROLES, Step
from services.workflow_engine.format.values import look_up, seconds
from services.workflow_engine.moving import LATE, Claim, Moving, StepFailed
from services.workflow_engine.people import person_in

logger = logging.getLogger(__name__)

ADMINS = [f"role:{ROLES[1]}"]
ENDED_FIRST = "The run ended while this was being done"
NOT_THERE_AFTER_ALL = "The run ended, and this was not made"
STILL_NOT_KNOWN = "The run ended, and nobody knows whether this was made. Look there"

# --- before the call: the run's row is locked --------------------------------------------------------------------------

def go(moving: Moving, step: Step) -> None:
    entry, check = moving.entry(step["id"]), moving.checks[step["check"]]
    if check.gone and not entry.get("unsettled"):
        raise StepFailed(GONE.format(name=step["check"]))
    if entry.get("asked") and not _admins_answered(moving, step):
        return
    _still_wanted(moving, step, check)
    entry = moving.entry(step["id"])
    waits_until = journal.moment((entry.get("call") or {}).get("until") or entry.get("again_at"))
    if waits_until is not None and moving.now < waits_until:
        moving.looks.append(waits_until)
        return
    if not check.spec.changes:
        if moving.run.state == PAUSED:
            return
        if check.take_back is not None and not entry.get("unsettled"):
            moving.write(step["id"], unsettled=True)
            entry = moving.entry(step["id"])
        _claim(moving, step, check, entry)
    elif entry.get("unsettled"):
        _claim(moving, step, check, entry, only_ask=True)
    elif moving.run.state == PAUSED:
        return  # an admin said that it did not happen. It is asked for again once the run goes on
    elif approvals.cleared(moving, step):
        moving.write(step["id"], unsettled=True, acts_for=approvals.acts_for(moving, step), rests_on=approvals.rests_on(moving, step))
        _claim(moving, step, check, entry)


def _still_wanted(moving: Moving, step: Step, check: Check) -> None:
    """People may take days to sign a change. If its window closes meanwhile, or a yes behind it is gone, it is taken back."""
    if not check.spec.changes:
        return
    entry = moving.entry(step["id"])
    if check.take_back is not None and entry.get("unsettled") and not entry.get("taking_back") and (why := approvals.lapsed(moving, step)):
        moving.write(step["id"], taking_back=why, again_at=None)


def settle(moving: Moving) -> None:
    """The run has ended. Find out what became of each change that was sent and never answered for, and make none."""
    for step_id in moving.all_steps():
        entry = moving.entry(step_id)
        if entry.get("unsettled") and entry.get("state") not in journal.OVER:
            step = moving.step(step_id)
            if "check" not in step:
                continue
            due = journal.moment((entry.get("call") or {}).get("until") or entry.get("again_at"))
            if due is None or moving.now >= due:
                _claim(moving, step, moving.checks[step["check"]], entry, only_ask=True)


def _claim(moving: Moving, step: Step, check: Check, entry: Mapping[str, Any], *, only_ask: bool = False) -> None:
    token, now = uuid4().hex, moving.now
    by = moving.entry(step["id"]).get("acts_for")
    call = Call(
        moving.run.workspace_id, moving.run.id, step["id"],
        moving.filled(step.get("with", {}), step["id"]), by,
        account=step.get("account"),
        declared_gives=step.get("gives") if "check" in step else None,
        is_recovery=only_ask,
    )
    until = now + timedelta(seconds=check.timeout_seconds) + LATE
    moving.write(step["id"], state=journal.WORKING, began=entry.get("began") or now.isoformat(), why=None, since=None,
                 stuck=None, again_at=None, did_not_happen=None, call={"token": token, "until": until.isoformat(), "started": now.isoformat(),
                                                  "inputs": dict(call.inputs)})
    moving.looks.append(until)
    not_wanted = only_ask and (moving.run.state not in OPEN_STATES or bool(entry.get("taking_back")))
    moving.claims.append(Claim(moving.run.id, check, token, call, only_ask, not_wanted, bool(entry.get("did_not_happen"))))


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
        _after_the_end(moving, step, claim, outcome)
    else:
        _WHEN_NOT_ANSWERED[outcome.how](moving, step, check, outcome.error or outcome.how.capitalize())
    return True


def _not_there(moving: Moving, step: Step, check: Check, _error: str) -> None:
    moving.write(step["id"], unsettled=None, error=None, taking_back=None)


def _failed(moving: Moving, step: Step, check: Check, error: str) -> None:
    if why := moving.entry(step["id"]).get("taking_back"):
        error = f"{why}. {error}"
    if check.spec.changes:
        changed.not_made(moving, step, by=moving.entry(step["id"]).get("acts_for"), error=error)
    moving.write(step["id"], unsettled=None)
    moving.fails(step["id"], error)


def _after_the_end(moving: Moving, step: Step, claim: Claim, outcome: Outcome) -> None:
    """No answer, or a no, for a step of a run that has ended. A change is looked for a few times more."""
    entry, ended, check = moving.entry(step["id"]), moving.now.isoformat(), claim.check
    if not entry.get("unsettled") or outcome.how in (FAILED, NOT_THERE):
        if entry.get("unsettled") and check.spec.changes:
            changed.not_made(moving, step, by=entry.get("acts_for"), error=outcome.error or NOT_THERE_AFTER_ALL)
        why = NOT_THERE_AFTER_ALL if check.spec.changes else ENDED_FIRST
        moving.write(step["id"], state=journal.STOPPED, ended=ended, error=outcome.error, why=why, unsettled=None)
        return
    if outcome.how == NOT_YET:
        # A call that was under way when the run ended did not take the change back yet, so that is next.
        wait = config.WORKFLOW_LOOK_AGAIN_SECONDS if claim.take_back or check.take_back is None else 0
        moving.write(step["id"], error=None, again_at=(moving.now + timedelta(seconds=wait)).isoformat())
        return
    tries = entry.get("tries", 0) + 1
    if outcome.how == CANNOT_TELL or tries >= config.WORKFLOW_CALL_TRIES:
        if check.spec.changes:
            changed.nobody_knows(moving, step, by=entry.get("acts_for"), error=outcome.error)
        why = STILL_NOT_KNOWN if check.spec.changes else ENDED_FIRST
        moving.write(step["id"], state=journal.STOPPED, ended=ended, error=outcome.error, why=why, unsettled=None)
        return
    again = moving.now + timedelta(seconds=config.WORKFLOW_ASK_AGAIN_SECONDS * tries)
    moving.write(step["id"], tries=tries, error=outcome.error, again_at=again.isoformat())


def _answered(moving: Moving, step: Step, check: Check, gave: Mapping[str, Any]) -> None:
    try:
        if "until" in step and not rules.holds(step["until"], lambda path: look_up(path, gave)):
            moving.write(step["id"], so_far=dict(gave), error=None, tries=None)
            _ask_later(moving, step, "; ".join(rules.seen(step["until"], lambda path: look_up(path, gave))))
            return
        if "expect" in step and not rules.holds(step["expect"], lambda path: look_up(path, gave)):
            moving.write(step["id"], answer=dict(gave), so_far=None)
            moving.fails(step["id"], f"This is not as it has to be. {'; '.join(rules.seen(step['expect'], lambda path: look_up(path, gave)))}")
            return
    except RegexLimitError as problem:
        moving.fails(step["id"], str(problem))
        return
    if check.spec.changes:
        changed.made(moving, step, by=moving.entry(step["id"]).get("acts_for"), gave=dict(gave))
    found = {"failed": False, "error": ""} if step.get("may_fail") else gave
    moving.done(step["id"], found, answer=dict(gave), so_far=None, tries=None, unsettled=None, taking_back=None)


def _ask_later(moving: Moving, step: Step, why: str) -> None:
    """An ``until`` that does not hold yet, or that got no answer this time."""
    began = journal.moment(moving.entry(step["id"])["began"]) or moving.now
    patience = step.get("give_up_after", config.WORKFLOW_GIVE_UP_AFTER)
    if moving.now >= began + timedelta(seconds=seconds(patience)):
        moving.fails(step["id"], f"Gave up after {words.length(patience)}. {why}")
        return
    again = moving.now + timedelta(seconds=config.WORKFLOW_ASK_AGAIN_SECONDS)
    moving.write(step["id"], again_at=again.isoformat())
    moving.waits(step["id"], why, look=again, since=moving.entry(step["id"])["began"])


def _not_yet(moving: Moving, step: Step, check: Check, why: str) -> None:
    """A change or long-running read that is under way. Re-polls with patience without blocking other runs."""
    again = moving.now + timedelta(seconds=moving.patience(moving.entry(step["id"])["began"]))
    extra = {"unsettled": True} if (not check.spec.changes and check.take_back is not None) else {}
    moving.write(step["id"], again_at=again.isoformat(), error=None, tries=None, **extra)
    moving.waits(step["id"], why, look=again, since=moving.entry(step["id"])["began"])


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
        moving.write(step["id"], unsettled=None)
        moving.fails(step["id"], error)


# --- when nobody but a person can tell --------------------------------------------------------------------------------------

def _ask_admins(moving: Moving, step: Step, check: Check, error: Optional[str]) -> None:
    says = approvals.what(moving, step)["says"]
    effective_gives = {**(step.get("gives") or {}), **dict(check.spec.gives)} if "check" in step else dict(check.spec.gives)
    card = moving.ask(step, cards.ASK, ADMINS, says=says, error=error, gives=effective_gives)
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
    NOT_THERE: _not_there, FAILED: _failed, CANNOT_TELL: _ask_admins, NO_ANSWER: _no_answer, NOT_YET: _not_yet}
