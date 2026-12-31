"""What is known about a change, said in sentences for somebody who does not code.

Pure functions: no database, no clock, no model. ``change_facts`` finds the facts, the screens print the sentences. The first
rule is that every sentence is true. A change is called safe only when every fact that it rests on is there and good
(``_safe``); whatever is missing, unknown or new to this file ends in "We can't tell if this is safe", never in "safe".

``plain_checks`` holds the rest of a change's page: what was checked, what comes next, and what each button does."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Tuple

from core.models.workflow_definitions import FAILED, OPEN_STATES, PAUSED, STOPPED
from services.changes import states as release_states
from services.pdlc.app_check import (
    OUTCOME_COULD_NOT_CHECK,
    OUTCOME_FAILED,
    OUTCOME_NO_TESTS,
    OUTCOME_PASSED,
    OUTCOME_PASSED_UNCOUNTED,
)
from services.pdlc.plain_text import in_a_sentence, listed, plain

PROVE, TICKET, RELEASE = "prove_pr", "ticket_to_merge", "release_build"

SAFE, NOT_YET, CHECKING, UNKNOWN, DONE, ENDED = "safe", "not_yet", "checking", "could_not_check", "finished", "stopped"
VERDICTS = (SAFE, NOT_YET, CHECKING, UNKNOWN, DONE, ENDED)

# Where an open run stands. ``change_facts.stage_of`` finds it from the steps.
READING, PLAN, BUILDING, TESTING, FIXING, REVIEWING, LOOKING = "reading", "plan", "building", "testing", "fixing", "reviewing", "looking"
HELP, APPROVAL, AFTER_APPROVAL, ASKING, OVER = "help", "approval", "after_approval", "asking", "over"
# How a ticket's run ended before there was anything to approve.
UNCLEAR, CANNOT_DO = "unclear", "cannot_do"
# A release that has not reached the system that makes it, beside the states that system reports.
VERIFYING, NOT_GENUINE, NOT_VERIFIED = "verifying", "not_genuine", "not_verified"
# Its approval ended after the system had collected it, so it may have gone out all the same.
PERHAPS_OUT = "perhaps_out"
# Nothing was asked of that system, because the last step here did not work.
NOT_ASKED = "not_asked"

REVIEW_NONE, REVIEW_CLEAN, REVIEW_NOTES, REVIEW_BLOCKING = "none", "clean", "notes", "blocking"
REVIEW_STALE, REVIEW_INVALID, REVIEW_MISSING = "stale", "invalid", "missing"

SAID_NO, BY_HAND, BROKE = "said_no", "by_hand", "broke"

RELEASE_OF = "Release of "
HEAD_SAFE, HEAD_NOT_YET, HEAD_UNKNOWN = "Safe to release", "Don't release this yet", "We can't tell if this is safe"
NEWER = "It was changed after we checked it. The new version has not been checked."
NEWER_CHECK = "It was checked again later. Look at the newest check."
NO_GITHUB = "We could not ask GitHub whether this is still the newest version."
APP_NOT_CLEAR = "We don't know which app this check was for, because several apps share its code."
NOBODY_LOOKED = "Nobody has looked for security problems."
NAMES_IN_WHY = 2


@dataclass(frozen=True)
class Suite:
    """One run of the tests. ``names``: the ones that failed, in readable words. ``on_main``: how many of those also fail
    without this change."""

    outcome: Optional[str] = None
    ran: int = 0
    failed: int = 0
    names: Tuple[str, ...] = ()
    on_main: int = 0
    log: str = ""


@dataclass(frozen=True)
class Asked:
    """What the change was asked to do. ``missing``: what is not done, or was not shown to work."""

    wanted: int
    done: int
    missing: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SentBack:
    at: str
    to: Optional[str]
    by: Optional[str]


@dataclass(frozen=True)
class ChangeFacts:
    kind: str
    state: str
    what: str
    maker: Optional[str] = None
    stage: str = OVER
    stuck: bool = False
    tests: Suite = Suite()
    # The scorecard's own reasons to block, word for word.
    blocks: Tuple[str, ...] = ()
    # Every check that this kind of run makes was made, to its end.
    complete: bool = False
    review: str = REVIEW_NONE
    review_count: int = 0
    asked: Optional[Asked] = None
    sensitive: Optional[bool] = None
    risks: Tuple[str, ...] = ()
    build: Optional[bool] = None
    alerts: Optional[bool] = None
    # Whether there is a newer version than the one checked. None: not known. ``is_silent``: GitHub was asked and did not answer.
    newer_version: Optional[bool] = None
    asked_github: bool = False
    is_silent: bool = False
    newer_check: bool = False
    escalated: bool = False
    needs: Optional[int] = None
    approved: bool = False
    approved_by: Tuple[str, ...] = ()
    merges_itself: bool = False
    merged: bool = False
    # By somebody on GitHub, not by this run.
    merged_there: bool = False
    closed: bool = False
    ended: Optional[str] = None
    ended_by: Optional[str] = None
    ended_why: Optional[str] = None
    ended_early: Optional[str] = None
    release: Optional[str] = None
    test_copy: bool = False
    has_pull: bool = False
    has_app: bool = True
    is_app_clear: bool = True
    sent_back: Optional[SentBack] = None
    # The same version was sent back after an earlier check.
    sent_before: bool = False

    @property
    def is_open(self) -> bool:
        return self.state in OPEN_STATES

    @property
    def is_over_there(self) -> bool:
        """Its pull request is not open any more."""
        return self.merged or self.merged_there or self.closed

    @property
    def is_newest(self) -> bool:
        """GitHub says that the version we checked is the newest one."""
        return self.asked_github and self.newer_version is False


@dataclass(frozen=True)
class Card:
    """A question that the run asks people. ``answer``: the word that says yes to it. ``no``: why this person may not answer it."""

    id: int
    answer: Optional[str] = "yes"
    no: Optional[str] = None
    needed: int = 1
    confirm_not_author: bool = False


@dataclass(frozen=True)
class Reader:
    """Who looks. ``card``: what the run waits for, and whether this person may answer it."""

    is_person: bool = False
    may_run: bool = False
    card: Optional[Card] = None


class Said(NamedTuple):
    verdict: str
    headline: str
    why: str


# --- tests ------------------------------------------------------------------------------------------------------------------

def count(number: int, one: str, many: str) -> str:
    return f"1 {one}" if number == 1 else f"{number} {many}"


def _failed_words(tests: Suite) -> str:
    if not tests.failed:
        return "Its tests did not pass, and they did not say which one failed."
    of = f" of its {tests.ran} tests" if tests.ran > 1 else (" test" if tests.failed == 1 else " tests")
    said = f"{tests.failed}{of} failed"
    if not tests.names:
        return f"{said}."
    shown = [in_a_sentence(one) for one in tests.names[:NAMES_IN_WHY]]
    more = len(tests.names) - len(shown)
    return f"{said}: {listed([*shown, f'{more} more'] if more else shown)}."


def _on_main_words(tests: Suite) -> str:
    if not tests.on_main or not tests.failed:
        return ""
    if tests.on_main >= tests.failed:
        return " It already failed before this change." if tests.failed == 1 else " They already failed before this change."
    return f" {tests.on_main} of them already failed before this change."


# What the log of a check that could not be made begins with (``app_check``), and why that is in words.
_COULD_NOT: Tuple[Tuple[str, str], ...] = (
    ("App check timed out", "The tests took too long, so we stopped them."),
    ("App check was cancelled", "The check was stopped before the tests were done."),
    ("Setup command failed", "The app could not be set up, so its tests never ran."),
    ("Pull requests from forks are disabled", "It comes from a copy of the app that belongs to someone else, and this app does not run those."),
    ("App has no check_command", "Nobody has told us how to test this app."),
    ("PDLC app", "This app is not connected any more."),
)
TESTS_WORDS: Mapping[str, Callable[[Suite], str]] = {
    OUTCOME_PASSED: lambda tests: f"None of its {tests.ran} tests failed." if tests.ran > 1 else "Its test passed.",
    OUTCOME_FAILED: lambda tests: _failed_words(tests) + _on_main_words(tests),
    OUTCOME_PASSED_UNCOUNTED: lambda tests: "Its tests ended without an error, but we could not count them. So we can't say what passed.",
    OUTCOME_NO_TESTS: lambda tests: "We found no tests to run.",
    OUTCOME_COULD_NOT_CHECK: lambda tests: next(
        (said for start, said in _COULD_NOT if tests.log.startswith(start)), "Something went wrong while its tests ran."),
}


def tests_words(tests: Suite) -> str:
    if tests.outcome is None:
        return "Its tests have not run."
    said = TESTS_WORDS.get(tests.outcome)
    return said(tests) if said is not None else "We don't know how its tests ended."


# --- why a change is not called safe ------------------------------------------------------------------------------------------

def asked_words(asked: Optional[Asked]) -> str:
    if asked is None or not asked.wanted:
        return "Something that it was asked to do does not work."
    if not asked.done:
        return f"None of the {asked.wanted} things asked for is shown to work." if asked.wanted > 1 else "The one thing asked for is not shown to work."
    return f"{asked.done} of the {asked.wanted} things asked for are done." if asked.done > 1 else f"1 of the {asked.wanted} things asked for is done."


def review_words(facts: ChangeFacts) -> str:
    number = facts.review_count
    return {
        REVIEW_NONE: "Nobody has looked for security problems in this change.",
        REVIEW_CLEAN: "No security problems found.",
        REVIEW_NOTES: f"The review found {count(number, 'thing', 'things')} to look at. None of them has to be fixed first.",
        REVIEW_BLOCKING: f"The review found {count(number, 'problem', 'problems')} that must be fixed first." if number
        else "The review found problems that must be fixed first.",
        REVIEW_STALE: "The security review looked at another version, not at this one.",
        REVIEW_INVALID: "We could not confirm that its security review is real.",
        REVIEW_MISSING: "A security review ran, but its result is missing.",
    }.get(facts.review, "We don't know whether anybody looked for security problems.")


TESTS_CHANGED = "It changes the tests, or how they run. So the tests prove less about it, and someone has to read it."
TESTS_UNREAD = "We could not find out whether it changes its own tests."
NOT_BUILT, BAD_ALERTS = "It could not be built.", "The warnings that tell your team when it breaks did not pass their own test."
STILL_WRONG = "We tried to put it right and it still does not pass. Someone has to take over."

Reason = Tuple[str, Callable[[ChangeFacts], str]]
# Every reason that ``scorecard`` gives to block a change, in the order in which they are told. A reason that is not here is
# told as ``NEW_REASON``.
BLOCK_WORDS: Mapping[str, Reason] = {
    f"check_{OUTCOME_FAILED}": (NOT_YET, lambda facts: tests_words(facts.tests)),
    "review_blocking": (NOT_YET, review_words),
    "ac_coverage_incomplete": (NOT_YET, lambda facts: asked_words(facts.asked)),
    "test_integrity_escalate": (NOT_YET, lambda facts: TESTS_CHANGED),
    f"check_{OUTCOME_PASSED_UNCOUNTED}": (UNKNOWN, lambda facts: tests_words(facts.tests)),
    f"check_{OUTCOME_NO_TESTS}": (UNKNOWN, lambda facts: tests_words(facts.tests)),
    f"check_{OUTCOME_COULD_NOT_CHECK}": (UNKNOWN, lambda facts: tests_words(facts.tests)),
    "check_missing": (UNKNOWN, lambda facts: tests_words(facts.tests)),
    "review_attestation_missing": (UNKNOWN, review_words),
    "review_attestation_invalid": (UNKNOWN, review_words),
    "review_attestation_stale": (UNKNOWN, review_words),
    "test_integrity_error": (UNKNOWN, lambda facts: TESTS_UNREAD),
}
NEW_REASON: Reason = (UNKNOWN, lambda facts: "One of our checks did not pass. The details are for engineers, below.")


def reasons(facts: ChangeFacts) -> Tuple[Tuple[str, str], ...]:
    """Everything that speaks against the change, as (verdict, sentence), the worst first."""
    found = [(NOT_YET, NEWER_CHECK)] if facts.newer_check else [(NOT_YET, NEWER)] if facts.newer_version else []
    order = {code: at for at, code in enumerate(BLOCK_WORDS)}
    for code in sorted(facts.blocks, key=lambda one: order.get(one, len(order))):
        verdict, words = BLOCK_WORDS.get(code, NEW_REASON)
        found.append((verdict, words(facts)))
    found += [(NOT_YET, said) for wrong, said in (
        (facts.escalated, STILL_WRONG), (facts.build is False, NOT_BUILT), (facts.alerts is False, BAD_ALERTS)) if wrong]
    found += [(UNKNOWN, said) for missing, said in ((not facts.is_app_clear, APP_NOT_CLEAR), (facts.is_silent, NO_GITHUB)) if missing]
    told = tuple(dict.fromkeys(found))
    return tuple(sorted(told, key=lambda one: one[0] != NOT_YET))


def _safe(facts: ChangeFacts) -> bool:
    """The only way to "safe". Each fact has to be there and good, so a new one that is missing does not pass."""
    return (
        facts.complete and facts.tests.outcome == OUTCOME_PASSED and facts.tests.ran > 0 and not facts.tests.failed
        and facts.is_app_clear and (facts.is_newest or not facts.asked_github) and not facts.blocks and not facts.newer_check and not facts.newer_version and not facts.escalated
        and facts.build is not False and facts.alerts is not False
        and facts.review in (REVIEW_NONE, REVIEW_CLEAN, REVIEW_NOTES))


def _judged(facts: ChangeFacts, reader: Reader) -> Said:
    against = reasons(facts)
    if against:
        verdict = against[0][0]
        return Said(verdict, HEAD_NOT_YET if verdict == NOT_YET else HEAD_UNKNOWN, " ".join(said for _verdict, said in against[:2]))
    if not _safe(facts):
        return Said(UNKNOWN, HEAD_UNKNOWN, "Not everything was checked.")
    tests = tests_words(facts.tests)
    if not facts.is_newest:
        tests = f"When we checked it, {tests[0].lower()}{tests[1:]}"  # Nobody asked GitHub since, so it may have been changed.
    looked = "" if facts.review != REVIEW_NONE else f" {NOBODY_LOOKED}"
    return Said(SAFE, HEAD_SAFE, f"{tests}{looked}{_needs_words(facts, reader)}")


def _needs_words(facts: ChangeFacts, reader: Reader) -> str:
    card = reader.card
    if card is None or facts.stage != APPROVAL:
        return ""
    if card.no is None:
        return " It needs your approval." if card.needed == 1 else f" It needs {card.needed} approvals. Yours can be one."
    return " It needs someone else's approval." if card.needed == 1 else f" It needs {card.needed} approvals."


# --- a run that has not judged the change yet ------------------------------------------------------------------------------------

_STAGES: Mapping[str, Said] = {
    READING: Said(CHECKING, "Working out what to build", "We are reading the ticket and writing a plan."),
    PLAN: Said(CHECKING, "Agree what to build first", "Someone has to say yes to the plan. Nothing is built before that."),
    BUILDING: Said(CHECKING, "Being built", "We are building it. Then we test it."),
    TESTING: Said(CHECKING, "Checking it now", "We are running its tests."),
    FIXING: Said(CHECKING, "Being put right", "It did not pass yet. We are fixing it, and then we test it again."),
    REVIEWING: Said(CHECKING, "Checking it now", "We are comparing it with what was asked for."),
    LOOKING: Said(CHECKING, "Checking it now", "We are looking at what it changes."),
    AFTER_APPROVAL: Said(CHECKING, "Approved, and nearly done", "We are doing the last steps on GitHub."),
    ASKING: Said(CHECKING, "Someone has to look", "GitHub did not say whether the last step worked. An owner or admin has to look."),
}
_STAGE_UNKNOWN = Said(CHECKING, "Checking it now", "It is not done yet.")
PAUSED_SAID = Said(CHECKING, "Paused", "Nothing happens until someone lets it go on.")
_STUCK = " It can't go on by itself: an owner or admin has to look."


def _still_going(facts: ChangeFacts) -> Optional[Said]:
    if not facts.is_open or facts.stage in (APPROVAL, HELP):
        return None
    if facts.kind == PROVE and facts.tests.outcome not in (None, OUTCOME_PASSED):
        return None  # What is left of the run can't make it safe.
    if facts.state == PAUSED:
        return PAUSED_SAID
    said = _STAGES.get(facts.stage, _STAGE_UNKNOWN)
    return said._replace(why=said.why + _STUCK) if facts.stuck and facts.stage not in (PLAN, ASKING) else said


# --- a run that is over ---------------------------------------------------------------------------------------------------------------

_NOTHING_KNOWN = "So we can't say whether it is safe."
_EARLY: Mapping[str, Said] = {
    UNCLEAR: Said(ENDED, "The ticket needs more detail", "We did not build anything, because we can't tell what is wanted. Our question is on the ticket."),
    CANNOT_DO: Said(ENDED, "We could not build this", "Nothing is ready to release. The reason is on the ticket."),
}


def _with_reason(said: str, why: Optional[str]) -> str:
    reason = plain(why, 300)
    return f"{said}: “{reason}”" if reason else f"{said}."


def _ended_early(facts: ChangeFacts) -> Optional[Said]:
    who = facts.ended_by or "Someone"
    if facts.ended == SAID_NO:
        head = "Not approved" if facts.stage == APPROVAL or facts.approved_by else "Stopped"
        return Said(ENDED, head, _with_reason(f"{who} said no", facts.ended_why))
    if facts.ended == BY_HAND:
        return Said(ENDED, "Stopped", f"{who} stopped it before it was done. {_NOTHING_KNOWN}")
    if facts.ended_early in _EARLY:
        return _EARLY[facts.ended_early]
    if facts.state not in (FAILED, STOPPED) or facts.tests.outcome not in (None, OUTCOME_PASSED):
        return None
    if facts.approved:
        left = "it was not merged" if facts.merges_itself else "GitHub did not take note of it"
        return Said(ENDED, "Approved, but the last step failed", f"It was approved, but {left}. Someone has to look at it on GitHub.")
    return Said(UNKNOWN, HEAD_UNKNOWN, f"Our check broke off before it was done. {_NOTHING_KNOWN}")


def _by_words(facts: ChangeFacts) -> str:
    return f"Approved by {listed(facts.approved_by)}." if facts.approved_by else "It was approved."


def _approved(facts: ChangeFacts) -> Optional[Said]:
    if facts.merged:
        return Said(DONE, "Merged", f"{_by_words(facts)} It is now part of the app's main version. We have not released it.")
    if not facts.approved or facts.is_open or facts.state in (FAILED, STOPPED):
        return None
    if facts.newer_check or facts.newer_version:
        return Said(NOT_YET, HEAD_NOT_YET, f"{_by_words(facts)} {NEWER_CHECK if facts.newer_check else NEWER}")
    left = "Someone still has to merge it there." if facts.is_newest else "Merging it happens there, not here."
    return Said(DONE, "Approved", f"{_by_words(facts)} GitHub knows that. {left}")


def _over_there(facts: ChangeFacts) -> Optional[Said]:
    """Somebody merged or closed it on GitHub. What was wrong with it stays said."""
    if facts.merged or not (facts.merged_there or facts.closed):
        return None
    if facts.closed:
        return Said(ENDED, "Closed on GitHub", "It was closed there without being merged, so there is nothing to approve or release.")
    how = f"{_by_words(facts)} It was merged on GitHub." if facts.approved else "It was merged on GitHub, without an approval here."
    wrong = "".join(f" {said}" for _verdict, said in reasons(facts)[:1])
    return Said(DONE, "Merged", f"{how} We have not released it.{wrong}")


def _sent_back(facts: ChangeFacts) -> Optional[Said]:
    if facts.sent_back is None or facts.merged:
        return None
    to = f"Sent back to {facts.sent_back.to}" if facts.sent_back.to else "Sent back"
    return Said(ENDED, to, f"{(reasons(facts) or ((NOT_YET, 'It was not ready.'),))[0][1]} Check it again when there is a new version.")


# --- a release ------------------------------------------------------------------------------------------------------------------------

RELEASE_WORDS: Mapping[str, Said] = {
    VERIFYING: Said(CHECKING, "Checking the build", "We are checking that this build was made from the change it says it was."),
    NOT_GENUINE: Said(NOT_YET, HEAD_NOT_YET, "We could not confirm that this build was made from the change it says it was."),
    NOT_VERIFIED: Said(UNKNOWN, HEAD_UNKNOWN, "Our check of this build broke off before it was done."),
    release_states.REQUESTED: Said(CHECKING, "Getting the release ready", "The release is being written out, so that people can sign it."),
    release_states.DRAFTED: Said(CHECKING, "Waiting for a signature", "Nothing is released until someone signs it. The place to sign is its ticket."),
    release_states.SIGNED: Said(CHECKING, "Signed, and about to be released", "It has not gone out yet."),
    release_states.APPLYING: Said(CHECKING, "Being released now", "It is going out. Then we test it there."),
    release_states.APPLIED: Said(CHECKING, "Released, and being watched", "It is out. We are testing that it works there."),
    release_states.HELD: Said(CHECKING, "Released, and on hold", "It is out, and the system that released it is waiting before it goes on."),
    release_states.VERIFIED: Said(DONE, "Released", "It is out, and it passed its test there."),
    release_states.ROLLING_BACK: Said(CHECKING, "Going back to the version before", "The release did not pass its test there."),
    release_states.ROLLED_BACK: Said(ENDED, "Back to the version before", "It was released, and then taken back."),
    release_states.ROLLBACK_BLOCKED: Said(NOT_YET, "The release needs help now", "It did not pass its test there, and it could not be taken back. An engineer has to look."),
    release_states.REFUSED: Said(ENDED, "Not released", "The system that makes releases refused it. The details say why."),
    release_states.DECLINED: Said(ENDED, "Not released", "Someone said no to this release."),
    release_states.EXPIRED: Said(ENDED, "Not released in time", "Its time to be signed and released ran out."),
    NOT_ASKED: Said(ENDED, "Not released", "The build is all right, but the release could not be asked for. Nothing went out."),
    PERHAPS_OUT: Said(UNKNOWN, "We don't know if this was released", "Its approval ended after the release system had taken it. An engineer has to look."),
}
_RELEASE_UNKNOWN = Said(UNKNOWN, "We don't know how this release stands", "The details are for engineers, below.")


def _release(facts: ChangeFacts) -> Optional[Said]:
    if facts.kind != RELEASE:
        # A change that was released says so. While its release is on its way, the change itself still tells its own story.
        said = RELEASE_WORDS.get(facts.release or "")
        return said if facts.release in _OUT else None
    if facts.release in (None, VERIFYING) and facts.ended == BY_HAND:
        return Said(ENDED, "Stopped", f"{facts.ended_by or 'Someone'} stopped it. Nothing was released.")
    if facts.state == PAUSED and facts.release in (None, VERIFYING):
        return PAUSED_SAID
    return RELEASE_WORDS.get(facts.release or "", _RELEASE_UNKNOWN)


_OUT = (release_states.APPLYING, release_states.APPLIED, release_states.HELD, release_states.VERIFIED, release_states.ROLLING_BACK,
        release_states.ROLLED_BACK, release_states.ROLLBACK_BLOCKED)


def say(facts: ChangeFacts, reader: Reader = Reader()) -> Said:
    """The one sentence about a change, and why."""
    return (_release(facts) or _over_there(facts) or _sent_back(facts) or _approved(facts) or _ended_early(facts) or _still_going(facts)
            or _judged(facts, reader))


# --- the button --------------------------------------------------------------------------------------------------------------------------

_ACTIONS: Mapping[str, str] = {
    SAFE: "See what we checked", NOT_YET: "See what to do", UNKNOWN: "See what to do", CHECKING: "See how it is going",
    DONE: "See what happened", ENDED: "See what happened",
}


def action(facts: ChangeFacts, reader: Reader, verdict: str) -> str:
    if reader.card is not None and reader.card.no is None:
        return {APPROVAL: "Review and approve" if verdict == SAFE else "Review it", PLAN: "Read the plan"}.get(facts.stage, "See what is needed")
    return _ACTIONS[verdict]


# --- apps ---------------------------------------------------------------------------------------------------------------------------------

WORKING, FAILING, APP_CHECKING, NOT_CHECKED = "working", "failing", "checking", "not_checked"
_APP_WORDS: Mapping[str, str] = {
    OUTCOME_PASSED_UNCOUNTED: "Not checked yet. Its tests ran, but we could not count them.",
    OUTCOME_NO_TESTS: "Not checked yet. We found no tests to run.",
    OUTCOME_COULD_NOT_CHECK: "Not checked yet. The last check could not be done.",
}


def app_words(main: Optional[Mapping[str, Any]], is_checking: bool) -> Dict[str, str]:
    """How an app stands, from the last check of its main version. The day is in ``at``, because only the reader's screen knows
    what day it is there."""
    outcome = (main or {}).get("outcome")
    again = " A new check is running." if is_checking else ""
    if outcome == OUTCOME_PASSED:
        return {"state": WORKING, "text": f"Working. Its tests passed the last time we checked.{again}"}
    if outcome == OUTCOME_FAILED:
        failed, ran = len(main.get("failing_tests") or ()), int(main.get("tests_run") or 0)
        said = f"{failed} of its {ran} tests failed" if failed and ran > 1 else "Its tests failed"
        return {"state": FAILING, "text": f"{said} the last time we checked.{again}"}
    if is_checking:
        return {"state": APP_CHECKING, "text": "Not checked yet. The first check is running." if not outcome else "Not checked yet. A new check is running."}
    return {"state": NOT_CHECKED, "text": _APP_WORDS.get(outcome or "", "Not checked yet.")}


# --- what happened this week ------------------------------------------------------------------------------------------------------------------

def finished_line(facts: ChangeFacts, app: Optional[str]) -> Optional[str]:
    """What became of a change, without the day. None while nothing has."""
    verdict = say(facts).verdict
    what, where, by = f"“{facts.what.removeprefix(RELEASE_OF)}”", f" in {app}" if app else "", f", approved by {listed(facts.approved_by)}" if facts.approved_by else ""
    if facts.release == release_states.VERIFIED:
        return f"{what} was released{where}{by}."
    if facts.release == release_states.ROLLED_BACK:
        return f"{what} was released{where}, and then taken back."
    if facts.sent_back is not None and not facts.merged:
        return f"{what}{where} was sent back{f' to {facts.sent_back.to}' if facts.sent_back.to else ''}."
    if facts.merged:
        return f"{what} was merged{where}{by}."
    if facts.approved and verdict in (DONE, NOT_YET) and not facts.is_open:
        return f"{what}{where} was approved{f' by {listed(facts.approved_by)}' if facts.approved_by else ''}."
    if facts.ended == SAID_NO:
        return f"{facts.ended_by or 'Someone'} said no to {what}{where}."
    return None
