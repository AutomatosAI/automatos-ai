"""The rest of a change's page in words: what was checked, what comes next, and what each button really does.

Pure functions, like ``plain_words``, and under the same rule: what is not known is said to be not known."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from services.changes import states as release_states
from services.pdlc import plain_words as words, sensitive_areas
from services.pdlc.app_check import (
    NO_COMMAND,
    NO_FORKS,
    OUTCOME_COULD_NOT_CHECK,
    OUTCOME_FAILED,
    OUTCOME_NO_TESTS,
    OUTCOME_PASSED,
    OUTCOME_PASSED_UNCOUNTED,
    SETUP_FAILED,
    TOOK_TOO_LONG,
)
from services.pdlc.plain_apps import ADMIN, EDITOR
from services.pdlc.plain_text import MAX_ITEMS, code_span, few, listed, quoted
from services.pdlc.plain_words import DONE, NOT_YET, PROVE, RELEASE, SAFE, TICKET, UNKNOWN, ChangeFacts, Reader, Said

OK, BAD, NOTE, NOT_KNOWN = "ok", "bad", "note", "unknown"
Item = Dict[str, Any]


def _item(key: str, state: str, text: str, items: Sequence[str] = ()) -> Item:
    return {"key": key, "state": state, "text": text, "items": few(items)}


# --- what we checked --------------------------------------------------------------------------------------------------------

def _tests(facts: ChangeFacts) -> Item:
    if facts.is_open and facts.tests.outcome is None:
        waits = facts.stage in (words.READING, words.PLAN, words.BUILDING)
        return _item("tests", NOT_KNOWN, "Its tests have not run yet." if waits else "Its tests are running now.")
    state = {OUTCOME_PASSED: OK, OUTCOME_FAILED: BAD}.get(facts.tests.outcome or "", NOT_KNOWN)
    if state == BAD and facts.tests.names:
        short = words.tests_words(words.Suite(OUTCOME_FAILED, facts.tests.ran, facts.tests.failed, (), facts.tests.on_main))
        return _item("tests", BAD, short, facts.tests.names)
    return _item("tests", state, words.tests_words(facts.tests))


def _asked_for(facts: ChangeFacts) -> Optional[Item]:
    asked = facts.asked
    if asked is None or not asked.wanted:
        if "ac_coverage_incomplete" in facts.blocks:
            return _item("asked_for", BAD, words.asked_words(None))
        return _item("asked_for", NOT_KNOWN, "Nobody gave us a list of what it should do, so we did not check that.") if facts.kind == PROVE else None
    if asked.done >= asked.wanted:
        return _item("asked_for", OK, f"All {asked.wanted} things asked for are done." if asked.wanted > 1 else "It does the one thing asked for.")
    if facts.is_open and not facts.complete and "ac_coverage_incomplete" not in facts.blocks:
        return _item("asked_for", NOT_KNOWN, "We have not compared it with what was asked for yet.")
    return _item("asked_for", BAD, words.asked_words(asked), asked.missing)


_REVIEW_STATES: Mapping[str, str] = {words.REVIEW_CLEAN: OK, words.REVIEW_NOTES: NOTE, words.REVIEW_BLOCKING: BAD}


def _security(facts: ChangeFacts) -> Item:
    return _item("security", _REVIEW_STATES.get(facts.review, NOT_KNOWN), words.review_words(facts))


def _test_changes(facts: ChangeFacts) -> Optional[Item]:
    if "test_integrity_escalate" in facts.blocks:
        return _item("test_changes", BAD, words.TESTS_CHANGED)
    if any(one.startswith("test_integrity_") for one in facts.blocks):
        return _item("test_changes", NOT_KNOWN, words.TESTS_UNREAD)
    return None


# What ``risk.py`` begins a reason with, and the part of the app that it is about.
RISK_WORDS: Tuple[Tuple[str, str], ...] = (
    ("Changed or removed test file", "Its tests"),
    ("Touches test runner", "How it is built or tested"),
    ("Touches governance", "The rules that your people and agents work by"),
    ("Contains binary", "A file that we can't read"),
    ("Diff contains binary", "A file that we can't read"),
    ("Matches workspace sensitive path", "A part that your team marked as sensitive"),
    (f"Touches {sensitive_areas.PAYMENTS} ", "Payments, going by the names of its files"),
    (f"Touches {sensitive_areas.SIGN_IN} ", "How people sign in, or what they may do, going by the names of its files"),
    (f"Touches {sensitive_areas.PERSONAL} ", "Personal data, going by the names of its files"),
    ("Test count dropped", "Fewer tests ran than on the main version"),
    ("Diff was truncated", "It is too big for us to read in full"),
    ("Lockfile", "The outside parts that the app uses"),
    ("SEC-08", "How its tests are run"),
)
OTHER_RISK = "Something else that our rules call sensitive"


def _risk_words(reasons: Sequence[str]) -> List[str]:
    return [next((said for start, said in RISK_WORDS if one.startswith(start)), OTHER_RISK) for one in reasons]


def _looked_for(facts: ChangeFacts) -> Tuple[str, ...]:
    """What "nothing sensitive" rests on. Said each time, because a name can hide what a file does."""
    always = ("its own tests", "how it is built", "the rules that your team works by")
    if not facts.looked_for:
        return (f"We looked for {listed(always)}. We did not look for payments, sign-in or personal data at that time.",)
    return (f"Going by the names of its files, we looked for {listed((*facts.looked_for, *always))}.",
            "An owner or admin can add other parts in the app's settings.")


def _risk(facts: ChangeFacts) -> Optional[Item]:
    if facts.sensitive is None:
        return None
    if not facts.sensitive:
        return _item("risk", OK, "We found nothing sensitive in it.", _looked_for(facts))
    people = f" So {facts.needs} people must approve it, not one." if (facts.needs or 0) > 1 else ""
    return _item("risk", NOTE, f"It touches something sensitive.{people}", _risk_words(facts.risks))


def _build(facts: ChangeFacts) -> Optional[Item]:
    if facts.build is None:
        return None
    return _item("build", OK, "It can be built.") if facts.build else _item("build", BAD, words.NOT_BUILT)


def _alerts(facts: ChangeFacts) -> Optional[Item]:
    if facts.alerts is None:
        return None
    if facts.alerts:
        return _item("alerts", OK, "The warnings that tell your team when it breaks passed their own test.")
    return _item("alerts", BAD, words.BAD_ALERTS)


def _version(facts: ChangeFacts) -> Optional[Item]:
    if facts.newer_check:
        return _item("version", BAD, words.NEWER_CHECK)
    if facts.newer_version:
        return _item("version", BAD, words.NEWER)
    if not facts.asked_github or facts.is_over_there:
        return None
    if facts.newer_version is None:
        return _item("version", NOT_KNOWN, words.NO_GITHUB if facts.is_silent else "We don't know which version we checked.")
    return _item("version", OK, "This is the newest version.")


def _origin(facts: ChangeFacts) -> Item:
    said = {words.VERIFYING: (NOT_KNOWN, "We are checking which change this build was made from."),
            words.NOT_GENUINE: (BAD, "We could not confirm that this build was made from the change it says it was."),
            words.NOT_VERIFIED: (NOT_KNOWN, "We don't know yet whether this build was made from the change it says it was.")}
    return _item("origin", *said.get(facts.release or words.VERIFYING, (OK, "This build was made from the change it says it was.")))


def _test_copy(facts: ChangeFacts) -> Optional[Item]:
    return _item("test_copy", OK, "It is running on a test copy.") if facts.test_copy else None


def checked(facts: ChangeFacts) -> List[Item]:
    if facts.kind == RELEASE:
        return [_origin(facts)]
    found = (_tests(facts), _asked_for(facts), _security(facts), _test_changes(facts), _risk(facts), _build(facts), _alerts(facts),
             _version(facts), _test_copy(facts))
    return [one for one in found if one is not None]


# --- what happens next --------------------------------------------------------------------------------------------------------

_FIX: Mapping[str, str] = {
    OUTCOME_PASSED_UNCOUNTED: "Someone tells us, in the app's settings, where its tests write their results",
    OUTCOME_NO_TESTS: "Someone adds tests, or tells us in the app's settings how to run them",
    OUTCOME_COULD_NOT_CHECK: "Someone puts right what stopped the check",
}
_RELEASE_NEXT: Mapping[str, Tuple[str, ...]] = {
    words.VERIFYING: ("We finish checking the build", "The release is written out", "Someone signs it on its ticket", "It is released, and we test it there"),
    release_states.REQUESTED: ("Someone signs it on its ticket", "It is released, and we test it there"),
    release_states.DRAFTED: ("Someone signs it on its ticket", "It is released, and we test it there"),
    release_states.SIGNED: ("It is released", "We test it there"),
    release_states.APPLYING: ("We test it there",),
}


# Who can, because it is not done here and a person who only approves can't do it.
MERGES_IT = "Someone who works on the app's code merges it on GitHub"


def _approval_steps(facts: ChangeFacts) -> List[str]:
    left = (facts.needs or 1) - len(facts.approved_by)
    who = f"{left} people approve it" if left > 1 else "One more person approves it" if facts.approved_by else "Someone approves it"
    return [who, "It is merged into the app's main version" if facts.merges_itself else MERGES_IT]


def _next_check_steps(facts: ChangeFacts) -> List[str]:
    """After a new check everybody is asked again: a yes to this one does not count there."""
    return _approval_steps(replace(facts, approved_by=()))


def _repair_steps(facts: ChangeFacts, said: Said) -> List[str]:
    maker = facts.maker or "Whoever made it"
    if facts.newer_check:
        return ["You look at the newest check"]
    if facts.newer_version:
        return ["Someone checks the new version here", *_next_check_steps(facts)]
    if facts.kind == TICKET:
        return ["Someone takes over from here, on the ticket or on GitHub"]
    fix = _FIX.get(facts.tests.outcome or "") if said.verdict == UNKNOWN else None
    looks = "test_integrity_escalate" in facts.blocks and len(facts.blocks) == 1
    if looks and facts.stage == words.APPROVAL:
        return ["Someone reads the changes to the tests", *_approval_steps(facts)]
    if said.verdict == UNKNOWN:
        if words.waits_only_for_github(facts):
            return ["Someone tries again when GitHub answers", *_approval_steps(facts)]
        return [fix or "Someone finds out what stopped the check", "Someone checks it here again", *_next_check_steps(facts)]
    return [f"{maker} fixes it", "Someone checks the new version here", *_next_check_steps(facts)]


def _going_steps(facts: ChangeFacts) -> List[str]:
    order: Tuple[Tuple[str, str], ...] = (
        (words.READING, "We write a plan"), (words.PLAN, "Someone says yes to the plan"), (words.BUILDING, "We build it"),
        (words.TESTING, "We finish its tests"), (words.LOOKING, "We look at what it changes"))
    if facts.stage in (words.AFTER_APPROVAL, words.ASKING):
        return _approval_steps(facts)[1:]
    known = [stage for stage, _said in order]
    start = known.index(facts.stage) if facts.stage in known else known.index(words.TESTING)
    first = 0 if facts.kind == TICKET else known.index(words.TESTING)
    return [*(said for _stage, said in order[max(start, first):]), *_approval_steps(facts)]


def coming(facts: ChangeFacts, said: Said) -> List[str]:
    """The steps from here. Only ones that this kind of run, or a person, really takes: a new version is not checked by itself."""
    if facts.kind == RELEASE:
        return list(_RELEASE_NEXT.get(facts.release or words.VERIFYING, ())) if said.verdict == words.CHECKING else []
    if facts.is_over_there:
        return []
    if facts.sent_back is not None:
        return [f"{facts.sent_back.to or 'Whoever made it'} fixes it", "Someone checks the new version here", *_next_check_steps(facts)]
    if said.verdict == words.CHECKING:
        return _going_steps(facts)
    if said.verdict == SAFE:
        return _approval_steps(facts)
    if said.verdict in (NOT_YET, UNKNOWN):
        return _repair_steps(facts, said)
    if said.verdict != DONE or facts.release is not None:
        return []
    return [MERGES_IT if facts.is_newest else f"{MERGES_IT}, if nobody has yet"]


# --- approve -------------------------------------------------------------------------------------------------------------------

NOT_RELEASED = "Automatos does not release it: that is a separate step."
_DOES: Mapping[str, str] = {
    words.PLAN: "When you say yes, we start building it, from this plan.",
    words.HELP: "When you say yes, you take over from here. Nothing is merged or released.",
    words.ASKING: "Your answer tells us whether the last step worked on GitHub.",
}


def does(facts: ChangeFacts, needed: int) -> str:
    """What a yes really leads to, for this kind of run and with the workspace's rules as they are now."""
    if facts.kind == RELEASE:
        return "A release is signed on its ticket, not here."
    if facts.stage in _DOES:
        return _DOES[facts.stage]
    if facts.merges_itself:
        what = "we merge it into the app's main version straight away."
    else:
        what = "we tell GitHub. Someone still has to merge it there."
    when = f"It needs {needed} approvals, and yours is one. After the last one" if needed > 1 else "When you approve"
    return f"{when}, {what} {NOT_RELEASED}"


def _over_there(facts: ChangeFacts) -> Optional[str]:
    if facts.merged or facts.merged_there:
        return "It is merged already."
    return "It was closed on GitHub without being merged." if facts.closed else None


_SENT_BACK = "It was sent back. Check it again when there is a new version."
_CHECK_THAT_ONE = " Check that one first."
_TRY_AGAIN = " Try again in a moment."


def _barred(facts: ChangeFacts) -> Optional[str]:
    """Why nobody can approve it here now, whoever they are."""
    if facts.stage != words.APPROVAL:
        return None
    if (over := _over_there(facts)) is not None:
        return over
    return next((why for applies, why in (
        (facts.sent_back is not None, _SENT_BACK), (facts.newer_check, words.NEWER_CHECK), (bool(facts.newer_version), words.NEWER + _CHECK_THAT_ONE),
        (facts.is_silent, words.NO_GITHUB + _TRY_AGAIN)) if applies), None)


def as_it_stands(facts: ChangeFacts, reader: Reader) -> Reader:
    """The same reader, whose question can't be answered when nobody's can."""
    no = _barred(facts)
    return reader if no is None or reader.card is None else replace(reader, card=replace(reader.card, no=no))


def _nothing_built(facts: ChangeFacts) -> bool:
    """A ticket without a change yet: there is nothing that anybody could approve, send back or check, so no reason why not is due."""
    return facts.kind == TICKET and facts.tests.outcome is None and not facts.has_pull


def _no_card(facts: ChangeFacts, said: Said) -> Optional[str]:
    if facts.kind == RELEASE:
        return "A release is signed on its ticket, not here."
    if _nothing_built(facts):
        return None
    if (facts.merged_there or facts.closed) and (over := _over_there(facts)) is not None:
        return over
    if facts.approved or facts.merged:
        return "It is approved already."
    if facts.sent_back is not None:
        return _SENT_BACK
    if said.verdict == words.CHECKING:
        return "We are not done checking it."
    if facts.ended is None:
        return "It can't be approved, because it did not pass every check."
    return "This check is over. Check it again first."


def approve(facts: ChangeFacts, reader: Reader, said: Said) -> Dict[str, Any]:
    card = reader.card
    needed = card.needed if card is not None else 0
    no = card.no if card is not None else _no_card(facts, said)
    if card is not None and no is None and card.answer is None:
        no = "An owner or admin answers this on the run's own page."
    return {
        "may": card is not None and no is None, "card_id": card.id if card is not None else None, "why_not": no, "still_needed": needed,
        "does": does(facts, needed), "answer": card.answer if card is not None else None, "confirm_not_author": bool(card is not None and card.confirm_not_author),
    }


# --- send back, and check again --------------------------------------------------------------------------------------------------

_NOT_ALLOWED = "Your role in this workspace may only read this."
NOT_A_CHECK = "There is no one to send it to: Automatos made this change itself."


_NOT_ITS_FAULT = "Nothing shows that the change itself is wrong."
_IN_SETTINGS = f"{_NOT_ITS_FAULT} An owner or admin has to say in the app's settings"
# Why a check that could not be made is nobody's fault who made the change, by what its log begins with (``app_check``).
_OURS: Tuple[Tuple[str, str], ...] = (
    (TOOK_TOO_LONG, f"{_NOT_ITS_FAULT} Its tests took too long. Check it again, or an owner or admin gives them more time in the app's settings."),
    (SETUP_FAILED, f"{_IN_SETTINGS} how the app is set up."),
    (NO_COMMAND, f"{_IN_SETTINGS} how to run its tests."),
    (NO_FORKS, f"{_IN_SETTINGS} whether changes from someone else's copy are checked."),
)


def _whose(facts: ChangeFacts) -> str:
    """Who can put right what kept us from knowing. It is never whoever made the change."""
    if not facts.is_app_clear:
        return words.APP_NOT_CLEAR
    outcome = facts.tests.outcome
    if outcome == OUTCOME_PASSED_UNCOUNTED:
        return f"{_NOT_ITS_FAULT} An editor or admin has to say in the app's settings where its tests write their results."
    if outcome == OUTCOME_NO_TESTS:
        return f"{_IN_SETTINGS} how to run its tests."
    if outcome == OUTCOME_COULD_NOT_CHECK:
        return next((said for start, said in _OURS if facts.tests.log.startswith(start)), f"{_NOT_ITS_FAULT} Check it again.")
    return words.NO_GITHUB + _TRY_AGAIN if facts.is_silent else f"{_NOT_ITS_FAULT} Check it again."


# What an admin has to change before a new check can say more. A check that took too long may pass the next time.
_ONLY_SETTINGS = (SETUP_FAILED, NO_COMMAND, NO_FORKS)


def fix_in_settings(facts: ChangeFacts, said: Said) -> Optional[str]:
    """Who can put right, in the app's settings, what kept us from knowing. None when that is not where it is put right."""
    if said.verdict != UNKNOWN or not facts.has_app or not facts.is_app_clear:
        return None
    outcome = facts.tests.outcome
    if outcome == OUTCOME_PASSED_UNCOUNTED:
        return EDITOR
    return ADMIN if outcome == OUTCOME_NO_TESTS or (outcome == OUTCOME_COULD_NOT_CHECK and facts.tests.log.startswith(_ONLY_SETTINGS)) else None


def merge_is_next(facts: ChangeFacts, said: Said) -> bool:
    """It is approved, and what is left is done by a person on GitHub."""
    return said.verdict == DONE and facts.approved and facts.release is None and not facts.is_over_there


def _why_not_back(facts: ChangeFacts, reader: Reader, said: Said) -> Optional[str]:
    rules: Tuple[Tuple[Callable[[], bool], str], ...] = (
        (lambda: facts.sent_back is not None, "It was sent back already."),
        (lambda: facts.is_over_there, _over_there(facts) or ""),
        (lambda: facts.sent_before, "This version was sent back already, after an earlier check."),
        (lambda: facts.kind == RELEASE, "Only a change can be sent back, not a release."),
        (lambda: facts.kind == TICKET, NOT_A_CHECK),
        (lambda: not facts.has_pull, "We don't know which change on GitHub this is about."),
        (lambda: facts.newer_check, words.NEWER_CHECK),
        (lambda: bool(facts.newer_version), words.NEWER + _CHECK_THAT_ONE),
        (lambda: said.verdict == words.CHECKING, "We are not done checking it."),
        (lambda: said.verdict == SAFE, "Nothing is wrong with it, so there is nothing to send back."),
        (lambda: said.verdict == UNKNOWN, _whose(facts)),
        (lambda: said.verdict != NOT_YET, "This check is over."),
        (lambda: not reader.is_person, "Sign in to send it back."),
        (lambda: not reader.may_run, _NOT_ALLOWED),
    )
    return next((why for applies, why in rules if applies()), None)


def send_back(facts: ChangeFacts, reader: Reader, said: Said, failed: Sequence[str]) -> Dict[str, Any]:
    no = _why_not_back(facts, reader, said)
    sent = facts.sent_back
    return {
        "may": no is None, "to": sent.to if sent is not None else (facts.maker if facts.kind == PROVE else None), "why_not": None if _nothing_built(facts) else no,
        "preview": comment(facts, failed) if no is None else "", "sent_at": sent.at if sent is not None else None,
        "sent_by": sent.by if sent is not None else None,
    }


def check_again(facts: ChangeFacts, reader: Reader, said: Said) -> Dict[str, Any]:
    rules: Tuple[Tuple[bool, str], ...] = (
        (facts.kind == RELEASE, "Check the change that this release was made from."),
        (not facts.is_app_clear, f"{words.APP_NOT_CLEAR} Start a new check from the app's own page."),
        (not facts.has_app, "This app is not connected any more."),
        (not facts.has_pull, "There is nothing on GitHub to check yet."),
        (facts.is_over_there, _over_there(facts) or ""),
        (facts.newer_check, words.NEWER_CHECK),
        (facts.is_open and (facts.kind == TICKET or said.verdict == words.CHECKING), "We are not done with it."),
        (not reader.is_person, "Sign in to check it again."),
        (not reader.may_run, _NOT_ALLOWED),
    )
    no = next((why for applies, why in rules if applies), None)
    return {"may": no is None, "why_not": None if _nothing_built(facts) else no}


# --- the comment on GitHub ------------------------------------------------------------------------------------------------------

def comment(facts: ChangeFacts, failed: Sequence[str], note: Optional[str] = None) -> str:
    """What is written on the pull request: only what is wrong with the change, not what we could not find out. A test's name
    stands in a code span, and the note in a quote (``plain_text``)."""
    against = [text for verdict, text in words.reasons(facts) if verdict == NOT_YET]
    lines = ["Automatos checked this change, and it is not ready to release.", ""]
    if failed and facts.tests.outcome == OUTCOME_FAILED:
        short = words.tests_words(words.Suite(OUTCOME_FAILED, facts.tests.ran, facts.tests.failed, (), facts.tests.on_main))
        once = list(dict.fromkeys(failed))
        lines += [short, "", *(f"- {code_span(one)}" for one in once[:MAX_ITEMS])]
        lines += [f"- and {len(once) - MAX_ITEMS} more"] if len(once) > MAX_ITEMS else []
        against = against[1:]
        lines += [""] if against else []
    lines += [f"- {one}" for one in against]
    if note and note.strip():
        lines += ["", "A note from the person who sent it back:", "", quoted(note)]
    lines += ["", "When you have changed it, ask for a new check in Automatos."]
    return "\n".join(lines)


__all__ = ["approve", "as_it_stands", "check_again", "checked", "coming", "comment", "does", "fix_in_settings", "merge_is_next", "send_back"]
