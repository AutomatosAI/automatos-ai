"""How an app stands, in words: from the last check of its main version, and what somebody can do about it.

Pure functions, under the same rule as ``plain_words``: what is not known is said to be not known."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

from services.pdlc.app_check import (
    CANCELLED,
    NO_COMMAND,
    OUTCOME_COULD_NOT_CHECK,
    OUTCOME_FAILED,
    OUTCOME_NO_TESTS,
    OUTCOME_PASSED,
    OUTCOME_PASSED_UNCOUNTED,
    SETUP_FAILED,
    TOOK_TOO_LONG,
)
from services.pdlc.plain_text import readable_test_name
from services.pdlc.plain_words import Suite, tests_words

WORKING, FAILING, CHECKING, NOT_CHECKED = "working", "failing", "checking", "not_checked"
MOST_NAMES = 10


class Setting(NamedTuple):
    """What is missing in an app's settings. ``who`` may change it: an admin may do all that an editor may."""

    field: str
    who: str


HOW_TESTED, HOW_SET_UP, FORKS, RESULTS = Setting("tests", "admin"), Setting("setup", "admin"), Setting("forks", "admin"), Setting("results", "editor")
_THEN = ", and then it can be checked again."
_TELL_HOW = f"An owner or admin has to say in the app's settings how to run its tests{_THEN}"
_WORDS: Mapping[str, str] = {
    OUTCOME_PASSED_UNCOUNTED: "Not checked yet. Its tests ran, but we could not count them.",
    OUTCOME_NO_TESTS: "Not checked yet. We found no tests to run.",
    OUTCOME_COULD_NOT_CHECK: "Not checked yet. The last check could not be done.",
}
_FIX: Mapping[str, str] = {
    OUTCOME_FAILED: f"Someone who works on its code has to fix what fails{_THEN}",
    OUTCOME_PASSED_UNCOUNTED: f"An editor or admin has to say in the app's settings where its tests write their results{_THEN}",
    OUTCOME_NO_TESTS: "Someone has to add tests to its code, or an owner or admin says in the app's settings how to run the ones it has.",
}
_FIX_BY_WHY: Mapping[str, str] = {
    TOOK_TOO_LONG: "Check it again. If it takes too long once more, an owner or admin can give it more time in the app's settings.",
    SETUP_FAILED: f"An owner or admin has to put right in the app's settings how the app is set up{_THEN}",
    NO_COMMAND: _TELL_HOW,
    CANCELLED: "Check it again.",
}
CHECK_IT_NOW = "Its settings were changed after the last check. Check it again."
_FIX_ELSE = "Check it again. If that does not help, ask an owner or admin to look at the app's settings."


def app_words(main: Optional[Mapping[str, Any]], is_checking: bool) -> Dict[str, str]:
    """How an app stands, from the last check of its main version. The day is in ``at``, because only the reader's screen knows
    what day it is there."""
    main = main or {}
    outcome = main.get("outcome")
    again = " A new check is running." if is_checking else ""
    if outcome == OUTCOME_PASSED:
        return {"state": WORKING, "text": f"Working. Its tests passed the last time we checked.{again}"}
    if outcome == OUTCOME_FAILED:
        failed, ran = len(main.get("failing_tests") or ()), int(main.get("tests_run") or 0)
        said = f"{failed} of its {ran} tests failed" if failed and ran > 1 else "Its tests failed"
        return {"state": FAILING, "text": f"{said} the last time we checked.{again}"}
    if is_checking:
        return {"state": CHECKING, "text": f"Not checked yet. {'A new' if outcome else 'The first'} check is running."}
    if outcome == OUTCOME_COULD_NOT_CHECK and main.get("why"):
        return {"state": NOT_CHECKED, "text": f"Not checked yet. {tests_words(Suite(outcome, log=str(main['why'])))}"}
    return {"state": NOT_CHECKED, "text": _WORDS.get(outcome or "", "Not checked yet.")}


def failing(main: Optional[Mapping[str, Any]]) -> List[str]:
    if (main or {}).get("outcome") != OUTCOME_FAILED:
        return []
    return list(dict.fromkeys(readable_test_name(one) for one in main.get("failing_tests") or ()))[:MOST_NAMES]


def fix(main: Optional[Mapping[str, Any]], *, is_checking: bool, has_command: bool) -> Optional[str]:
    """What to do now. Nothing while it is being checked, and nothing when it works."""
    if is_checking:
        return None
    if not has_command:
        return _TELL_HOW
    outcome = (main or {}).get("outcome")
    if outcome == OUTCOME_COULD_NOT_CHECK:
        return _FIX_BY_WHY.get(str(main.get("why") or ""), _FIX_ELSE)
    return _FIX.get(outcome or "")


def check_again(*, may: bool, is_checking: bool, has_command: bool) -> Dict[str, Any]:
    rules: Tuple[Tuple[bool, str], ...] = (
        (not may, "Your role in this workspace may only read this."), (is_checking, "A check is running already."),
        (not has_command, "An owner or admin has to say in the app's settings how to run its tests first."),
    )
    no = next((why for applies, why in rules if applies), None)
    return {"may": no is None, "why_not": no}


def fix_in_settings(main: Optional[Mapping[str, Any]], *, is_checking: bool, has_command: bool) -> Optional[Setting]:
    """What has to be put right in the app's settings, when that is what has to be done."""
    main = main or {}
    if is_checking or not has_command:  # Without a command the page asks for one in its own part, in one press.
        return None
    outcome = main.get("outcome")
    if outcome == OUTCOME_PASSED_UNCOUNTED:
        return RESULTS
    if outcome == OUTCOME_NO_TESTS:
        return HOW_TESTED
    return {SETUP_FAILED: HOW_SET_UP, NO_COMMAND: HOW_TESTED}.get(str(main.get("why"))) if outcome == OUTCOME_COULD_NOT_CHECK else None


__all__ = ["CHECK_IT_NOW", "FORKS", "HOW_SET_UP", "HOW_TESTED", "RESULTS", "Setting", "app_words", "check_again", "failing", "fix", "fix_in_settings"]
