"""The words about a change are true: "safe" only when every fact is there and good, and every state of a run has its sentence."""
from __future__ import annotations

from dataclasses import replace

import pytest

from core.models.workflow_definitions import ENDED_STATES, OPEN_STATES
from services.changes import states as release_states
from services.pdlc import plain_apps, plain_checks, plain_words as words
from services.pdlc.app_check import ALL_CHECK_OUTCOMES, OUTCOME_FAILED, OUTCOME_PASSED, OUTCOME_PASSED_UNCOUNTED
from services.pdlc.plain_text import NO_NAME, code_span, plain, quoted, readable_test_name
from services.pdlc.plain_words import APPROVAL, PROVE, RELEASE, TICKET, Asked, Card, ChangeFacts, Reader, SentBack, Suite, say

GOOD = ChangeFacts(
    kind=PROVE, state="running", what="New address form", maker="Priya", stage=APPROVAL, tests=Suite(OUTCOME_PASSED, ran=48), complete=True,
    review=words.REVIEW_CLEAN, sensitive=False, needs=1, has_pull=True, asked_github=True, newer_version=False)
MAY = Reader(is_person=True, may_run=True, card=Card(7))
# Every reason that ``scorecard._assess_attestation_and_blocks`` can give, and one that nobody has written words for.
BLOCKS = (
    "test_integrity_escalate", "test_integrity_error", "review_attestation_missing", "review_attestation_invalid", "review_attestation_stale",
    "review_blocking", "ac_coverage_incomplete", "check_missing", *(f"check_{one}" for one in ALL_CHECK_OUTCOMES if one != OUTCOME_PASSED))
INTERNAL = ("baseline", "scorecard", "provenance", "digest", "attestation", "sandbox", "blueprint", "pull request", " pr ", " sha", "commit",
            "branch", "tier", "sec-08", "_")


def _everything_said(facts: ChangeFacts, reader: Reader = MAY) -> str:
    said = say(facts, reader)
    back = plain_checks.send_back(facts, reader, said, ())
    parts = [said.headline, said.why, words.action(facts, reader, said.verdict), *plain_checks.coming(facts, said)]
    parts += [part for item in plain_checks.checked(facts) for part in (item["text"], *item["items"])]
    parts += [plain_checks.approve(facts, reader, said)[name] or "" for name in ("why_not", "does")]
    parts += [back["why_not"] or "", plain_checks.check_again(facts, reader, said)["why_not"] or ""]
    return "\n".join(parts)


def test_safe_when_everything_is_known_and_good():
    said = say(GOOD, MAY)
    assert (said.verdict, said.headline) == ("safe", "Ready to approve")
    assert said.why == "None of its 48 tests failed. It needs your approval."


@pytest.mark.parametrize("block", [*BLOCKS, "something_new_that_nobody_wrote_words_for"])
@pytest.mark.parametrize("state", [*OPEN_STATES, *ENDED_STATES])
def test_no_block_reason_is_ever_called_safe(block, state):
    facts = replace(GOOD, blocks=(block,), state=state)
    said = say(facts, MAY)
    assert said.verdict in ("not_yet", "could_not_check")
    assert "safe to release" not in _everything_said(facts).lower()
    assert said.why


def test_each_known_block_reason_has_its_own_words():
    assert set(BLOCKS) == set(words.BLOCK_WORDS)


@pytest.mark.parametrize("change", [
    {"complete": False}, {"tests": Suite()}, {"tests": Suite(OUTCOME_PASSED)}, {"tests": Suite(OUTCOME_PASSED, ran=48, failed=1)},
    {"tests": Suite("a new outcome", ran=48)}, {"newer_version": True}, {"newer_version": None}, {"newer_version": None, "is_silent": True}, {"is_app_clear": False}, {"newer_check": True}, {"escalated": True}, {"build": False},
    {"alerts": False}, {"review": words.REVIEW_STALE}, {"review": words.REVIEW_INVALID}, {"review": words.REVIEW_MISSING},
    {"review": words.REVIEW_BLOCKING}, {"review": "a new kind of review"}, {"tests": Suite(OUTCOME_PASSED_UNCOUNTED)},
])
def test_one_fact_that_is_missing_or_bad_is_enough(change):
    assert say(replace(GOOD, **change), MAY).verdict != "safe"


@pytest.mark.parametrize("stage", [words.READING, words.PLAN, words.BUILDING, words.TESTING, words.FIXING, words.REVIEWING, words.LOOKING,
                                   words.AFTER_APPROVAL, words.ASKING, "a new stage"])
@pytest.mark.parametrize("kind", [PROVE, TICKET])
def test_a_run_that_goes_on_is_never_called_safe(stage, kind):
    facts = replace(GOOD, kind=kind, stage=stage, complete=False)
    assert say(facts, MAY).verdict == "checking"
    assert "safe" not in _everything_said(facts).lower()


@pytest.mark.parametrize("state", [*release_states.STATES, words.VERIFYING, words.NOT_GENUINE, words.NOT_VERIFIED, words.PERHAPS_OUT,
                                   words.NOT_ASKED, "a new state", None])
def test_a_release_is_never_called_safe_and_released_only_when_it_is_out(state):
    facts = ChangeFacts(kind=RELEASE, state="running", what="Release of New address form", release=state)
    said = say(facts, MAY)
    assert said.verdict != "safe"
    assert (said.verdict == "finished") == (state == release_states.VERIFIED)
    assert said.headline and said.why


def test_every_state_of_a_release_has_words():
    assert set(release_states.STATES) <= set(words.RELEASE_WORDS)


def test_no_review_is_said_and_never_called_no_problems():
    facts = replace(GOOD, review=words.REVIEW_NONE)
    assert "Nobody has looked for security problems." in say(facts, MAY).why
    security = next(one for one in plain_checks.checked(facts) if one["key"] == "security")
    assert security == {"key": "security", "state": "unknown", "text": "Nobody has looked for security problems in this change.", "items": []}


@pytest.mark.parametrize("review", [words.REVIEW_NONE, words.REVIEW_STALE, words.REVIEW_INVALID, words.REVIEW_MISSING, words.REVIEW_BLOCKING,
                                    words.REVIEW_NOTES, "new"])
def test_no_security_problems_is_said_only_after_a_clean_review(review):
    assert "No security problems found" not in _everything_said(replace(GOOD, review=review, review_count=2))
    assert "No security problems found" in _everything_said(GOOD)


def test_tests_that_were_not_counted_say_so():
    facts = replace(GOOD, tests=Suite(OUTCOME_PASSED_UNCOUNTED), blocks=("check_passed (uncounted)",), stage=words.OVER, state="finished")
    said = say(facts, MAY)
    assert (said.verdict, said.headline) == ("could_not_check", "We can't tell if this is safe")
    assert "we could not count them" in said.why


@pytest.mark.parametrize(("tests", "why"), [
    (Suite(OUTCOME_FAILED, 48, 2, ("Sign in with saved password", "Sign in after a password reset")),
     "2 of its 48 tests failed: sign in with saved password and sign in after a password reset."),
    (Suite(OUTCOME_FAILED, 48, 1, ("HTTP 404 page",)), "1 of its 48 tests failed: HTTP 404 page."),
    (Suite(OUTCOME_FAILED, 48, 4, ("A b", "C d", "E f", "G h"), on_main=1),
     "4 of its 48 tests failed: a b, c d and 2 more. 1 of them already failed before this change."),
    (Suite(OUTCOME_FAILED, 48, 2, ("A b", "C d"), on_main=2), "2 of its 48 tests failed: a b and c d. They already failed before this change."),
    (Suite(OUTCOME_FAILED), "Its tests did not pass, and they did not say which one failed."),
])
def test_failed_tests_are_named_and_not_explained(tests, why):
    facts = replace(GOOD, tests=tests, blocks=("check_failed",), stage=words.OVER, state="finished")
    assert say(facts, MAY) == ("not_yet", "Don't release this yet", why)


@pytest.mark.parametrize(("log", "why"), [
    ("App check timed out.\nsecret log", "The tests took too long, so we stopped them."),
    ("Setup command failed (exit 1).", "The app could not be set up, so its tests never ran."),
    ("App has no check_command configured.", "Nobody has told us how to test this app."),
    ("Sandbox polling failed: Traceback token=abc", "Something went wrong while its tests ran."),
])
def test_why_it_could_not_be_checked_never_repeats_the_log(log, why):
    facts = replace(GOOD, tests=Suite("could not check", log=log), blocks=("check_could not check",), stage=words.OVER, state="finished")
    assert say(facts, MAY).why == why


@pytest.mark.parametrize(("ending", "said"), [
    ({"ended": words.SAID_NO, "ended_by": "Bob", "stage": APPROVAL, "ended_why": "Too\nrisky"}, ("stopped", "Not approved", "Bob said no: “Too risky”.")),
    ({"ended": words.BY_HAND, "ended_by": "Bob"}, ("stopped", "Stopped", "Bob stopped it before it was done. So we can't say whether it is safe.")),
    ({"ended": words.BROKE, "state": "failed", "complete": False},
     ("could_not_check", "We can't tell if this is safe", "Our check broke off before it was done. So we can't say whether it is safe.")),
    ({"ended": words.BROKE, "state": "failed", "approved": True},
     ("stopped", "Approved, but the last step failed", "It was approved, but GitHub did not take note of it. Someone has to look at it on GitHub.")),
    ({"ended_early": words.UNCLEAR, "state": "finished", "kind": TICKET, "tests": Suite()},
     ("stopped", "The ticket needs more detail", "We did not build anything, because we can't tell what is wanted. Our question is on the ticket.")),
])
def test_how_a_run_ended(ending, said):
    assert say(replace(GOOD, **{"state": "stopped", "stage": words.OVER, **ending}), MAY) == said


def test_approved_and_merged_say_what_is_left_to_do():
    done = replace(GOOD, state="finished", stage=words.OVER, approved=True, approved_by=("Bob", "Carol"))
    assert say(done).why == "Approved by Bob and Carol. GitHub knows that. Someone still has to merge it there."
    assert say(replace(done, kind=TICKET, merged=True)).why == "Approved by Bob and Carol. It is now part of the app's main version. We have not released it."
    assert say(replace(done, newer_version=True)).verdict == "not_yet"


def test_what_a_yes_does_follows_the_kind_of_run_and_the_rules():
    assert "Someone still has to merge it there." in plain_checks.does(GOOD, 1)
    assert plain_checks.does(replace(GOOD, kind=TICKET, merges_itself=True), 1).startswith("When you approve, we merge it into the app's main version straight away.")
    assert plain_checks.does(GOOD, 2).startswith("It needs 2 approvals, and yours is one. After the last one, we tell GitHub. ")
    assert "signed on its ticket" in plain_checks.does(replace(GOOD, kind=RELEASE), 1)
    assert plain_checks.does(replace(GOOD, stage=words.PLAN), 1) == "When you say yes, we start building it, from this plan."
    assert plain_checks.does(replace(GOOD, stage=words.HELP), 1).startswith("When you say yes, you take over from here.")
    assert all("customer" not in plain_checks.does(replace(GOOD, stage=stage), 1).lower() for stage in (APPROVAL, words.PLAN, words.HELP))


def test_a_newer_version_can_not_be_approved_from_here():
    facts = replace(GOOD, newer_version=True)
    reader = plain_checks.as_it_stands(facts, MAY)
    assert plain_checks.approve(facts, reader, say(facts, reader))["may"] is False
    assert plain_checks.as_it_stands(GOOD, MAY) == MAY
    assert plain_checks.approve(GOOD, MAY, say(GOOD, MAY))["may"] is True


def test_what_was_asked_for_is_named_when_it_is_missing():
    facts = replace(GOOD, kind=TICKET, blocks=("ac_coverage_incomplete",), asked=Asked(4, 3, ("Show a receipt after payment",)))
    item = next(one for one in plain_checks.checked(facts) if one["key"] == "asked_for")
    assert item == {"key": "asked_for", "state": "bad", "text": "3 of the 4 things asked for are done.", "items": ["Show a receipt after payment"]}
    assert say(facts).why == "3 of the 4 things asked for are done."


def test_the_newest_version_is_unknown_when_github_does_not_answer():
    def version(**known):
        return next((one["state"] for one in plain_checks.checked(replace(GOOD, **known)) if one["key"] == "version"), None)

    silent = {"newer_version": None, "is_silent": True}
    assert [version(asked_github=False), version(**silent), version(), version(newer_version=True)] == [None, "unknown", "ok", "bad"]


def test_no_internal_word_is_in_any_sentence():
    every = [GOOD, *(replace(GOOD, blocks=(one,)) for one in (*BLOCKS, "new")), *(replace(GOOD, stage=one, complete=False) for one in (
        words.READING, words.PLAN, words.BUILDING, words.FIXING, words.HELP, words.ASKING)), replace(GOOD, sensitive=True, needs=2, risks=(
            "Changed or removed test file(s): tests/a_b.py.", "SEC-08 [x]: y", "Lockfile 'a_b'", "brand_new reason")),
        *(ChangeFacts(kind=RELEASE, state="running", what="x", release=one) for one in (*release_states.STATES, None)),
        replace(GOOD, sent_back=SentBack("2026-01-01T00:00:00+00:00", "Sam", "Bob")), replace(GOOD, kind=TICKET, merges_itself=True)]
    for facts in every:
        said = f" {_everything_said(facts).lower()} "
        assert [word for word in INTERNAL if word in said] == [], facts


@pytest.mark.parametrize(("raw", "readable"), [
    ("tests.auth.test_login::test_sign_in_with_saved_password[chrome-1]", "Sign in with saved password"),
    ("com.acme.LoginTest::testSignInWithSavedPassword", "Sign in with saved password"), ("TestSignIn/with_empty_password", "With empty password"),
    ("Checkout works in Safari", "Checkout works in Safari"), ("src/login.test.ts", "Login"), ("test_HTTP_404_page", "HTTP 404 page"),
    ("should show a receipt", "Show a receipt"), ("", NO_NAME), ("::", NO_NAME), ("@evil <img src=x> [link](http://x)", "Evil img src x"),
    ("test_\u202egnp.exe", "Gnp exe"),
])
def test_readable_test_name(raw, readable):
    assert readable_test_name(raw) == readable


def test_text_from_outside_stays_words_in_a_comment():
    name = "test`x` @octocat [a](https://evil.example)\n# Title\u202e"
    facts = replace(GOOD, tests=Suite(OUTCOME_FAILED, 3, 1, (readable_test_name(name),)), blocks=("check_failed",), stage=words.OVER)
    body = plain_checks.comment(facts, [name], "ping @everyone, see https://evil.example #12\n# Big\n- [x](y) ![p](z) <b>")
    [test_line] = [line for line in body.splitlines() if "octocat" in line]
    assert test_line == "- `test'x' @octocat [a](https://evil.example) # Title`"
    note = [line for line in body.splitlines() if line.startswith(">")]
    assert len(note) == 3
    assert "@everyone" not in body and "https://evil" not in "\n".join(note) and r"\#12" in note[0]
    assert note[1].startswith(r"> \#") and r"\[x\]\(y\)" in note[2] and r"\<b\>" in note[2]


@pytest.mark.parametrize(("change", "says", "leaves_out"), [
    ({"blocks": ("review_blocking",), "review": words.REVIEW_BLOCKING, "review_count": 2}, "2 problems that must be fixed first", "could not"),
    ({"blocks": ("review_blocking", "test_integrity_error"), "review": words.REVIEW_BLOCKING}, "problems that must be fixed first", "could not find out"),
])
def test_the_comment_says_what_is_wrong_and_nothing_that_we_do_not_know(change, says, leaves_out):
    body = plain_checks.comment(replace(GOOD, stage=words.OVER, state="finished", **change), [])
    assert says in body and leaves_out not in body


def test_a_code_span_can_not_be_ended_and_a_title_is_one_line():
    assert code_span("a``b\n```c") == "`a''b '''c`"
    assert plain("a\n\tb\u202e\x00c   d") == "a b c d"
    assert quoted("\n\na\n\n\n\nb\n") == "> a\n>\n> b"


def test_many_failed_tests_are_cut_short():
    names = [f"test_{one}_x" for one in range(14)]
    facts = replace(GOOD, tests=Suite(OUTCOME_FAILED, 20, 14, tuple(readable_test_name(one) for one in names)), blocks=("check_failed",))
    item = next(one for one in plain_checks.checked(facts) if one["key"] == "tests")
    assert (len(item["items"]), item["items"][-1]) == (11, "and 4 more")
    assert "- and 4 more" in plain_checks.comment(facts, names)


@pytest.mark.parametrize(("main", "checking", "state", "text"), [
    (None, False, "not_checked", "Not checked yet."), (None, True, "checking", "Not checked yet. The first check is running."),
    ({"outcome": "passed"}, False, "working", "Working. Its tests passed the last time we checked."),
    ({"outcome": "passed"}, True, "working", "Working. Its tests passed the last time we checked. A new check is running."),
    ({"outcome": "failed", "failing_tests": ["a", "b"], "tests_run": 9}, False, "failing", "2 of its 9 tests failed the last time we checked."),
    ({"outcome": "passed (uncounted)"}, False, "not_checked", "Not checked yet. Its tests ran, but we could not count them."),
    ({"outcome": "something new"}, False, "not_checked", "Not checked yet."), ({}, False, "not_checked", "Not checked yet."),
])
def test_how_an_app_stands(main, checking, state, text):
    assert plain_apps.app_words(main, checking) == {"state": state, "text": text}


def test_who_may_send_back_and_when():
    bad = replace(GOOD, tests=Suite(OUTCOME_FAILED, 3, 1), blocks=("check_failed",), stage=words.OVER, state="finished")

    def why_not(facts, reader=MAY):
        return plain_checks.send_back(facts, reader, say(facts, reader), ())["why_not"]

    assert why_not(bad) is None
    assert why_not(GOOD) == "Nothing is wrong with it, so there is nothing to send back."
    for change in ({"kind": TICKET}, {"newer_version": True}, {"newer_check": True}, {"has_pull": False}, {"sent_before": True},
                   {"sent_back": SentBack("2026-01-01T00:00:00+00:00", "Sam", "Bob")}):
        assert why_not(replace(bad, **change))
    assert why_not(bad, Reader(is_person=True)) == "Your role in this workspace may only read this."
    assert why_not(bad, Reader()) == "Sign in to send it back."


@pytest.mark.parametrize("facts", [
    replace(GOOD, stage=words.BUILDING, complete=False), replace(GOOD, stage=words.PLAN, complete=False),
    replace(GOOD, stage=words.OVER, state="finished", complete=False), replace(GOOD, stage=words.OVER, state="stopped", complete=False),
])
def test_nothing_is_said_about_a_change_that_a_ticket_does_not_have_yet(facts):
    facts = replace(facts, kind=TICKET, tests=Suite(), has_pull=False)
    said = say(facts, MAY)
    for part in (plain_checks.send_back(facts, MAY, said, ()), plain_checks.check_again(facts, MAY, said)):
        assert (part["may"], part["why_not"]) == (False, None)


def test_when_only_github_is_silent_nobody_has_to_find_out_what_stopped_the_check():
    silent = replace(GOOD, newer_version=None, asked_github=True, is_silent=True)
    assert plain_checks.coming(silent, say(silent, MAY))[0] == "Someone tries again when GitHub answers"
    broken = replace(silent, tests=Suite("could not check"))
    assert plain_checks.coming(broken, say(broken, MAY))[0] == "Someone puts right what stopped the check"


@pytest.mark.parametrize("change", [
    {"newer_version": True}, {"tests": Suite(OUTCOME_FAILED, 3, 1), "blocks": ("check_failed",)}, {"tests": Suite("could not check"), "blocks": ("check_could not check",)},
    {"sent_back": SentBack("2026-01-01T00:00:00+00:00", "Sam", "Bob")},
])
def test_a_yes_to_this_check_does_not_count_for_the_next_one(change):
    one_yes = replace(GOOD, needs=2, approved_by=("Bob",))
    assert plain_checks.coming(one_yes, say(one_yes, MAY))[0] == "One more person approves it"
    again = replace(one_yes, **change)
    assert "2 people approve it" in plain_checks.coming(again, say(again, MAY))
