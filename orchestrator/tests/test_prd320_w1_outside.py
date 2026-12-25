"""PRD-320 US-103: an outside call is made once, and a run that lost the answer finds out before it does anything again."""
from __future__ import annotations

from datetime import timedelta

import pytest

from services.workflow_engine import answers, cards
from services.workflow_engine.checks import catalogue
from services.workflow_engine.checks.base import CannotTell, CheckFailed, NoAnswer

pytest_plugins = ("tests.helpers_prd320",)

READ = """  - id: tests
    title: Wait for its tests
    check: test.read
    with: {repo: "${repo}", number: "${pull}"}
"""
UNTIL = READ + "    until: {fact: tests, in: [passed]}\n    give_up_after: 1h\n"
CHANGE = """  - id: approve
    title: Approve the change
    approval:
      - from: [role:admin]
  - id: merge
    title: Merge it
    after: [approve]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""


def approved(world, steps: str = CHANGE):
    run = world.start(steps)
    world.go(run)
    world.answer(run, "approve", "admin")
    return run


def test_a_run_killed_before_its_answer_was_saved_finds_the_change_there(world):
    run = approved(world)
    claim, = world.look(run).claims
    import asyncio
    from services.workflow_engine import outside
    asyncio.run(outside.make(claim))  # done, and the worker dies here
    assert world.look(run).claims == []  # it may still be under way
    world.later = timedelta(minutes=2)
    assert world.go(run).state == "finished"
    assert world.outside.asked.count("do") == 1


def test_a_change_whose_answer_was_lost_is_not_made_twice(world):
    world.outside.loses_the_answer = True
    run = approved(world)
    assert world.go(run).state == "running"
    world.later = timedelta(minutes=2)
    assert world.go(run).state == "finished"
    assert world.outside.asked == ["already", "do", "already"]


def test_an_answer_that_comes_after_its_claim_ran_out_is_dropped(world):
    run = world.start(READ)
    late, = world.look(run).claims
    world.later = timedelta(minutes=2)
    again, = world.look(run).claims
    world.make(late)
    assert world.steps(run) == {"tests": "working"}
    world.make(again)
    assert world.run(run).state == "finished"


def test_a_check_that_waits_is_asked_again_until_it_holds(world):
    world.outside.answers = [{"tests": "running", "commit": "abc"}, {"tests": "passed", "commit": "abc"}]
    run = world.start(UNTIL)
    waiting = world.go(run)
    assert waiting.waits[0]["why"] == "tests: running"
    world.go(run)
    assert world.outside.asked == ["read"]  # not before its time
    world.later = timedelta(minutes=1)
    assert world.go(run).state == "finished"


def test_and_gives_up_when_its_time_is_over(world):
    world.outside.answers = [{"tests": "running", "commit": "abc"}]
    run = world.start(UNTIL)
    world.go(run)
    world.later = timedelta(hours=2)
    assert world.go(run).state == "failed" and "Gave up after 1 hour. tests: running" in world.run(run).outcome


def test_a_read_that_does_not_answer_is_tried_a_few_times(world):
    world.outside.answers = [NoAnswer("GitHub did not answer")]
    run = world.start(READ)
    for _ in range(6):
        world.go(run)
        world.later += timedelta(minutes=10)
    assert world.outside.asked == ["read"] * 5
    assert world.run(run).outcome == "Wait for its tests: GitHub did not answer"


def test_a_check_that_fails_ends_the_run_unless_the_step_may_fail(world):
    world.outside.answers = [CheckFailed("There is no pull request 12")]
    run = world.start(READ)
    assert world.go(run).outcome == "Wait for its tests: There is no pull request 12"
    run = world.start(READ + """    may_fail: true
  - {id: rest, title: Rest, after: [tests], when: {fact: tests.failed, in: [true]}, wait: {for: 1d}}
""")
    world.go(run)
    assert world.steps(run) == {"tests": "done", "rest": "waiting"}
    assert world.step(run, "tests")["gave"] == {"failed": True, "error": "There is no pull request 12"}


def test_a_fault_in_a_check_is_that_steps_fault_and_is_logged(world, caplog):
    world.outside.answers = [ZeroDivisionError("oops")]
    run = world.start(READ)
    waiting = world.go(run)
    assert "broke" in waiting.waits[0]["why"] and "oops" in caplog.text


def test_a_call_that_hangs_is_cut_off(world):
    import asyncio

    async def forever():
        await asyncio.sleep(60)
    world.outside.answers = [forever]
    run = world.start(READ)
    assert "No answer in 1 seconds" in world.go(run).waits[0]["why"]


@pytest.mark.parametrize("said, asked, state", [
    (cards.HAPPENED, ["already"], "finished"), (cards.DID_NOT, ["already", "already", "do"], "finished"),
])
def test_when_nobody_can_tell_an_admin_is_asked(world, said, asked, state):
    world.outside.cannot_say = CannotTell("The branch was deleted")
    run = approved(world)
    waiting = world.go(run)
    assert "Nobody can tell whether this happened" in waiting.waits[0]["why"] and world.outside.asked == ["already"]
    with pytest.raises(answers.NotYours):
        world.answer(run, "merge", "editor", said, values={"commit": "abc"})
    world.answer(run, "merge", "admin2", said, values={"commit": "abc"} if said == cards.HAPPENED else None)
    assert world.go(run).state == state and world.outside.asked == asked


def test_a_change_with_what_was_approved_and_nothing_else(world, monkeypatch):
    """The inputs are fixed from the file and the facts. If they were not the same as on the card, the step fails."""
    from services.workflow_engine import approvals
    run = approved(world)
    real = approvals.what
    monkeypatch.setattr(approvals, "what", lambda moving, step: {**real(moving, step), "inputs": {"repo": "acme/shop", "number": 13}})
    assert world.go(run).outcome == "Merge it: What it would do is not what was approved"
    assert world.outside.asked == []


def test_a_yes_still_counts_when_only_our_words_for_the_change_are_new(world, monkeypatch):
    from services.workflow_engine import approvals
    run = approved(world)
    real = approvals.what
    monkeypatch.setattr(approvals, "what", lambda moving, step: {**real(moving, step), "says": "Merge it, as a later release says it"})
    assert world.go(run).state == "finished"


def test_a_check_that_starts_to_change_things_needs_a_yes_in_a_run_already_under_way(world, monkeypatch):
    """The file was saved while the check only looked, so nobody was asked. Now it would change something."""
    run = world.start("  - {id: rest, title: Rest, wait: {for: 1h}}\n"
                      "  - {id: look, title: Look, after: [rest], check: test.read, with: {repo: \"${repo}\", number: \"${pull}\"}}\n")
    world.go(run)
    monkeypatch.setitem(catalogue._CHECKS, "test.read", catalogue._CHECKS["test.merge"])
    monkeypatch.setitem(catalogue._SPECS, "test.read", catalogue._SPECS["test.merge"])
    world.later = timedelta(hours=2)
    assert "nobody has to approve it" in world.go(run).outcome and world.outside.asked == []


def test_a_step_that_puts_another_back_is_never_held_up(world):
    run = approved(world, CHANGE + """  - {id: look, title: Look, after: [merge], check: test.read, may_fail: true, with: {repo: "${repo}", number: "${pull}"}}
  - id: back
    title: Put it back
    after: [look]
    when: {fact: look.failed, in: [true]}
    undoes: merge
    check: test.unmerge
    with: {repo: "${repo}", number: "${pull}"}
""")
    world.outside.answers = [CheckFailed("The site is down")]
    claim, = world.look(run).claims
    look, = world.make(claim).claims
    world.role("admin", "viewer")  # the yes would not count any more
    back, = world.make(look).claims
    world.outside.there = False  # ``already`` is asked first, and nothing was put back yet
    world.make(back)
    assert world.run(run).state == "finished" and world.outside.asked[-1] == "undo"
    assert world.step(run, "back")["acts_for"] == world.people["admin"]


EXPECT = READ + "    expect: {fact: tests, in: [passed]}\n"


def test_an_answer_that_is_not_what_it_has_to_be_fails_the_step(world):
    run = world.start(EXPECT)
    assert world.go(run).state == "finished"
    world.outside.answers = [{"tests": "failed", "commit": "abc"}]
    run = world.start(EXPECT)
    ended = world.go(run)
    assert ended.state == "failed" and "tests: failed" in ended.outcome
    assert world.step(run, "tests")["answer"] == {"tests": "failed", "commit": "abc"}
