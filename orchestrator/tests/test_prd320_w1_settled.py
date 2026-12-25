"""PRD-320 rule 8: what became of a change is found out before anything else, also when its window has closed, its yes has run
out, or the run has ended. And each change leaves a record of what it was and who said yes to it."""
from __future__ import annotations

import asyncio
from datetime import timedelta

from sqlalchemy import text

from services.workflow_engine import answers, cards, changed, outside, views
from services.workflow_engine.checks.base import CannotTell, CheckFailed, NoAnswer
from services.workflow_engine.clock import runs_to_look_at
from tests.test_prd320_w1_approvals import MERGE, PATH, approve

pytest_plugins = ("tests.helpers_prd320",)

BY_HAND = approve(step="    valid_for: 1h\n") + """  - id: switch
    title: Switch the till on
    after: [approve]
    people: [role:editor]
    does: Switch on the till of ${repo}.
    gives: {till: text}
    changes: true
"""


def lost(world, steps: str = PATH):
    """A change that was made, and whose answer never came."""
    world.outside.loses_the_answer = True
    run = world.start(steps)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    assert world.outside.asked == ["already", "do"]
    return run


def rows(world, action):
    with world.sessions() as db:
        return [(row.user_id, row.details) for row in db.execute(
            text("SELECT user_id, details FROM audit_logs WHERE workspace_id = :ws AND action = :action ORDER BY id"),
            {"ws": world.id, "action": f"workflow_run:{action}"}).all()]


def due(world, run):
    """Whether the clock would look at it, once its time has come."""
    with world.sessions() as db:
        db.execute(text("UPDATE workflow_runs SET look_again_at = now() - interval '1 second' WHERE id = :id AND look_again_at IS NOT NULL"),
                   {"id": run})
        db.commit()
        return run in runs_to_look_at(db)


# --- while the run is open ------------------------------------------------------------------------------------------------

def test_a_change_is_found_although_its_window_has_closed_since(world):
    window = '  - {id: window, title: The window, wait: {for: 1s, no_later_than: "%s"}}\n' % (world.now + timedelta(hours=1)).isoformat()
    world.outside.loses_the_answer = True
    run = world.start(window + approve(step="    after: [window]\n") + MERGE.format(after="approve"))
    world.go(run)
    world.later = timedelta(minutes=1)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    world.later = timedelta(hours=2)
    assert world.go(run).state == "finished" and world.outside.asked == ["already", "do", "already"]


def test_a_change_is_found_although_its_yes_was_taken_back_since(world):
    run = lost(world)
    world.take_back(world.cards(run, "approve", open_only=False)[0].id, "admin")
    world.later = timedelta(minutes=2)
    assert world.go(run).state == "finished" and world.cards(run, "approve") == []


def test_a_change_that_is_not_there_is_made_only_if_the_yes_still_counts(world):
    run = lost(world)
    world.outside.there = False
    world.take_back(world.cards(run, "approve", open_only=False)[0].id, "admin")
    world.later = timedelta(minutes=2)
    assert world.go(run).state == "running" and world.outside.asked.count("do") == 1
    assert len(world.cards(run, "approve")) == 1


def test_that_it_cannot_even_be_asked_is_not_a_no(world):
    run = lost(world)
    world.outside.cannot_say = CheckFailed("GitHub is not connected any more")
    world.later = timedelta(minutes=2)
    waiting = world.go(run)
    assert waiting.state == "running" and "Nobody can tell whether this happened" in waiting.waits[0]["why"]


def test_after_did_not_happen_a_system_that_still_cannot_tell_does_not_ask_again(world):
    world.outside.cannot_say = CannotTell("The branch was deleted")
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    world.answer(run, "merge", "admin2", cards.DID_NOT)
    world.outside.loses_the_answer = True
    world.go(run)  # made again, and this answer is lost too
    world.later = timedelta(minutes=2)
    assert "Nobody can tell" in world.go(run).waits[0]["why"]  # what was said before was about the first try
    assert world.outside.asked.count("do") == 1 and len(world.cards(run, "merge")) == 1


# --- after the run has ended ----------------------------------------------------------------------------------------------

def test_a_change_that_was_sent_is_still_found_out_after_a_stop(world):
    run = lost(world)
    world.control("stop", run)
    assert world.run(run).look_again_at is not None and due(world, run)
    world.later = timedelta(minutes=2)
    ended = world.go(run)
    assert ended.state == "stopped" and ended.look_again_at is None and not due(world, run)
    assert world.steps(run)["merge"] == "done" and world.outside.asked == ["already", "do", "already"]
    assert len(rows(world, "changed")) == 1


def test_or_that_it_was_not_made(world):
    run = lost(world)
    world.outside.there = False
    world.control("stop", run)
    world.later = timedelta(minutes=2)
    assert world.go(run).look_again_at is None and world.outside.asked.count("do") == 1
    assert world.steps(run)["merge"] == "stopped" and "was not made" in world.step(run, "merge")["why"]
    assert len(rows(world, "change_failed")) == 1


def test_or_that_nobody_knows(world):
    run = lost(world)
    world.outside.cannot_say = NoAnswer("GitHub is down")
    world.control("stop", run)
    for _ in range(8):
        world.later += timedelta(minutes=10)
        world.go(run)
    assert world.run(run).look_again_at is None and "Look there" in world.step(run, "merge")["why"]
    (_, said), = rows(world, "change_not_known")
    assert said["says"] == "Merge pull request 12 in acme/shop" and said["error"] == "GitHub is down"


def test_a_call_that_was_claimed_and_not_yet_made_is_looked_for_and_not_made(world):
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.look(run)  # claimed by a worker that is gone before it calls
    world.control("stop", run)
    world.later = timedelta(minutes=5)
    world.go(run)
    assert world.outside.asked == ["already"] and world.steps(run)["merge"] == "stopped"


# --- the record -----------------------------------------------------------------------------------------------------------

def test_the_audit_log_says_what_was_changed_and_on_whose_yes(world):
    run = world.start(approve(more="        count: 2\n") + MERGE.format(after="approve"))
    world.go(run)
    world.answer(run, "approve", "admin")
    world.answer(run, "approve", "admin2")
    world.go(run)
    (by, said), = rows(world, "changed")
    assert by == world.people["admin"] and said["inputs"] == {"repo": "acme/shop", "number": 12} and said["gave"] == {"commit": "abc"}
    assert [one["by"] for one in said["rests_on"]] == [world.people["admin"], world.people["admin2"]]
    assert said["step"] == "merge" and said["version"] == 1


def test_a_change_that_was_refused_has_a_row_too(world, monkeypatch):
    async def refuse(call):
        raise CheckFailed("The branch is protected")
    from services.workflow_engine.checks import catalogue
    from dataclasses import replace
    monkeypatch.setitem(catalogue._CHECKS, "test.merge", replace(catalogue._CHECKS["test.merge"], do=refuse))
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin")
    assert world.go(run).state == "failed"
    (_, said), = rows(world, "change_failed")
    assert said["error"] == "The branch is protected" and rows(world, "changed") == []


# --- a change that a person makes ------------------------------------------------------------------------------------------

def test_what_a_person_changed_is_on_the_record(world):
    run = world.start(BY_HAND)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    world.answer(run, "switch", "editor2", answers.DONE, values={"till": "7"})
    assert world.go(run).state == "finished"
    (by, said), = rows(world, "changed")
    assert by == world.people["editor2"] and said["said_by_a_person"] and said["gave"] == {"till": "7"}
    assert said["says"] == "Switch the till on" and said["inputs"] == {"repo": "acme/shop"}
    assert [one["by"] for one in said["rests_on"]] == [world.people["admin"]]


def test_what_a_person_may_have_begun_is_still_named_after_a_stop(world):
    run = world.start(BY_HAND)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    world.control("stop", run)
    with world.sessions() as db:
        said, = views.run(db, world.id, run, world.people["admin"])["changed"]
    assert said.startswith("Switch the till on (repo: acme/shop)") and changed.NOT_KNOWN in said
    (_, row), = rows(world, "change_not_known")
    assert row["says"] == "Switch the till on" and [one["by"] for one in row["rests_on"]] == [world.people["admin"]]


def ran_out(world):
    run = world.start(BY_HAND)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    world.runs_out(run, "approve")
    waiting = world.go(run)
    card, = world.cards(run, "switch")
    assert card.details["sort"] == cards.ASK and "say whether it was done" in waiting.waits[-1]["why"]
    return run


def test_when_the_yes_runs_out_while_somebody_works_they_are_asked_whether_it_was_done(world):
    run = ran_out(world)
    world.answer(run, "switch", "editor2", cards.HAPPENED, values={"till": "7"})
    assert world.go(run).state == "finished" and world.step(run, "switch")["gave"]["till"] == "7"
    assert len(rows(world, "changed")) == 1


def test_nobody_may_have_begun_what_somebody_said_was_not_done(world):
    run = ran_out(world)
    world.answer(run, "switch", "editor2", cards.DID_NOT)
    world.control("stop", run)
    with world.sessions() as db:
        assert views.run(db, world.id, run, world.people["admin"])["changed"] == []
    assert rows(world, "change_not_known") == []


def test_and_if_it_was_not_the_yes_is_asked_for_again(world):
    run = ran_out(world)
    world.answer(run, "switch", "editor2", cards.DID_NOT)
    world.go(run)
    assert world.cards(run, "switch") == [] and len(world.cards(run, "approve")) == 1
    world.answer(run, "approve", "admin")  # the same person may say yes again
    world.go(run)
    card, = world.cards(run, "switch")
    assert card.details["sort"] == cards.WORK


def test_an_outside_call_only_asks_when_it_is_told_to(world):
    run = lost(world)
    world.outside.there = False
    world.later = timedelta(minutes=2)
    claim, = world.look(run).claims
    assert claim.only_ask and asyncio.run(outside.make(claim)).how == outside.NOT_THERE
