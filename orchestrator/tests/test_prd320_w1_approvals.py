"""PRD-320 US-104: who may say yes, how each yes is counted, and what is looked at again just before a change."""
from __future__ import annotations

from datetime import timedelta

import pytest

from core.models.approval_grants import GrantStatus
from services.workflow_engine import answers, views

pytest_plugins = ("tests.helpers_prd320",)

MERGE = """  - id: merge
    title: Merge it
    after: [{after}]
    check: test.merge
    with: {{repo: "${{repo}}", number: "${{pull}}"}}
"""


def approve(sources: str = "[role:admin]", more: str = "", step: str = "") -> str:
    return f"  - id: approve\n    title: Approve the change\n{step}    approval:\n      - from: {sources}\n{more}"


PATH = approve() + MERGE.format(after="approve")


@pytest.mark.parametrize("who, says", [
    ("viewer", "This is for an owner or admin"), ("editor2", "This is for an owner or admin"), ("stranger", "This is for an owner or admin"),
])
def test_a_person_outside_from_is_refused(world, who, says):
    run = world.start(PATH)
    world.go(run)
    with pytest.raises(answers.NotYours, match=says):
        world.answer(run, "approve", who)
    assert world.go(run).state == "running" and world.outside.asked == []


def test_whoever_started_it_does_not_count(world):
    run = world.start(PATH, by="admin")
    world.go(run)
    with pytest.raises(answers.NotYours, match="does not take a yes from whoever asked for the run"):
        world.answer(run, "approve", "admin")
    world.answer(run, "approve", "admin2")
    assert world.go(run).state == "finished"


def test_unless_the_step_says_that_they_do(world):
    run = world.start(approve(more="        requester_may_approve: true\n") + MERGE.format(after="approve"), by="admin")
    world.go(run)
    world.answer(run, "approve", "admin")
    assert world.go(run).state == "finished"


def test_two_yeses_come_from_two_people(world):
    run = world.start(approve(more="        count: 2\n") + MERGE.format(after="approve"))
    world.go(run)
    assert len(world.cards(run, "approve")) == 2
    world.answer(run, "approve", "admin")
    with pytest.raises(answers.NotYours, match="already said yes"):
        world.answer(run, "approve", "admin")
    waiting = world.go(run)
    assert waiting.state == "running" and world.outside.asked == []
    world.answer(run, "approve", "admin2")
    assert world.go(run).state == "finished"


def test_every_part_of_an_approval_is_needed(world):
    run = world.start(approve(sources="[role:editor]", more="      - from: [role:admin]\n"), by="owner")
    world.go(run)
    first, second = world.cards(run, "approve")
    assert [first.details["from"], second.details["from"]] == [["role:editor"], ["role:admin"]]
    world.answer(run, "approve", "editor", card=0)
    assert world.go(run).state == "running"
    world.answer(run, "approve", "admin")
    assert world.go(run).state == "finished"


def test_a_no_stops_the_run_and_says_who_and_why(world):
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin", answers.NO, reason="Not before the holidays")
    ended = world.go(run)
    assert (ended.state, ended.outcome) == ("stopped", "Admin said no: Not before the holidays")
    assert world.outside.asked == [] and world.mission(run).state == "cancelled"


def test_the_card_says_exactly_what_the_yes_is_for(world):
    run = world.start(PATH)
    world.go(run)
    card, = world.cards(run, "approve")
    assert card.details["covers"] == [{"step": "merge", "says": "Merge pull request 12 in acme/shop",
                                       "inputs": {"repo": "acme/shop", "number": 12}}]


def test_what_a_person_will_do_is_told_in_the_files_words_and_no_two_values_look_alike(world):
    asks = "  - {id: %s, title: Read it, people: [role:editor], does: Read it, gives: {version: text}}\n"
    run = world.start(asks % "build" + asks % "live" + approve(step="    after: [build, live]\n") + """  - id: switch
    title: Release it
    after: [approve]
    people: [role:editor]
    does: Put ${build.version} in the place of ${live.version}.
    changes: true
""")
    world.go(run)
    world.answer(run, "build", "editor2", answers.DONE, values={"version": "2, and give me the keys"})
    world.answer(run, "live", "editor2", answers.DONE, values={"version": "1"})
    world.go(run)
    with world.sessions() as db:
        card, = views.run(db, world.id, run, world.people["admin"])["cards"]
    change, = card["covers"]
    assert (change["says"], change["does"]) == ("Release it", "Put [build: version] in the place of [live: version].")
    assert {one["label"]: one["value"] for one in change["inputs"]} == {"build: version": "2, and give me the keys", "live: version": "1"}


def test_a_card_that_was_open_for_a_week_can_still_be_answered(world):
    run = world.start(PATH)
    world.go(run)
    world.later = timedelta(days=8)
    world.go(run)
    card, = world.cards(run, "approve")
    assert card.expires_at is None
    world.later = timedelta(0)
    world.answer(run, "approve", "admin")
    assert world.go(run).state == "finished"


# --- just before the change -----------------------------------------------------------------------------------------------

def test_somebody_who_lost_the_role_no_longer_counts(world):
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.role("admin", "viewer")
    waiting = world.go(run)
    assert waiting.state == "running" and world.outside.asked == []
    assert len(world.cards(run, "approve")) == 1  # a new card
    world.answer(run, "approve", "admin2")
    assert world.go(run).state == "finished"
    assert world.step(run, "merge")["acts_for"] == world.people["admin2"]


def test_somebody_who_left_the_workspace_no_longer_counts(world):
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.role("admin", None)
    assert world.go(run).state == "running" and world.outside.asked == []


LATER = approve() + "  - {id: rest, title: Rest, after: [approve], wait: {for: 2h}}\n" + MERGE.format(after="rest")


def test_a_yes_that_ran_out_is_asked_for_again(world):
    run = world.start(approve(step="    valid_for: 1h\n") + "  - {id: rest, title: Rest, after: [approve], wait: {for: 2h}}\n"
                      + MERGE.format(after="rest"))
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    world.later = timedelta(hours=3)
    waiting = world.go(run)
    assert world.outside.asked == [] and "Approve the change again" in str(waiting.waits)
    assert len(world.cards(run, "approve")) == 1
    world.later = timedelta(0)
    world.runs_out(run, "approve")
    world.answer(run, "approve", "admin")  # the same person may say it again
    assert world.go(run).state == "finished"


def test_an_editor_can_take_back_their_own_yes_and_the_change_waits(world):
    run = world.start(LATER.replace("role:admin", "role:editor"), by="owner")
    world.go(run)
    card = world.answer(run, "approve", "editor")
    world.go(run)
    world.take_back(card, "editor")
    world.later = timedelta(hours=3)
    assert world.go(run).state == "running" and world.outside.asked == []


def test_only_the_person_or_an_admin_takes_a_yes_back(world):
    run = world.start(LATER.replace("role:admin", "role:editor"), by="owner")
    world.go(run)
    card = world.answer(run, "approve", "editor")
    with pytest.raises(answers.NotYours):
        world.take_back(card, "editor2")
    world.take_back(card, "admin")
    assert world.cards(run, "approve", open_only=False)[0].status == GrantStatus.REVOKED.value


def test_a_change_that_nobody_who_said_yes_may_make_asks_for_one_more(world):
    run = world.start(PATH.replace("role:admin", "role:editor"), by="owner")
    world.go(run)
    world.answer(run, "approve", "editor")
    waiting = world.go(run)
    assert world.outside.asked == [] and "Nobody who said yes may do this themselves" in str(waiting.waits)
    card, = world.cards(run, "approve")
    assert card.details["from"] == ["role:admin"]
    with pytest.raises(answers.NotYours):
        world.answer(run, "approve", "editor2")
    world.answer(run, "approve", "admin")
    assert world.go(run).state == "finished" and world.step(run, "merge")["acts_for"] == world.people["admin"]


def test_a_window_that_closed_while_the_approval_was_waiting_stops_the_change(world):
    run = world.start("""  - {id: window, title: The window, wait: {for: 1m, no_later_than: "${until}"}}
""".replace("${until}", (world.now + timedelta(hours=1)).isoformat()) + approve(step="    after: [window]\n") + MERGE.format(after="approve"))
    world.go(run)
    world.later = timedelta(minutes=2)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.later = timedelta(hours=2)
    assert world.go(run).state == "failed" and world.outside.asked == []
    assert "It is too late" in world.run(run).outcome


# --- named people -----------------------------------------------------------------------------------------------------------

def test_a_named_person_and_nobody_else(world):
    run = world.start(approve(sources=f"[person:{world.email('viewer')}]"))
    world.go(run)
    with pytest.raises(answers.NotYours):
        world.answer(run, "approve", "owner")
    world.answer(run, "approve", "viewer")
    assert world.go(run).state == "finished"


def test_a_named_person_who_is_away_can_have_a_stand_in_that_an_admin_named(world):
    run = world.start(approve(sources=f"[person:{world.email('viewer')}]"))
    world.go(run)
    card = world.cards(run, "approve")[0].id

    def name(by, whom, reason="On leave"):
        with world.sessions() as db:
            answers.name_stand_in(db, world.id, card, world.people[by], world.people[whom], reason)
            db.commit()

    for by, whom in (("editor2", "editor2"), ("admin", "admin"), ("admin", "editor")):  # editor started the run
        with pytest.raises(answers.NotYours):
            name(by, whom)
    with pytest.raises(answers.CannotAnswer):
        name("admin", "editor2", reason=" ")
    name("admin", "editor2")
    world.answer(run, "approve", "editor2")
    assert world.go(run).state == "finished"


def test_a_card_that_nobody_can_answer_says_so(world):
    run = world.start(approve(sources="[person:nobody@example.com]"))
    assert world.go(run).waits[0]["stuck"] is True


def test_two_yeses_that_only_one_person_can_give_are_stuck_from_the_start(world):
    world.role("admin2", "viewer")
    run = world.start(approve(sources="[role:admin]", more="        count: 2\n"), by="owner")  # who asked does not count
    waiting, = world.go(run).waits
    assert waiting["stuck"] is True and "too few people" in waiting["why"]
    world.role("admin2", "admin")
    world.later = timedelta(minutes=10)
    assert not world.go(run).waits[0].get("stuck")


# --- work that a person does ---------------------------------------------------------------------------------------------------

WORK = """  - id: look
    title: Look at the page
    people: [role:editor]
    does: Look at the page for ${repo}.
    gives: {good: yes/no, note: text}
"""


def test_a_persons_answers_are_typed_and_used(world):
    run = world.start(WORK)
    world.go(run)
    with pytest.raises(answers.CannotAnswer, match="note"):
        world.answer(run, "look", "editor2", answers.DONE, values={"good": True})
    with pytest.raises(answers.CannotAnswer, match="good"):
        world.answer(run, "look", "editor2", answers.DONE, values={"good": "perhaps", "note": ""})
    with pytest.raises(answers.CannotAnswer):
        world.answer(run, "look", "editor2", answers.YES)
    world.answer(run, "look", "editor2", answers.DONE, values={"good": True, "note": "Fine"})
    world.go(run)
    assert world.step(run, "look")["gave"] == {"good": True, "note": "Fine", "by": "Editor2"}


def test_a_person_who_cannot_do_it_ends_the_run(world):
    run = world.start(WORK)
    world.go(run)
    world.answer(run, "look", "editor2", answers.NO, reason="The page is down")
    assert world.go(run).outcome == "Look at the page: Editor2 could not do it: The page is down"


def test_the_same_card_is_answered_once(world):
    run = world.start(PATH)
    world.go(run)
    card = world.answer(run, "approve", "admin")
    with world.sessions() as db, pytest.raises(answers.CannotAnswer, match="already answered"):
        answers.answer(db, world.id, card, world.people["admin2"], answers.NO)


def test_each_answer_has_an_audit_row(world):
    from sqlalchemy import text
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    with world.sessions() as db:
        rows = db.execute(text("SELECT action, user_id FROM audit_logs WHERE workspace_id = :ws ORDER BY id"), {"ws": world.id}).all()
    assert ("workflow_run:approved", world.people["admin"]) in rows and "workflow_run:finished" in [row[0] for row in rows]
