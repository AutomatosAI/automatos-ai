"""PRD-320 US-302: an approval that is for a group, and one that wants a yes from each of several."""
from __future__ import annotations

from datetime import timedelta

import pytest

from config import config
from core.auth import person_groups
from services.workflow_engine import answers, views
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.compare import compare
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.edit import change
from services.workflow_engine.picture import draw
from tests.helpers_prd320 import flow

pytest_plugins = ("tests.helpers_prd320",)

ISSUER = "https://idp.example.test"
MERGE = """  - id: merge
    title: Merge it
    after: [approve]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""


def approval(*sources: str) -> str:
    return "  - id: approve\n    title: Approve the change\n    approval:\n" + "".join(f"      - {one}\n" for one in sources)


@pytest.fixture
def groups(world, monkeypatch):
    """Put somebody in groups, as their next sign-in would."""
    monkeypatch.setattr(config, "OIDC_CLAIM_GROUPS", "groups")
    monkeypatch.setattr(config, "OIDC_ISSUER", ISSUER)

    def put(who, *names, issuer=ISSUER):
        with world.sessions() as db:
            person_groups.keep(db, world.people[who], issuer, {"groups": list(names)})
            db.commit()
    return put


def test_a_group_may_approve_and_nobody_else(world, groups):
    groups("editor", "Release managers")
    groups("admin", "release managers")
    run = world.start(approval('from: ["group:Release managers"]') + MERGE, by="owner")
    world.go(run)
    with pytest.raises(answers.NotYours, match="This is for someone in the group Release managers"):
        world.answer(run, "approve", "admin")
    world.answer(run, "approve", "editor")


def test_a_yes_from_a_group_does_not_give_the_right_to_make_the_change(world, groups):
    """A group says who may approve. What a person may do in the workspace is their role, as before."""
    groups("viewer", "Release managers")
    run = world.start(approval('from: ["group:Release managers"]') + MERGE, by="owner")
    world.go(run)
    world.answer(run, "approve", "viewer")
    waiting = world.go(run)
    assert waiting.state == "running" and world.outside.asked == []


def test_somebody_who_was_taken_out_of_the_group_no_longer_counts(world, groups):
    groups("admin", "Release managers")
    run = world.start(approval('from: ["group:Release managers"]')
                      + "  - id: rest\n    title: Wait a day\n    after: [approve]\n    wait: {for: 1d}\n"
                      + MERGE.replace("[approve]", "[approve, rest]"), by="owner")
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    groups("admin")
    groups("admin2", "Release managers")
    world.later = timedelta(days=2)
    assert world.go(run).state == "running" and world.outside.asked == []
    world.answer(run, "approve", "admin2")
    assert world.go(run).state == "finished"


def test_a_group_of_an_earlier_provider_does_not_count(world, groups):
    groups("admin", "Release managers", issuer="https://earlier.example.test")
    run = world.start(approval('from: ["group:Release managers"]') + MERGE, by="owner")
    world.go(run)
    with pytest.raises(answers.NotYours):
        world.answer(run, "approve", "admin")


def test_a_group_with_nobody_in_it_is_said_on_the_run(world, groups):
    run = world.start(approval('from: ["group:Release managers"]') + MERGE, by="owner")
    world.go(run)
    step = world.step(run, "approve")
    assert step["stuck"] and "someone in the group Release managers" in step["why"]


def test_a_yes_from_each_is_a_yes_from_each(world, groups):
    groups("admin", "Release managers", "Security")
    groups("admin2", "Security")
    run = world.start(approval('one_from_each: ["group:Release managers", "group:Security"]') + MERGE, by="owner")
    world.go(run)
    assert [card.details["from"] for card in world.cards(run, "approve")] == [["group:Release managers"], ["group:Security"]]
    world.answer(run, "approve", "admin")
    with pytest.raises(answers.NotYours, match="already said yes"):
        world.answer(run, "approve", "admin")
    assert world.go(run).state == "running" and world.outside.asked == []
    world.answer(run, "approve", "admin2")
    assert world.go(run).state == "finished"


def test_the_run_shows_what_each_group_still_owes(world, groups):
    groups("admin", "Release managers")
    groups("admin2", "Security")
    run = world.start(approval('one_from_each: ["group:Release managers", "group:Security"]') + MERGE, by="owner")
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    with world.sessions() as db:
        shown = views.run(db, world.id, run, world.people["admin2"])
    still = [card for card in shown["cards"] if card["step"] == "approve"]
    assert len(still) == 1 and "Security" in str(still) and "Release managers" not in str(still)
    assert "someone in the group Security" in shown["steps"]["approve"]["why"]


@pytest.mark.parametrize("source, said", [
    ("one_from_each: [role:admin]", "two or more"),
    ("{one_from_each: [role:admin, role:editor], count: 2}", "no field called count"),
    ("{one_from_each: [role:admin, role:editor], from: [role:admin]}", "in one of"),
    ("requester_may_approve: true", "in one of"),
    ('from: ["group:"]', "group: and its name"),
    ('from: ["group: Release"]', "group: and its name"),
    ('from: ["group:${repo}"]', ""),
    ('from: ["groups:Release"]', "group: and its name"),
])
def test_a_source_that_does_not_say_who_is_refused(world, source, said):
    with pytest.raises(BadWorkflow, match=said):
        parse(flow(approval(source) + MERGE), CATALOGUE)


# --- what an edit takes away ----------------------------------------------------------------------------------------------------

BOTH = 'one_from_each: ["group:Release managers", "group:Security"]'


def warned(old: str, new: str):
    before, after = (parse(flow(approval(one) + MERGE), CATALOGUE).body for one in (old, new))
    return compare(before, after, CATALOGUE)["warnings"]


@pytest.mark.parametrize("old, new, said", [
    (BOTH, 'from: ["group:Release managers"]', "no longer needs someone in the group Security"),
    (BOTH, '{from: ["group:Release managers", "group:Security"], count: 2}', "no longer needs"),
    ('from: ["group:Security"]', "from: [role:editor]", "no longer needs someone in the group Security"),
    ('from: ["group:Security"]', 'from: ["group:Security", "person:sam@example.com"]', "no longer needs someone in the group Security"),
    ('from: ["group:Security"]', 'from: ["group:security"]', "no longer needs someone in the group Security"),
])
def test_asking_less_of_a_group_is_warned_about(world, old, new, said):
    found = warned(old, new)
    assert len([one for one in found if said in one]) >= 1, found


@pytest.mark.parametrize("old, new", [
    ('from: ["group:Release managers"]', BOTH),
    ("from: [role:viewer]", 'from: ["group:Security"]'),
    ("{from: [role:viewer], count: 2}", BOTH),
    (BOTH, 'one_from_each: ["group:Security", "group:Release managers"]'),
])
def test_asking_as_much_or_more_is_not(world, old, new):
    assert warned(old, new) == []


def test_the_picture_says_each_group(world):
    words = str(draw(parse(flow(approval(BOTH) + MERGE), CATALOGUE).body, CATALOGUE))
    assert "Needs a yes from someone in the group Release managers" in words and "Needs a yes from someone in the group Security" in words


def test_a_group_on_the_picture_can_be_changed_for_another():
    text = flow(approval(BOTH) + MERGE)
    assert "group:Audit" in change(text, ("steps", 0, "approval", 0, "one_from_each", 1), "group:Audit")
