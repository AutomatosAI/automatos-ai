"""PRD-320 US-304: a standing rule is an admin's yes, given ahead to one kind of change until a day. Turned off, it stops every run
that has not made its change yet."""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from modules.tools.discovery.handlers_workflows import WORKFLOW_HANDLERS
from services.workflow_engine import answers, standing
from services.workflow_engine.checks import checks_here
from services.workflow_engine.compare import compare
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.guide import guide
from tests.helpers_prd320 import flow
from tests.test_prd320_w1_routes import Site

pytest_plugins = ("tests.helpers_prd320",)

APPROVE = "  - {id: approve, title: Approve it, approval: [%s]}\n"
MERGE = '  - {id: merge, title: Merge it, after: [%s], check: test.merge, with: {repo: "${repo}", number: "${pull}"}}\n'
RULE = "{standing_rule: small-fixes}"
FLOW = APPROVE % RULE + MERGE % "approve"
SHOP = {"repo": ["acme/shop"]}


def turn_on(world, by="admin", **more):
    given = {"name": "small-fixes", "check": "test.merge", "only_for": SHOP, "reason": "Small and safe",
             "ends_at": datetime.now(timezone.utc) + timedelta(days=30), **more}
    with world.sessions() as db:
        made = standing.turn_on(db, world.id, by=world.people[by], **given)
        db.commit()
        return made.id


def turn_off(world, rule, by="admin2"):
    with world.sessions() as db:
        standing.turn_off(db, world.id, rule, by=world.people[by])
        db.commit()


def test_a_rule_that_is_on_and_covers_the_change_lets_it_be_made(world):
    rule = turn_on(world)
    run = world.go(world.start(FLOW))
    assert run.state == "finished" and world.outside.calls[-1].acts_for == world.people["admin"]
    [kept] = world.step(run.id, "merge")["rests_on"]
    assert (kept["standing_rule"], kept["rule"], kept["by"], kept["only_for"]) == ("small-fixes", str(rule), world.people["admin"], SHOP)


@pytest.mark.parametrize("given, why", [
    (None, "It is not on"),
    ({"name": "other"}, "It is not on"),
    ({"only_for": {"repo": ["acme/bank"]}}, "It does not cover this: Merge pull request 12 in acme/shop"),
    ({"only_for": {"repo": ["acme/shop"], "number": [13]}}, "It does not cover this: Merge pull request 12 in acme/shop"),
    ({"check": "test.unmerge"}, "It does not cover this: Merge pull request 12 in acme/shop"),
])
def test_without_one_the_run_waits_and_says_why(world, given, why):
    if given is not None:
        turn_on(world, **given)
    run = world.go(world.start(FLOW))
    assert run.state == "running" and "do" not in world.outside.asked
    assert (run.waits[0]["why"], run.waits[0]["stuck"]) == (f"Waiting for the standing rule small-fixes. {why}", True)


def held_up(world):
    run_id = world.start(APPROVE % RULE + "  - {id: rest, title: Rest, after: [approve], wait: {for: 1h}}\n" + MERGE % "rest")
    world.go(run_id)
    assert world.steps(run_id)["approve"] == "done"
    world.later = timedelta(minutes=61)
    return run_id


def test_turning_it_off_stops_a_run_that_has_not_acted_yet(world):
    rule = turn_on(world)
    run_id = held_up(world)
    turn_off(world, rule)
    run = world.go(run_id)
    assert run.state == "running" and "do" not in world.outside.asked and "It is not on" in run.waits[0]["why"]
    turn_on(world)
    assert world.go(run_id).state == "finished"


def test_it_ends_on_its_day(world):
    turn_on(world, ends_at=datetime.now(timezone.utc) + timedelta(minutes=30))
    assert world.go(held_up(world)).state == "running" and "do" not in world.outside.asked


@pytest.mark.parametrize("role", ["editor", None])
def test_it_counts_only_while_whoever_turned_it_on_may_still_make_the_change(world, role):
    turn_on(world)
    run_id = held_up(world)
    world.role("admin", role)
    run = world.go(run_id)
    assert run.state == "running" and "may not make this change themselves any more" in run.waits[0]["why"]


@pytest.mark.parametrize("after, why", [
    ("people: [role:editor], does: 'Ship ${repo}', changes: true", "do is not one that it can cover"),
    ("people: [role:editor], does: Look at it", "no step after it changes something outside"),
])
def test_it_is_no_yes_for_what_a_person_does(world, after, why):
    with world.sessions() as db, pytest.raises(BadWorkflow, match=why):
        parse(flow(APPROVE % RULE + "  - {id: do, title: Ship it, after: [approve], %s}\n" % after), checks_here(db, world.id))


def test_one_change_that_it_does_not_cover_is_enough_to_wait(world):
    turn_on(world, only_for={"number": [12]})
    two = FLOW + '  - {id: more, title: Merge another, after: [merge], check: test.merge, with: {repo: "${repo}", number: 99}}\n'
    run = world.go(world.start(two))
    assert run.state == "running" and "Merge pull request 99" in run.waits[0]["why"] and "do" not in world.outside.asked


def test_a_rule_and_a_person_are_both_needed(world):
    turn_on(world)
    run_id = world.start(APPROVE % (RULE + ", {from: [role:editor]}") + MERGE % "approve")
    assert world.go(run_id).waits[0]["why"] == "Waiting for a yes from anyone who can edit"
    world.answer(run_id, "approve", "editor2")
    assert world.go(run_id).state == "finished" and world.outside.calls[-1].acts_for == world.people["admin"]


def test_whoever_turned_it_on_is_not_the_person_beside_it(world):
    turn_on(world)
    run_id = world.start(APPROVE % (RULE + ", {from: [role:admin]}") + MERGE % "approve")
    world.go(run_id)
    with pytest.raises(answers.NotYours, match="turned on a standing rule"):
        world.answer(run_id, "approve", "admin")
    world.answer(run_id, "approve", "admin2")
    assert world.go(run_id).state == "finished"


# --- turning one on ------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("given, why", [
    ({"check": "test.read"}, "not a check that changes something"),
    ({"check": "test.nothing"}, "not a check that changes something"),
    ({"only_for": {}}, "Say what it covers"),
    ({"only_for": {"branch": ["main"]}}, "takes no branch. It takes repo, number"),
    ({"only_for": {"repo": []}}, "needs 1 to 50 values"),
    ({"name": "Small fixes"}, "small letters"),
    ({"by": "editor"}, "Only someone who may make this change themselves"),
    ({"ends_at": datetime(2020, 1, 1, tzinfo=timezone.utc)}, "a day to come"),
    ({"ends_at": datetime.now(timezone.utc) + timedelta(days=400)}, "within a year"),
])
def test_what_cannot_be_a_rule_is_refused(world, given, why):
    with pytest.raises(standing.CannotTurnOn, match=why):
        turn_on(world, **given)


def test_a_value_of_the_wrong_kind_is_refused(world):
    with pytest.raises(WrongType, match="number"):
        turn_on(world, only_for={"number": ["twelve"]})


def test_a_name_is_held_only_while_its_rule_is_on(world):
    first = turn_on(world)
    with pytest.raises(standing.CannotTurnOn, match="is on already"):
        turn_on(world)
    turn_off(world, first)
    with pytest.raises(standing.NoRule):
        turn_off(world, first)
    second = turn_on(world)
    with world.sessions() as db:
        db.execute(text("UPDATE workflow_standing_rules SET ends_at = now() - interval '1 day' WHERE id = :id"), {"id": second})
        db.commit()
    third = turn_on(world)
    with world.sessions() as db:
        assert [(row["id"], row["on"]) for row in standing.listed(db, world.id)] == [(str(third), True), (str(second), False), (str(first), False)]


def test_the_list_says_what_each_covers_and_who_turned_it_on(world):
    turn_on(world)
    with world.sessions() as db:
        [row] = standing.listed(db, world.id)
        assert (row["covers"], row["turned_on_by"], row["reason"]) == ("Merge a pull request, if repo is acme/shop. It does not look at number", "Admin", "Small and safe")
        assert {one["name"] for one in standing.can_be_covered(db, world.id)} >= {"test.merge", "github.merge"}
        assert "test.read" not in {one["name"] for one in standing.can_be_covered(db, world.id)}


def test_a_rule_that_is_on_never_falls_off_the_list(world, monkeypatch):
    monkeypatch.setattr(standing, "OVER_SHOWN", 1)
    turn_on(world, name="the-old-one")
    for _ in range(3):
        turn_off(world, turn_on(world))
    with world.sessions() as db:
        assert [(row["name"], row["on"]) for row in standing.listed(db, world.id)] == [("the-old-one", True), ("small-fixes", False)]


def test_the_list_says_when_one_that_is_on_counts_for_nothing(world):
    turn_on(world)
    world.role("admin", "editor")
    with world.sessions() as db:
        assert standing.listed(db, world.id)[0]["counts_for_nothing"] == standing.GIVER_MAY_NOT


def test_auto_is_told_of_the_rules_that_are_on_and_what_to_say_when_it_names_no_workflow(world):
    turn_on(world)
    turn_off(world, turn_on(world, name="gone"))
    world.save(flow(APPROVE % RULE + MERGE % "approve"))
    with world.sessions() as db:
        assert "- `small-fixes`: says yes to: Merge a pull request, if repo is acme/shop." in guide(db, world.id) and "`gone`" not in guide(db, world.id)
        refused = asyncio.run(WORKFLOW_HANDLERS["platform_read_workflow"](db, world.id, {"part": "file"}))
    assert refused["error"].startswith("Say which workflow, by its id or its name, in workflow_id. The workflows here:")


def test_both_are_audited(world):
    turn_off(world, turn_on(world))
    with world.sessions() as db:
        rows = db.execute(text("SELECT action, details->>'reason' FROM audit_logs WHERE workspace_id = :ws AND action LIKE 'workflow_rule%' ORDER BY id"),
                          {"ws": world.id}).all()
    assert [tuple(row) for row in rows] == [("workflow_rule:turned_on", "Small and safe"), ("workflow_rule:turned_off", "Small and safe")]


def test_another_workspace_has_none_of_it(world):
    rule = turn_on(world)
    with world.sessions() as db:
        assert standing.listed(db, uuid.uuid4()) == []
        with pytest.raises(standing.NoRule):
            standing.turn_off(db, uuid.uuid4(), rule, by=world.people["admin"])


# --- the file ----------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("line, why", [("{standing_rule: Small Fixes}", "small letters"), ("{standing_rule: small-fixes, count: 2}", "no field called count")])
def test_a_line_that_is_not_the_name_of_one_is_refused(world, line, why):
    with world.sessions() as db, pytest.raises(BadWorkflow, match=why):
        parse(flow(APPROVE % line + MERGE % "approve"), checks_here(db, world.id))


def test_a_rule_in_place_of_a_person_asks_for_less(world):
    with world.sessions() as db:
        here = checks_here(db, world.id)
        old, new = (parse(flow(APPROVE % one + MERGE % "approve"), here).body for one in ("{from: [role:admin]}", RULE))
        assert compare(old, new, here)["warnings"] == ["“Merge it” no longer needs an owner or admin, other than the person who started the run, to say yes"]
        assert compare(new, old, here)["warnings"] == ["“Merge it” no longer needs the standing rule small-fixes to be on"]


# --- the routes ----------------------------------------------------------------------------------------------------------------------------------

def test_only_an_admin_turns_one_on_or_off(world):
    site = Site(world)
    given = {"name": "small-fixes", "check": "test.merge", "only_for": SHOP, "reason": "Small", "ends_at": "2099-01-01T00:00:00Z"}
    site.be("editor")("POST", "workflow-rules", 403, **given)
    assert "within a year" in site.be("admin").says("POST", "workflow-rules", 422, **given)
    given["ends_at"] = (datetime.now(timezone.utc) + timedelta(days=9)).isoformat()
    made = site("POST", "workflow-rules", 201, **given)
    site.be("admin", lane="api_key")("POST", f"workflow-rules/{made['id']}/turn-off", 403)
    listed = site.be("editor")("GET", "workflow-rules")
    assert ([(one["name"], one["on"]) for one in listed["rules"]], listed["may"]) == ([("small-fixes", True)], False)
    site("POST", f"workflow-rules/{made['id']}/turn-off", 403)
    assert site.be("admin")("GET", "workflow-rules")["may"]
    site("POST", f"workflow-rules/{made['id']}/turn-off")
    site("POST", f"workflow-rules/{made['id']}/turn-off", 404)
