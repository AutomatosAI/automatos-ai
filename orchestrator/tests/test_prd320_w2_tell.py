"""PRD-320 US-207: a step that sends a message, once, and does not wait."""
from __future__ import annotations

import json

import pytest

from services.workflow_engine import tell, views
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.edit import editable
from services.workflow_engine.picture import draw
from tests.helpers_prd320 import flow

pytest_plugins = ("tests.helpers_prd320",)

STEPS = """  - {id: review, title: Review it, agent: Reviewer, does: Look, gives: {risk: text}}
  - {id: say, title: Say it, after: [review], tell: [role:admin], says: "Risk of ${about}: ${review.risk}"}
  - {id: rest, title: Rest, after: [say], wait: {for: 1h}}
"""


def test_it_tells_each_of_them_once_and_the_run_goes_on(world, notices):
    run_id = world.start(STEPS)
    world.go(run_id)
    world.agent_ends(run_id, '{"risk": "low"}')
    world.go(run_id)
    said = "Risk of acme/shop#12: low"
    assert notices(run_id) == [("admin", said), ("admin2", said), ("owner", said)]
    assert world.steps(run_id) == {"review": "done", "say": "done", "rest": "waiting"} and world.step(run_id, "say")["gave"] == {"told": 3}
    for _ in range(3):
        world.go(run_id)
    assert len(notices(run_id)) == 3


def test_a_crash_before_the_save_sends_nothing_and_the_next_look_sends_it_once(world, notices, monkeypatch):
    run_id = world.start('  - {id: say, title: Say it, tell: [role:owner], says: Hello}\n  - {id: rest, title: Rest, after: [say], wait: {for: 1h}}\n')
    done = tell.Moving.done

    def breaks(moving, step_id, *given, **more):
        done(moving, step_id, *given, **more)
        raise RuntimeError("the worker died")
    with monkeypatch.context() as patch:
        patch.setattr(tell.Moving, "done", breaks)
        with pytest.raises(RuntimeError):
            world.look(run_id)
    assert notices(run_id) == [] and world.steps(run_id) == {}
    world.go(run_id)
    assert notices(run_id) == [("owner", "Hello")]


def test_one_person_is_named_once_and_nobody_else_is_told(world, notices):
    everyone = f'[role:owner, "person:{world.email("owner")}", "person:{world.email("viewer")}", "person:{world.email("stranger")}"]'
    run_id = world.start(f"  - {{id: say, title: Say it, tell: {everyone}, says: Hello}}\n")
    assert world.go(run_id).state == "finished"
    assert [name for name, _ in notices(run_id)] == ["owner", "viewer"]


def test_a_message_that_reaches_nobody_says_so(world, notices):
    for who, told in ((["person:gone@example.com"], "nobody"), (["role:owner", "person:gone@example.com"], 1)):
        run_id = world.start(f"  - {{id: say, title: Say it, tell: {json.dumps(who)}, says: Hello}}\n")
        assert world.go(run_id).state == "finished"
        with world.sessions() as db:
            found = views.run(db, world.id, run_id, None)["steps"]["say"]["found"]
        assert [one["value"] for one in found] == [told, "gone@example.com"]


def test_a_skipped_message_is_not_sent(world, notices):
    run_id = world.start('  - {id: say, title: Say it, when: {fact: pull, over: 99}, tell: [role:owner], says: Hello}\n')
    assert world.go(run_id).state == "finished" and notices(run_id) == []


def test_the_picture_says_who_and_what_and_that_nobody_waits():
    body = parse(flow(STEPS), CATALOGUE).body
    card = draw(body, CATALOGUE)["cards"][1]
    assert card["kind"] == "tell"
    assert ["".join(part.get("text") or f"[{part['fact']}]" for part in line["parts"]) for line in card["lines"]] == [
        "Tells all owners and admins", "Risk of [what this run is about]: [risk]", "A message in the app. The run does not wait for anyone to read it"]
    assert [one["label"] for one in editable(body)["say"]] == ["Title", "Who is told"]


@pytest.mark.parametrize("wrong, says", [
    ("tell: [role:admin]", "needs says|says"), ("tell: [], says: Hello", "is a list"), ("tell: [role:boss], says: Hello", "boss"),
    ("tell: [role:admin], says: Hello, count: 2", "count"),
])
def test_a_wrong_message_is_refused(wrong, says):
    with pytest.raises(BadWorkflow, match=says):
        parse(flow(f"  - {{id: say, title: Say it, {wrong}}}\n"), CATALOGUE)
