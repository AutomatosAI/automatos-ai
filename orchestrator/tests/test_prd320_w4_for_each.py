"""PRD-320 US-401: a step that is done once for each thing in a list, some at a time."""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from unittest import mock

import pytest

from core.models.orchestration_enums import TaskState
from services.workflow_engine import reads, views
from services.workflow_engine.checks import CATALOGUE, catalogue
from services.workflow_engine.checks.base import CheckFailed, NoAnswer
from services.workflow_engine.compare import compare
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.picture import draw
from tests.helpers_prd320 import PASSED, flow

pytest_plugins = ("tests.helpers_prd320",)

FACTS = {"repo": "acme/shop", "pull": 12, "pulls": [1, 2, 3], "names": ["${about}"]}
KINDS = "facts: {repo: text, pull: number, pulls: {list_of: number}, names: {list_of: text}}"
LOOK = '  - {id: look, title: Look, for_each: "${pulls}", check: test.read, with: {repo: "${repo}", number: "${item}"}%s}\n'
TELL = '  - {id: say, title: Say it, after: [look], tell: [role:editor], says: "%s"}\n'
READ = '  - {id: read, title: Read, for_each: [north, south], agent: Reviewer, does: "Look at the ${item} region"%s}\n'


def of(steps):
    return flow(steps).replace("facts: {repo: text, pull: number}", KINDS)


@pytest.fixture
def go(world, monkeypatch):
    """Start a run of these steps with a list of pull requests, and go as far as it can."""
    from tests import helpers_prd320

    monkeypatch.setattr(helpers_prd320, "flow", lambda steps, **more: flow(steps, **more).replace("facts: {repo: text, pull: number}", KINDS))

    def start(steps, pulls=(1, 2, 3)):
        return world.go(world.start(steps, facts={**FACTS, "pulls": list(pulls)}))
    return start


def one_fails(bad, why="It is not there"):
    def answer(call):
        if call.inputs["number"] == bad:
            raise CheckFailed(why)
        return {"tests": "passed", "commit": f"c{call.inputs['number']}"}
    return answer


def test_each_is_done_and_the_next_step_has_all_the_answers(world, go, notices):
    world.outside.answers = [one_fails(None)] * 3
    run = go(LOOK % "" + TELL % "${look.answers}")
    gave = world.step(run.id, "look")["gave"]
    assert run.state == "finished" and (gave["done"], gave["not-done"], gave["failed"]) == (3, 0, False)
    assert gave["answers"] == [{"item": n, "tests": "passed", "commit": f"c{n}"} for n in (1, 2, 3)]


def test_two_hundred_of_which_one_fails_says_which(world, go):
    world.outside.answers = [one_fails(117)] * 200
    run = go(LOOK % ", at_once: 20", range(1, 201))
    assert run.state == "failed" and run.outcome == "Look: 1 of 200 failed: 117 (It is not there)"
    assert len(world.outside.calls) == 200 or world.outside.asked.count("read") == 200
    with world.sessions() as db:
        items = views.run(db, world.id, run.id, reader=None)["steps"]["look"]["items"]
    assert (items["of"], items["done"], items["failed"], items["rows"][0]) == (200, 199, 1, {"item": "117", "state": "failed", "why": "It is not there", "found": []})


def test_the_run_goes_on_with_the_others_when_the_file_says_so(world, go):
    world.outside.answers = [one_fails(2)] * 3
    run = go(LOOK % ", may_fail: true" + TELL % "${look.not-done} failed. ${look.error}")
    gave = world.step(run.id, "look")["gave"]
    assert run.state == "finished" and gave["failed"] and [one["item"] for one in gave["answers"]] == [1, 3]


def test_no_more_than_so_many_at_once(world, go, monkeypatch):
    world.outside.answers = [one_fails(None)] * 9
    run_id = world.start(LOOK % ", at_once: 2", facts={**FACTS, "pulls": list(range(9))})
    claims = world.look(run_id).claims
    assert [claim.call.step for claim in claims] == ["look.0", "look.1"] and world.look(run_id).claims == []
    assert [claim.call.step for claim in world.make(claims[0]).claims] == ["look.2"]
    assert world.run(run_id).record["steps"]["look"]["why"] == "1 of 9 finished"


def test_one_that_gets_no_answer_is_tried_again_and_the_others_go_on(world, go):
    def answer(call):
        if call.inputs["number"] == 2 and world.outside.asked.count("read") < 4:
            raise NoAnswer("Too busy")
        return PASSED
    world.outside.answers = [answer] * 4
    run = go(LOOK % "")
    assert run.waits[0]["why"] == "2 of 3 finished. Too busy. Trying again" and run.waits[0]["step"] == "look"
    world.later = timedelta(minutes=2)
    assert world.go(run.id).state == "finished"


def test_an_empty_list_is_done_at_once_and_a_huge_one_is_refused(world, go):
    assert go(LOOK % "", ()).state == "finished"
    assert "one step takes at most 500" in go(LOOK % "", range(501)).outcome


def test_an_agent_works_on_each(world, go):
    run_id = go(READ % ", gives: {risk: {one_of: [low, high]}}").id
    tasks = world.tasks(run_id)
    assert [task.description.split("\n")[0] for task in tasks] == ["Look at the north region", "Look at the south region"]
    assert [task.title for task in tasks] == ["Read: north", "Read: south"]
    from core.models.orchestration import OrchestrationTask
    from core.models.orchestration_enums import ActorType
    from services.orchestration_state import transition_task
    with world.sessions() as db:
        for task, risk in zip(tasks, ("low", "high")):
            mine = db.get(OrchestrationTask, task.id)
            mine.output = '{"risk": "%s"}' % risk
            for each in ("ASSIGNED", "RUNNING", "COMPLETED", "VERIFYING", "VERIFIED"):
                transition_task(db, mine, TaskState[each], ActorType.COORDINATOR, "test")
        db.commit()
    run = world.go(run_id)
    assert run.state == "finished"
    assert world.step(run_id, "read")["gave"]["answers"] == [{"item": "north", "risk": "low"}, {"item": "south", "risk": "high"}]


def test_a_stop_ends_each_of_them(world, go):
    run_id = go(READ % "").id
    world.control("stop", run_id)
    assert set(world.steps(run_id).values()) == {"stopped"}


def test_an_item_with_a_reference_in_it_is_only_text(world, go):
    """Text that somebody typed is never read as a part of the file."""
    run_id = go(READ.replace("[north, south]", '"${names}"') % "").id
    assert world.tasks(run_id)[0].description == "Look at the ${about} region"


@pytest.mark.parametrize("steps, why", [
    (LOOK.replace("${pulls}", "${repo}") % "", "for_each needs a list, and ${repo} is text"),
    (LOOK.replace("${pulls}", "all of them") % "", "for_each is a list that the run knows"),
    (LOOK % ", at_once: 0", "at_once is a number from 1 to 20"),
    ('  - {id: look, title: Look, check: test.read, with: {repo: "${repo}", number: "${item}"}}\n', "only a step with for_each has one"),
    ('  - {id: look, title: Look, check: test.read, at_once: 2, with: {repo: "${repo}", number: 1}}\n', "at_once goes with for_each"),
    (LOOK.replace("test.read", "test.merge") % ", without_approval: true", "cannot be done for_each"),
    (LOOK.replace('"${item}"', '"${item.number}"') % "", "there is no number in number"),
    ("  - {id: rest, title: Rest, for_each: [a], wait: {for: 1h}}\n", "has no field called for_each"),
    (READ.replace("[north, south]", "[north, 3]") % "", "should be text"),
    (LOOK % ', when: {fact: item, over: 1}', "when cannot use item"),
])
def test_what_could_never_work_is_refused(world, steps, why):
    with pytest.raises(BadWorkflow, match=why.replace("$", r"\$").replace("{", r"\{")):
        parse(of(steps), CATALOGUE)


def test_the_picture_says_so_and_a_shorter_list_is_warned_about(world):
    gate = LOOK % ', expect: {fact: tests, in: [passed]}' + TELL % "All good"
    body = parse(of(gate), CATALOGUE).body
    [look, _] = draw(body, CATALOGUE)["cards"]
    said = ["".join(part.get("text") or f"<{part['fact']}>" for part in line["parts"]) for line in look["lines"]]
    assert "Done once for each of <pulls>, at most 5 at a time" in said and any("If any fails" in line for line in said)
    assert "Look at pull request <each one> in <repo>" in said
    fewer = parse(of(gate.replace('"${pulls}"', "[1]")), CATALOGUE).body
    assert compare(body, fewer, CATALOGUE)["warnings"] == ["“Look” looks at something else than before"]


# --- a rule over all the answers, and then a change (US-305) --------------------------------------------------------------------------

RULED = (LOOK % "" + '  - {id: approve, title: Approve it, after: [look], when: {fact: look.done, over: 0}, approval: [{from: [role:admin]}]}\n'
         + '  - id: merge\n    title: Merge it\n    after: [approve]\n    check: test.merge\n    with: {repo: "${repo}", number: "${pull}"}\n')


@pytest.fixture
def asks_again(world, monkeypatch):
    """The stand-in's check is one that can be asked again, as GitHub's own is."""
    monkeypatch.setitem(catalogue._CHECKS, "test.read", replace(CATALOGUE["test.read"], looks=True))


def test_each_of_them_is_read_again_before_a_change_that_a_rule_over_them_led_to(world, go, asks_again):
    world.outside.answers = [one_fails(None)]
    run = go(RULED)
    world.outside.calls.clear()
    world.answer(run.id, "approve", "admin")
    run = world.go(run.id)
    assert run.state == "finished" and world.outside.there
    read = [call.inputs["number"] for call in world.outside.calls if call.inputs["number"] != 12]
    assert sorted(read) == [1, 2, 3]


def test_one_that_is_gone_by_then_stops_the_change_and_is_named(world, go, asks_again):
    world.outside.answers = [one_fails(None)]
    run = go(RULED)
    world.answer(run.id, "approve", "admin")
    world.outside.answers = [one_fails(2)]
    run = world.go(run.id)
    assert run.state == "failed" and not world.outside.there
    assert "Look could not be read again. 2: It is not there" in run.outcome


def test_one_that_does_not_answer_holds_up_the_change_and_a_new_round_reads_all(world, go, asks_again):
    world.outside.answers = [one_fails(None)]
    run = go(RULED)
    world.answer(run.id, "approve", "admin")
    busy = {"yes": True}

    def answer(call):
        if call.inputs["number"] == 3 and busy["yes"]:
            raise NoAnswer("Too busy")
        return one_fails(None)(call)
    world.outside.answers = [answer]
    assert world.go(run.id).state == "running" and not world.outside.there
    assert "3: Too busy" in world.step(run.id, "merge")["why"]
    busy["yes"] = False
    world.later += timedelta(minutes=6)
    assert world.go(run.id).state == "finished" and world.outside.there


def test_a_long_list_is_read_again_some_at_a_time(world, go, asks_again):
    world.outside.answers = [one_fails(None)]
    run = go(RULED, range(1, 61))
    world.answer(run.id, "approve", "admin")
    claims = list(world.look(run.id).claims)
    assert len(claims) == 20
    assert len(world.make(claims.pop(0)).claims) == 1  # the next one begins when one is back


def test_whoever_answers_next_reads_what_each_of_them_said(world, go):
    world.outside.answers = [one_fails(2)]
    steps = LOOK % ", may_fail: true" + '  - {id: approve, title: Approve it, after: [look], approval: [{from: [role:admin]}]}\n'
    run = go(steps)
    with world.sessions() as db:
        shown = views.run(db, world.id, run.id, world.people["admin"])
    [card] = shown["cards"]
    [before] = card["found"]
    assert before["step"] == "Look"
    assert before["found"] == [{"label": "1", "value": "tests: passed, commit: c1"}, {"label": "2", "value": "It is not there"},
                               {"label": "3", "value": "tests: passed, commit: c3"}]
    rows = shown["steps"]["look"]["items"]["rows"]
    assert rows[1]["found"] == [{"label": "tests", "value": "passed"}, {"label": "commit", "value": "c1"}] and rows[0]["found"] == []


def test_an_empty_list_holds_up_no_change(world, go, asks_again):
    run = go(RULED + "  - {id: rest, title: Rest, wait: {for: 1h}}\n", ())
    assert world.steps(run.id)["approve"] == "off"  # nothing to approve
    none = (LOOK % "" + '  - {id: approve, title: Approve it, after: [look], when: {fact: look.done, under: 1}, approval: [{from: [role:admin]}]}\n'
            + RULED[RULED.index("  - id: merge"):])
    run = go(none, ())
    with world.sessions() as db:
        [card] = views.run(db, world.id, run.id, world.people["admin"])["cards"]
    assert card["found"][0]["found"] == [{"label": "done for", "value": "nothing, because the list was empty"}]
    world.answer(run.id, "approve", "admin")
    assert world.go(run.id).state == "finished" and world.outside.there


def test_a_reading_that_was_interrupted_is_not_ended_with_old_answers(world, go, asks_again):
    world.outside.answers = [one_fails(None)]
    run = go(RULED, range(1, 31))
    world.answer(run.id, "approve", "admin")
    for claim in list(world.look(run.id).claims)[:15]:
        world.make(claim)  # then the server is gone for two days, and one of these is not there any more
    world.later += timedelta(days=2)
    world.outside.answers = [one_fails(3)]
    run = world.go(run.id)
    assert run.state == "failed" and "3: It is not there" in run.outcome and not world.outside.there


def test_only_the_one_that_gave_no_answer_is_asked_again_soon(world, go, asks_again):
    world.outside.answers = [one_fails(None)]
    run = go(RULED, range(1, 101))
    world.answer(run.id, "approve", "admin")

    def answer(call):
        if call.inputs["number"] == 50:
            raise NoAnswer("Too busy")
        return one_fails(None)(call)
    world.outside.answers = [answer]
    world.go(run.id)
    world.outside.calls.clear()
    world.later += timedelta(seconds=90)
    world.outside.answers = [one_fails(None)]
    assert world.go(run.id).state == "finished"
    assert [call.inputs["number"] for call in world.outside.calls if call.inputs["number"] != 12] == [50]


def test_an_answer_of_a_long_list_is_never_older_than_a_minute_for_every_twenty(monkeypatch):
    asked = []
    monkeypatch.setattr(reads, "_young", lambda moving, part, seconds: asked.append(seconds) or mock.Mock(says_nothing=False))
    for many, seconds in ((3, 60), (3, 300), (100, 300), (500, 60), (500, 300)):
        reads.fresh_list(mock.Mock(looks=[]), range(many), seconds)
    assert sorted(set(asked)) == [60, 300, 25 * 60] and asked[-1] == 25 * 60
