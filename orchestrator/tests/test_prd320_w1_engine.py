"""PRD-320 US-103: a run starts, moves, branches, waits, and ends, and what it did is still there afterwards."""
from __future__ import annotations

import threading
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import text

from core.models.approval_grants import GrantStatus
from core.models.orchestration import OrchestrationRun
from core.models.orchestration_enums import TaskState
from services.coordinator_service import CoordinatorService
from services.workflow_engine import control, start
from services.workflow_engine.checks.base import CheckFailed

pytest_plugins = ("tests.helpers_prd320",)

TESTS = """  - id: tests
    title: Wait for its tests
    check: test.read
    with: {repo: "${repo}", number: "${pull}"}
"""
REVIEW = """  - id: review
    title: Review the change
    agent: Reviewer
    does: Review pull request ${pull} in ${repo}.
    gives: {risk: {one_of: [low, high]}, findings: text}
"""
APPROVE = """  - id: approve
    title: Approve the change
    {after}
    approval:
      - from: [role:admin]
"""
MERGE = """  - id: merge
    title: Merge it
    after: [approve]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
PATH = TESTS + APPROVE.replace("{after}", "after: [tests]") + MERGE
WAIT = "  - {id: rest, title: Rest, wait: {for: 2h}}\n"


def test_a_run_goes_through_its_steps_and_is_finished(world):
    run = world.start(PATH)
    assert world.go(run).state == "running"
    assert world.steps(run) == {"tests": "done", "approve": "waiting"}
    world.answer(run, "approve", "admin")
    done = world.go(run)
    assert (done.state, done.outcome) == ("finished", "Finished") and done.ended_at is not None
    assert world.outside.asked == ["read", "already", "do"]
    assert world.mission(run).state == "completed"
    # What each step did, and who approved it, is on the run's own row.
    assert world.step(run, "merge")["gave"] == {"commit": "abc"}
    assert world.step(run, "merge")["acts_for"] == world.people["admin"]
    assert [one["by"] for one in world.step(run, "approve")["approvals"]] == [world.people["admin"]]


def test_the_record_stays_when_the_mission_is_deleted(world):
    run = world.start(WAIT)
    world.go(run)
    world.later = timedelta(hours=3)
    world.go(run)
    with world.sessions() as db:
        db.query(OrchestrationRun).filter(OrchestrationRun.id == world.run(run).mission_id).delete()
        db.commit()
    kept = world.run(run)
    assert kept.mission_id is None and kept.state == "finished" and kept.record["steps"]["rest"]["state"] == "done"


def test_a_step_whose_rule_does_not_hold_is_off_and_so_is_what_only_follows_it(world):
    run = world.start(TESTS + """  - id: mend
    title: Mend it
    after: [tests]
    when: {fact: tests.tests, in: [failed]}
    people: [role:editor]
    does: Mend it.
  - {id: rest, title: Rest, after: [mend], wait: {for: 1s}}
  - {id: last, title: Last, after: [tests, rest], wait: {for: 1s}}
""")
    world.go(run)
    assert world.steps(run) == {"tests": "done", "mend": "off", "rest": "off", "last": "waiting"}
    assert world.step(run, "mend")["why"] == "tests: passed"


def test_a_wait_ends_when_its_time_has_come_and_not_before(world):
    run = world.start(WAIT)
    waiting = world.go(run)
    assert waiting.state == "running" and waiting.waits[0]["title"] == "Rest"
    assert waiting.look_again_at is not None
    world.later = timedelta(hours=1, minutes=59)
    assert world.go(run).state == "running"
    world.later = timedelta(hours=2, minutes=1)
    assert world.go(run).state == "finished"


def test_a_wait_that_is_already_too_late_ends_the_run(world):
    run = world.start('  - {id: window, title: The window, wait: {until: "2020-01-01T00:00:00Z", no_later_than: "2020-01-02T00:00:00Z"}}\n')
    assert world.go(run).state == "failed"
    assert "too late" in world.run(run).outcome


def test_two_workers_at_once_make_a_call_once(world):
    run = world.start(TESTS)
    found, together = [], threading.Barrier(2)

    def look():
        together.wait()
        found.extend(world.look(run).claims)

    workers = [threading.Thread(target=look) for _ in range(2)]
    [one.start() for one in workers]
    [one.join() for one in workers]
    assert len(found) == 1
    assert world.look(run).claims == []  # and it is not claimed again while it is being made


# --- agents ---------------------------------------------------------------------------------------------------------------

def test_an_agents_step_becomes_a_mission_step_only_when_its_turn_comes(world):
    run = world.start(TESTS + REVIEW.replace("    agent:", "    after: [tests]\n    agent:"))
    claims = world.look(run).claims
    assert world.tasks(run) == []
    world.make(claims[0])
    task, = world.tasks(run)
    assert (task.state, task.title) == ("queued", "Review the change")
    assert task.input_context["pinned_agent_id"] == world.reviewer
    assert "Review pull request 12 in acme/shop." in task.description and "risk" in task.description


def test_an_agents_answer_is_read_and_typed(world):
    run = world.start(REVIEW + """  - id: look
    title: Look again
    after: [review]
    when: {fact: review.risk, in: [high]}
    people: [role:editor]
    does: "Look at: ${review.findings}"
""")
    world.go(run)
    world.agent_ends(run, 'I looked at {this}.\n```json\n{"risk": "high", "findings": "It drops a table"}\n```')
    world.go(run)
    assert world.step(run, "review")["gave"] == {"risk": "high", "findings": "It drops a table"}
    assert world.cards(run, "look")[0].details["does"] == "Look at: It drops a table"


def test_an_answer_that_does_not_fit_is_asked_for_again_and_then_fails(world):
    run = world.start(REVIEW)
    for turn in range(3):
        world.go(run)
        world.agent_ends(run, '{"risk": "medium", "findings": "x"}')
        assert len(world.tasks(run)) == turn + 1
    assert world.go(run).state == "failed"
    assert "risk" in world.tasks(run)[-1].description.split("could not be used")[1]
    assert "Reviewer was asked 3 times for risk and findings, and did not give it in the form that was asked" in world.run(run).outcome


def test_an_agents_step_that_fails_ends_the_run_and_its_mission(world):
    run = world.start(REVIEW + "  - {id: rest, title: Rest, wait: {for: 1d}}\n")
    world.go(run)
    world.agent_ends(run, "The model did not answer", state=TaskState.FAILED)
    ended = world.go(run)
    assert (ended.state, ended.outcome) == ("failed", "Review the change: The model did not answer")
    assert world.steps(run) == {"review": "failed", "rest": "stopped"} and world.mission(run).state == "failed"


def test_a_step_whose_agent_was_switched_off_waits_and_says_so(world):
    run = world.start(REVIEW)
    from core.models.core import Agent
    with world.sessions() as db:
        db.query(Agent).filter(Agent.id == world.reviewer).update({"status": "inactive"})
        db.commit()
    waiting = world.go(run)
    assert waiting.waits[0]["why"] == "The agent Reviewer is not here, or is switched off" and waiting.waits[0]["stuck"]
    with world.sessions() as db:
        db.query(Agent).filter(Agent.id == world.reviewer).update({"status": "active"})
        db.commit()
    world.go(run)
    assert world.steps(run) == {"review": "working"}
    with world.sessions() as db:  # and again, when it already has the step
        db.get(Agent, world.reviewer).status = "inactive"
        db.commit()
    assert world.go(run).waits[0]["stuck"]
    with world.sessions() as db:
        db.get(Agent, world.reviewer).status = "active"
        db.commit()
    assert world.go(run).waits == [] and world.steps(run) == {"review": "working"}


@pytest.mark.parametrize("change, says", [
    ({"name": "Someone else"}, "no active agent called Reviewer"),
    ({"configuration": {"runtime": "cli"}}, "Claude Code session"),
])
def test_a_run_does_not_start_without_an_agent_that_can_take_the_step(world, change, says):
    from core.models.core import Agent
    with world.sessions() as db:
        db.query(Agent).filter(Agent.id == world.reviewer).update(change)
        db.commit()
    with pytest.raises(start.CannotStart, match=says):
        world.start(REVIEW)


@pytest.mark.parametrize("facts, says", [
    ({"repo": "acme/shop"}, "missing: pull"), ({"repo": "a", "pull": "twelve"}, "pull"), ({"repo": "a", "pull": 1, "x": 2}, "no x"),
])
def test_a_run_does_not_start_with_the_wrong_facts(world, facts, says):
    with pytest.raises(start.CannotStart, match=says):
        world.start(WAIT, facts=facts)


# --- pause, resume, stop -----------------------------------------------------------------------------------------------------

def test_a_paused_run_with_its_approval_given_calls_nothing(world):
    run = world.start(PATH)
    world.go(run)
    world.control("pause", run)
    world.answer(run, "approve", "admin")
    assert world.go(run).state == "paused" and world.outside.asked == ["read"]
    world.control("resume", run)
    assert world.go(run).state == "finished"


def test_a_call_that_was_being_made_when_the_run_was_paused_is_recorded(world):
    run = world.start(TESTS + "  - {id: rest, title: Rest, after: [tests], wait: {for: 1d}}\n")
    claim, = world.look(run).claims
    world.control("pause", run)
    world.make(claim)
    assert world.steps(run) == {"tests": "done"}


def test_pause_and_resume_from_the_missions_side_are_followed(world):
    run = world.start(PATH)
    world.go(run)
    with world.sessions() as db:
        CoordinatorService().pause_mission(db, world.run(run).mission_id, "someone")
        db.commit()
    assert world.go(run).state == "paused"


def test_a_stop_closes_the_cards_and_the_mission_and_starts_nothing(world):
    run = world.start(PATH)
    world.go(run)
    card = world.cards(run, "approve")[0]
    world.control("stop", run, "admin")
    ended = world.run(run)
    assert (ended.state, ended.outcome) == ("stopped", "Stopped by Admin")
    assert world.cards(run, "approve", open_only=False)[0].status == GrantStatus.EXPIRED.value and card.status == "pending"
    assert world.mission(run).state == "cancelled" and world.steps(run)["approve"] == "stopped"
    assert world.look(run).claims == []
    with pytest.raises(control.CannotNow):
        world.control("resume", run)


def test_a_change_that_was_being_made_when_the_run_was_stopped_is_recorded(world):
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin")
    claim, = world.look(run).claims
    world.control("stop", run)
    world.make(claim)
    assert world.steps(run)["merge"] == "done" and world.run(run).state == "stopped"


def test_a_cancelled_mission_ends_its_run(world):
    run = world.start(PATH)
    world.go(run)
    with world.sessions() as db:
        CoordinatorService().cancel_mission(db, world.run(run).mission_id, "someone")
        db.commit()
    assert (world.go(run).state, world.run(run).outcome) == ("stopped", "Stopped")


def test_at_the_spending_limit_nothing_starts(world, monkeypatch):
    from services.workflow_engine import move
    monkeypatch.setattr(move, "limit_reached", lambda _db, _ws: "This workspace is at its limit.")
    run = world.start(TESTS)
    assert world.go(run).state == "paused" and world.outside.asked == []
    assert world.mission(run).stop_reason == "spending_limit"
    monkeypatch.setattr(move, "limit_reached", lambda _db, _ws: None)
    with world.sessions() as db:  # the limit was raised, and the Missions side let it go
        db.execute(text("UPDATE orchestration_runs SET state = 'running' WHERE id = :id"), {"id": world.run(run).mission_id})
        db.commit()
    assert world.go(run).state != "paused"
    with world.sessions() as db:
        assert [row.action for row in db.execute(text(
            "SELECT action FROM audit_logs WHERE workspace_id = :ws AND action IN ('workflow_run:paused', 'workflow_run:resumed') ORDER BY id"),
            {"ws": world.id})] == ["workflow_run:paused", "workflow_run:resumed"]


def test_another_workspace_cannot_see_or_move_a_run(world):
    run = world.start(WAIT)
    with world.sessions() as db, pytest.raises(control.NoRun):
        control.stop(db, uuid.uuid4(), run, world.people["owner"])


def test_the_version_is_fixed_when_the_run_starts(world):
    from core.models.workflow_definitions import WorkflowVersion
    from services.workflow_engine import store
    run = world.start(PATH)
    with world.sessions() as db:
        row = world.run(run)
        old = db.get(WorkflowVersion, (row.definition_id, 1))
        store.save(db, world.id, row.definition_id, old.source.replace("role:admin", "role:viewer"), saved_by=world.people["editor"],
                   based_on=1)
        db.commit()
    world.go(run)
    assert world.run(run).version == 1 and world.cards(run, "approve")[0].details["from"] == ["role:admin"]




def test_the_outcome_names_what_was_skipped_and_what_failed(world):
    world.outside.answers = [CheckFailed("There is no pull request 12")]
    run = world.start(TESTS + """    may_fail: true
  - {id: rest, title: Rest, after: [tests], when: {fact: tests.failed, in: [false]}, wait: {for: 1s}}
""")
    ended = world.go(run)
    assert ended.state == "finished" and ended.outcome.startswith("Finished. Failed: ") and ended.outcome.endswith("Skipped: Rest")


def test_the_outcome_names_what_was_done_because_of_a_rule(world):
    run = world.start(TESTS + """  - {id: rest, title: Say so, after: [tests], when: {fact: tests.tests, in: [passed]}, wait: {for: 1s}}
""")
    world.go(run)
    world.later = timedelta(seconds=5)
    assert world.go(run).outcome == "Finished. Done because of a rule: Say so"


def test_a_pause_from_the_missions_side_says_why_and_is_on_the_record(world):
    run = world.start(WAIT)
    world.go(run)
    with world.sessions() as db:
        CoordinatorService().pause_mission(db, world.run(run).mission_id, "1")
        db.get(OrchestrationRun, world.run(run).mission_id).stop_detail = "Over the budget"
        db.commit()
    assert world.go(run).record["paused_because"] == "Over the budget"
    with world.sessions() as db:
        assert db.execute(text("SELECT count(*) FROM audit_logs WHERE workspace_id = :ws AND action = 'workflow_run:paused'"),
                          {"ws": world.id}).scalar() == 1
    world.control("resume", run)
    assert "paused_because" not in world.run(run).record
