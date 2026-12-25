"""PRD-320 US-103 and US-104: the engine's own tick, what the Missions tick leaves to it, and who is told."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from core.models.approval_grants import GrantStatus
from core.models.core import Agent, BoardTask
from core.models.orchestration import OrchestrationRun
from core.models.orchestration_enums import TaskState
from core.models.workflow_definitions import WorkflowRun
from core.services.notification_dispatcher import VALID_EVENT_TYPES
from services.mission_view import mission_dict
from services.needs_you import Answers, needs_you
from services.proactive.display_state import needs_you_with_status, ticket_status
from services.push.payload import PUSH_EVENT_TYPES
from services.workflow_engine import answers, control, move, notices, start, views
from services.workflow_engine.clock import WorkflowClock, runs_to_look_at
from services.workflow_engine.mission_side import has_agent_work, with_their_own_agent
from tests.helpers_prd320 import FACTS, PASSED
from tests.test_prd320_w1_approvals import PATH, approve
from tests.test_prd320_w1_engine import REVIEW, TESTS, WAIT

A_SESSION = {"runtime": "cli"}
pytest_plugins = ("tests.helpers_prd320",)


@pytest.fixture
def told(monkeypatch):
    """Everyone who was told, and of what."""
    found = []

    class Dispatcher:
        def __init__(self, db, workspace_id):
            pass

        async def dispatch(self, *, user_id, event_type, **notice):
            assert event_type in VALID_EVENT_TYPES  # the real one drops any other
            found.append((user_id, event_type))
    monkeypatch.setattr(notices, "NotificationDispatcher", Dispatcher)
    return found


def test_a_slow_agent_and_a_check_that_never_answers_hold_up_nobody(world, told, monkeypatch):
    """One run has its agent at work and one has a call that hangs. A third moves within two ticks at each step."""
    async def forever(_call):
        await asyncio.sleep(3600)
        return PASSED

    slow, hangs = world.start(REVIEW), world.start(TESTS)
    third = world.start(approve() + "  - {id: rest, title: Rest, after: [approve], wait: {for: 1s}}\n"
                        + TESTS.replace("    check:", "    after: [rest]\n    check:"))

    async def go():
        clock = WorkflowClock(world.sessions)
        world.outside.answers = [forever]

        async def two_ticks():
            for _ in range(2):
                await clock.tick()
                await asyncio.gather(*clock._moving.values())

        async def until(so):  # as long as a busy machine needs, and not a set time
            for _ in range(100):
                if so():
                    return
                await asyncio.sleep(0.1)
            raise AssertionError("It never came")
        await two_ticks()
        await until(lambda: world.outside.calls)  # the call that hangs has been made
        world.outside.answers = [PASSED]
        world.answer(third, "approve", "admin")
        await two_ticks()
        assert world.steps(third) == {"approve": "done", "rest": "waiting"}
        await asyncio.sleep(1.1)
        await two_ticks()
        await until(lambda: world.run(third).state == "finished")
        assert world.steps(slow) == {"review": "working"}
        assert len(clock._calls) <= 1
        for call in clock._calls:
            call.cancel()

    from services.workflow_engine.checks import catalogue
    from dataclasses import replace
    monkeypatch.setitem(catalogue._CHECKS, "test.read", replace(catalogue._CHECKS["test.read"], timeout_seconds=600))
    asyncio.run(go())
    assert world.steps(hangs) == {"tests": "working"}


def test_a_run_that_waits_for_an_approval_goes_on_after_a_restart(world, told):
    run = world.start(PATH)

    async def one_process():
        clock = WorkflowClock(world.sessions)
        await clock.tick()
        await clock.settle()
        await clock.tick()
        await clock.settle()
    asyncio.run(one_process())
    assert world.steps(run) == {"approve": "waiting"}
    world.answer(run, "approve", "admin")
    asyncio.run(one_process())
    assert world.run(run).state == "finished"


def test_only_runs_that_are_due_or_whose_mission_changed_are_looked_at(world):
    from services.coordinator_service import CoordinatorService

    run = world.start(WAIT)
    with world.sessions() as db:
        assert run in runs_to_look_at(db)
    world.go(run)
    with world.sessions() as db:
        assert run not in runs_to_look_at(db)
        CoordinatorService().pause_mission(db, world.run(run).mission_id, "1")
        db.commit()
        assert run in runs_to_look_at(db)


def test_waiting_runs_give_the_missions_tick_nothing_to_do(world):
    waiting, working = world.start(WAIT), world.start(REVIEW)
    world.go(waiting)
    world.go(working)
    with world.sessions() as db:
        plain = OrchestrationRun(workspace_id=world.id, goal="An ordinary Mission", created_by="1", state="running", state_type="started")
        db.add(plain)
        db.commit()
        found = {row.id for row in db.query(OrchestrationRun.id).filter(OrchestrationRun.workspace_id == world.id, has_agent_work())}
        assert found == {plain.id, world.run(working).mission_id}


def test_the_reconciler_does_not_end_a_workflows_mission(world):
    from modules.coordination.reconciler import MissionReconciler

    run = world.start(REVIEW + "  - {id: rest, title: Rest, after: [review], wait: {for: 1d}}\n")
    world.go(run)
    world.agent_ends(run, '{"risk": "low", "findings": "x"}')
    with world.sessions() as db:
        asyncio.run(MissionReconciler.reconcile(db, db.get(OrchestrationRun, world.run(run).mission_id)))
        db.commit()
    assert world.mission(run).state == "running"
    world.go(run)
    assert world.steps(run) == {"review": "done", "rest": "waiting"}


def an_agent(agent_id, **more):
    return SimpleNamespace(**{"id": agent_id, "name": "One", "status": "active", "configuration": {}, **more})


def test_a_step_is_given_to_its_own_agent_or_to_nobody(world):
    run = world.start(REVIEW)
    world.go(run)
    mission, (task,) = world.mission(run), world.tasks(run)
    assert with_their_own_agent(mission, [task], [an_agent(world.writer)]) == []
    assert with_their_own_agent(mission, [task], [an_agent(world.reviewer)]) == [task]
    assert with_their_own_agent(mission, [task], [an_agent(world.reviewer, configuration=A_SESSION)]) == []
    assert with_their_own_agent(SimpleNamespace(config={}), [task], []) == [task]


def test_a_long_wait_beside_an_agent_step_leaves_its_attempts_alone(world):
    run = world.start(REVIEW + WAIT)
    world.go(run)
    before = world.tasks(run)[0].attempt_number
    for _ in range(5):
        world.later += timedelta(minutes=12)
        world.go(run)
    assert world.tasks(run)[0].attempt_number == before


# --- who is told, and who sees it -------------------------------------------------------------------------------------------

def test_each_person_who_may_answer_is_told_when_the_card_opens_and_once_after_a_day(world, told):
    run = world.start(PATH)
    asyncio.run(notices.send(world.sessions, world.look(run)))
    who = sorted(world.people[name] for name in ("owner", "admin", "admin2"))
    assert sorted(told) == [(person, "approval_pending") for person in who]
    told.clear()
    asyncio.run(notices.send(world.sessions, world.look(run)))
    assert told == []
    world.later = timedelta(hours=25)
    asyncio.run(notices.send(world.sessions, world.look(run)))
    assert sorted(person for person, _ in told) == who
    told.clear()
    world.later = timedelta(days=3)
    asyncio.run(notices.send(world.sessions, world.look(run)))
    assert told == []


def test_whoever_started_it_is_told_how_it_ended(world, told):
    run = world.start(WAIT)
    world.go(run)
    world.later = timedelta(hours=3)
    asyncio.run(notices.send(world.sessions, world.look(run)))
    assert told == [(world.people["editor"], "mission_complete")]


def waits_for(world, who):
    with world.sessions() as db:
        return needs_you(db, world.id, answers=Answers(person=world.people[who]))


def test_a_card_is_in_the_needs_you_of_the_people_it_is_for_and_no_other(world):
    run = world.start(approve(sources=f"[person:{world.email('viewer')}]"))
    world.go(run)
    row, = waits_for(world, "viewer")["rows"]["approval"]
    assert (row["source"], row["run_id"], row["title"]) == ("workflow", str(run), "Approve the change: acme/shop#12")
    for other in ("owner", "editor2", "editor"):
        assert waits_for(world, other)["total"] == 0
    with world.sessions() as db:
        assert needs_you(db, world.id)["total"] == 0  # nobody in particular


def test_a_person_who_has_said_yes_is_not_asked_again(world):
    run = world.start(approve(more="        count: 2\n"))
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    assert waits_for(world, "admin")["total"] == 0 and waits_for(world, "admin2")["counts"]["approval"] == 1


def test_a_wait_that_nobody_can_end_is_the_admins_to_see(world):
    run = world.start(approve(sources="[person:nobody@example.com]"))
    world.go(run)
    row, = waits_for(world, "admin")["rows"]["stuck"]
    assert row["why"] == "workflow_stuck" and row["run_id"] == str(run)
    # The Mission's own card, which a client that knows only tickets can open.
    assert isinstance(row["ticket_id"], int) and row["number"].startswith("#")
    assert waits_for(world, "editor")["total"] == 0


def test_an_answered_card_wakes_its_run(world):
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin", answers.YES)
    with world.sessions() as db:
        assert db.get(WorkflowRun, run).look_again_at is None and run in runs_to_look_at(db)
    assert world.cards(run, "approve", open_only=False)[0].status == GrantStatus.GRANTED.value


@pytest.mark.parametrize("state", [TaskState.VERIFIED, TaskState.FAILED])
def test_an_agent_that_has_ended_wakes_its_run(world, state):
    """Its run is next looked at in minutes, so the end of the agent's work has to bring that forward."""
    run = world.start(REVIEW)
    world.go(run)

    def due():
        with world.sessions() as db:
            return run in runs_to_look_at(db)
    assert not due()
    world.agent_ends(run, '{"risk": "low", "findings": "x"}', state=state)
    assert due()
    world.go(run)
    assert not due() and world.steps(run)["review"] != "working"


def test_a_paused_run_is_not_looked_at_for_an_agent_that_has_ended(world):
    run = world.start(REVIEW)
    world.go(run)
    world.control("pause", run)
    world.go(run)
    world.agent_ends(run, '{"risk": "low", "findings": "x"}')
    with world.sessions() as db:
        assert run not in runs_to_look_at(db)
    world.control("resume", run)
    with world.sessions() as db:
        assert run in runs_to_look_at(db)


def test_a_workflows_rows_say_what_to_do_with_a_workflow(world):
    """Not to approve a Mission's plan, nor to replan it, nor to try its ticket again."""
    asks, fails = world.start(PATH), world.start(REVIEW)
    world.go(asks)
    world.go(fails)
    world.agent_ends(fails, "It went wrong", state=TaskState.FAILED)
    assert world.go(fails).state == "failed"
    rows = needs_you_with_status(waits_for(world, "admin"), "en")["rows"]
    ask, = rows["approval"]
    assert ask["next_step"] == "A workflow waits for you: open its run to see what it asks."
    failed, = rows["failed"]
    assert (failed["run_id"], failed["retry"]) == (str(fails), None) and "start the workflow again" in failed["next_step"]
    with world.sessions() as db:
        mission = db.get(OrchestrationRun, world.run(fails).mission_id)
        card = db.query(BoardTask).filter(BoardTask.orchestration_run_id == mission.id, BoardTask.source_type == "orchestration").one()
        for told in (mission_dict(mission), ticket_status(card, None)):
            assert (told["display_state"], told["next_step"], told["retry"]) == ("failed", failed["next_step"], None)


def test_a_stand_in_is_told_and_nobody_else_again(world, told):
    run = world.start(approve(sources=f"[person:{world.email('viewer')}]"))
    asyncio.run(notices.send(world.sessions, world.look(run)))
    told.clear()
    with world.sessions() as db:
        answers.name_stand_in(db, world.id, world.cards(run, "approve")[0].id, world.people["admin"], world.people["editor2"], "On leave")
        db.commit()
    for _ in range(2):
        asyncio.run(notices.send(world.sessions, world.look(run)))
    assert told == [(world.people["editor2"], "approval_pending")]


def stop(world, run, who):
    with world.sessions() as db:
        moved = control.stop(db, world.id, run, world.people[who])
        db.commit()
    asyncio.run(notices.send(world.sessions, moved))


def test_whoever_was_asked_to_do_something_hears_that_it_is_off(world, told):
    run = world.start("  - {id: look, title: Look, people: ['person:%s'], does: Look at it}\n" % world.email("viewer"))
    world.go(run)
    stop(world, run, "admin")
    assert sorted(told) == sorted([(world.people["viewer"], "mission_failed"), (world.people["editor"], "mission_failed")])
    assert "mission_failed" not in PUSH_EVENT_TYPES  # a push would say that an approval is waiting


def test_nobody_is_told_of_their_own_stop(world, told):
    run = world.start(WAIT)
    world.go(run)
    stop(world, run, "editor")
    assert told == []


# --- when the engine itself is what is wrong ----------------------------------------------------------------------------------

def test_a_run_that_cannot_be_moved_says_so_and_is_tried_again(world, told, monkeypatch, caplog):
    run = world.start(WAIT)
    world.go(run)
    clock = WorkflowClock(world.sessions)
    monkeypatch.setattr(move, "_steps", lambda moving: 1 / 0)
    with world.sessions() as db:
        db.execute(text("UPDATE workflow_runs SET look_again_at = NULL WHERE id = :id"), {"id": run})
        db.commit()

    async def tick():
        await clock.tick()
        await clock.settle()
    asyncio.run(tick())
    broken = world.run(run)
    assert broken.state == "running" and broken.waits[0]["stuck"] and "server's log" in broken.waits[0]["why"]
    assert "could not be moved" in caplog.text and broken.look_again_at > world.now + timedelta(minutes=1)
    with world.sessions() as db:  # not even news from the Missions side makes it due before its time
        db.execute(text("UPDATE orchestration_runs SET state = 'paused' WHERE id = :id"), {"id": broken.mission_id})
        db.commit()
        assert run not in runs_to_look_at(db)
        db.execute(text("UPDATE orchestration_runs SET state = 'running' WHERE id = :id"), {"id": broken.mission_id})
        db.commit()
    monkeypatch.undo()
    assert [wait["title"] for wait in world.go(run).waits] == ["Rest"]


def test_a_file_that_cannot_be_read_any_more_ends_its_run_and_closes_its_cards(world):
    run = world.start(PATH)
    world.go(run)
    with world.sessions() as db:
        db.execute(text("UPDATE workflow_versions SET source = 'name: [' WHERE definition_id = :id"), {"id": world.run(run).definition_id})
        db.commit()
    ended = world.go(run)
    assert ended.state == "failed" and "cannot read its file" in ended.outcome
    assert world.cards(run, "approve") == [] and ended.look_again_at is None


def test_a_rule_that_came_later_does_not_end_a_run_or_close_its_record(world):
    run = world.start(PATH)
    world.go(run)
    with world.sessions() as db:  # as if a later Automatos wanted something of every file that this one does not have
        db.execute(text("UPDATE workflow_versions SET source = source || E'more: than it may have\\n# https://example.com\\n' WHERE definition_id = :id"),
                   {"id": world.run(run).definition_id})
        db.commit()
        with pytest.raises(start.CannotStart, match="has to be saved again first"):
            start.start(db, world.id, world.run(run).definition_id, FACTS, start.Starter(world.people["editor"], "1"))
    world.answer(run, "approve", "admin")
    assert world.go(run).state == "finished"
    with world.sessions() as db:
        assert views.run(db, world.id, run, world.people["admin"])["steps"]["merge"]["state"] == "done"


def test_a_file_from_before_a_check_asked_for_more_still_opens_and_its_step_says_what_is_missing(world):
    run = world.start(PATH)
    with world.sessions() as db:
        db.execute(text("UPDATE workflow_versions SET source = replace(source, 'number: \"${pull}\"', '') WHERE definition_id = :id"),
                   {"id": world.run(run).definition_id})
        db.commit()
        page = views.workflow(db, world.id, world.run(run).definition_id)
        assert "Merge pull request (not in the file) in" in str(page["picture"]["cards"])
    world.go(run)
    world.answer(run, "approve", "admin")
    ended = world.go(run)
    assert ended.state == "failed" and "saved before this step needed: number" in ended.outcome
    assert "do" not in world.outside.asked


def test_an_agent_that_was_made_a_session_meanwhile_gets_no_step(world):
    run = world.start(REVIEW)
    with world.sessions() as db:
        db.get(Agent, world.reviewer).configuration = A_SESSION
        db.commit()
    waiting, = world.go(run).waits
    assert waiting["stuck"] and "Claude Code session" in waiting["why"] and world.tasks(run) == []
