"""PRD-320 US-402 and US-403: what a start that is on may and may not do while the workflow, the people and the tickets around it change."""
from __future__ import annotations

import importlib.util
import json
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest
from sqlalchemy import text

from core.models.core import BoardTask
from core.models.orchestration import OrchestrationRun
from core.models.workflow_definitions import WorkflowStart
from services.workflow_engine import answers, by_itself, calls_in, due, store
from services.workflow_engine.checks.tickets import _file
from services.workflow_engine.checks import Call
from services.workflow_engine.clock import WorkflowClock
from services.workflow_engine.marks import FILED_BY, STEP_CARD
from tests.test_prd320_w1_approvals import PATH, approve
from tests.test_prd320_w4_by_itself import CALLED, DAILY, REVIEW, WAIT, Itself

pytest_plugins = ("tests.helpers_prd320",)

AGENT = "  - {id: read, title: Read it, agent: Reviewer, does: Read it}\n"
ALONE = '  - {id: merge, title: Merge it, check: test.merge, with: {repo: "${repo}", number: "${pull}"}, without_approval: true}\n'
DONE = REVIEW.replace("review", "done")


@pytest.fixture
def itself(world):
    return Itself(world)


def save(itself, starts, steps, *, based_on=1, let_run=True):
    """The editor saves a later version, and somebody else says that it may run."""
    people = itself.world.people
    with itself.world.sessions() as db:
        made = store.save(db, itself.world.id, itself.id, itself.file(starts, steps), saved_by=people["editor"], based_on=based_on)
        if let_run:
            store.let_run(db, itself.world.id, itself.id, made.version, people["editor2"])
        db.commit()


# --- what a run itself puts on the board -----------------------------------------------------------------------------------------------

def test_a_workflow_with_an_agent_step_does_not_start_itself_with_the_steps_card(itself, world):
    itself.on(DONE, AGENT)
    itself.ticket(status="done")
    [run_id] = itself.look()
    world.go(run_id)
    with world.sessions() as db:
        cards = db.query(BoardTask).filter_by(workspace_id=world.id, source_type=STEP_CARD).all()
        assert len(cards) == 1  # a real one, as the engine makes it
        db.execute(text("UPDATE board_tasks SET status = 'done' WHERE workspace_id = :ws"), {"ws": world.id})
        db.commit()
    assert itself.look() == [] and len(itself.runs()) == 1


def test_a_ticket_that_a_workflow_filed_starts_none(itself, world, monkeypatch):
    @contextmanager
    def session():
        with world.sessions() as db:
            yield db
            db.commit()
    monkeypatch.setattr("services.workflow_engine.checks.tickets.get_db_session", session)
    itself.on(REVIEW.replace("review", "inbox"))
    _file(Call(world.id, uuid.uuid4(), "file", {"title": "Look at it", "about": "It sticks"}, None))
    with world.sessions() as db:
        assert db.query(BoardTask.status).filter_by(workspace_id=world.id, source_type=FILED_BY).scalar() == "inbox"
    assert itself.look() == []


# --- while it could not start -----------------------------------------------------------------------------------------------------------

def test_tickets_that_came_while_it_could_not_start_are_not_made_up_for(itself, world):
    itself.on(REVIEW, who="editor")
    world.role("editor", "viewer")
    for _ in range(3):
        itself.ticket(status="review")
        assert itself.look() == []
    assert itself.view()["problem"] == by_itself.HAS_LEFT
    world.role("editor", "editor")
    assert itself.look() == []
    assert itself.view()["problem"] is None and itself.view()["last_problem"] is None  # it can start again, and no longer says that it cannot
    itself.ticket(status="review")
    assert len(itself.look()) == 1


def agents_are(itself, status):
    with itself.world.sessions() as db:
        db.execute(text("UPDATE agents SET status = :status WHERE workspace_id = :ws"), {"status": status, "ws": itself.world.id})
        db.commit()


def test_each_ticket_whose_run_could_not_start_stays_on_the_page_until_it_does(itself):
    itself.on(REVIEW, AGENT)
    agents_are(itself, "inactive")
    first = itself.ticket(status="review")
    assert itself.look() == []
    second = itself.ticket(status="review")
    assert itself.look() == [] and len(itself.told()) == 2
    lost = itself.view()["lost"]
    assert len(lost) == 2 and all(one["why"].startswith("Ticket ") and "Move the ticket out of the column and back" in one["why"] for one in lost)
    agents_are(itself, "active")
    itself.ticket(status="review")
    assert len(itself.look()) == 1 and itself.view()["lost"] == lost  # the work of these two is still not done
    itself.move(first, "inbox")
    itself.look()
    itself.move(first, "review")
    assert len(itself.look()) == 1 and itself.view()["lost"] == lost[1:]
    with itself.world.sessions() as db:
        db.execute(text("UPDATE workflow_starts SET seen = jsonb_set(seen, '{lost,0,at}', to_jsonb((now() - interval '8 days')::text)) WHERE id = :id"), {"id": itself.start_id})
        db.commit()
    assert itself.view()["lost"] == [] and second


def test_a_schedule_that_fails_each_time_goes_on_saying_so_and_tells_once(itself):
    itself.on(DAILY, AGENT, since="2026-12-10T12:00")
    agents_are(itself, "inactive")
    for day in (11, 12, 25):
        assert itself.look(f"2026-12-{day}T09:01") == []
        assert itself.view()["last_problem"]["at"].day == day
    assert len(itself.told()) == 1
    agents_are(itself, "active")
    assert len(itself.look("2026-12-26T09:01")) == 1 and itself.view()["last_problem"] is None


def test_a_look_that_breaks_says_so_and_is_left_alone_for_a_while(itself, world, monkeypatch):
    itself.on(DAILY, since="2026-12-20T12:00")
    monkeypatch.setattr(by_itself, "starts_of", mock.Mock(side_effect=RuntimeError("a file that nothing can read")))
    with world.sessions() as db:
        WorkflowClock._look(db, itself.start_id)
    monkeypatch.undo()
    assert itself.view()["last_problem"]["why"] == due.BROKE and len(itself.told()) == 1
    with world.sessions() as db:
        assert itself.start_id not in due.to_look_at(db)
    assert itself.look("2026-12-20T12:30") == [] and itself.view()["last_problem"] is None  # nothing was due, and nothing is wrong any more


def test_turning_it_on_again_keeps_the_tickets_whose_work_is_not_done(itself):
    itself.on(REVIEW, AGENT)
    agents_are(itself, "inactive")
    itself.ticket(status="review")
    itself.look()
    [lost] = itself.view()["lost"]
    with itself.world.sessions() as db:
        by_itself.turn_off(db, itself.world.id, itself.id, by=itself.world.people["admin"])
        db.commit()
    assert itself.turn_on().view()["lost"] == [lost]


# --- whose name, and for what ----------------------------------------------------------------------------------------------------------

def test_nobodys_name_goes_on_a_change_that_they_never_saw(itself, world):
    """An admin turns on something harmless. Two editors then give it a merge that nobody has to approve."""
    itself.on(DAILY, since="2026-12-25T08:00")
    save(itself, DAILY, ALONE)
    assert itself.look("2026-12-25T09:01") == []
    assert "Version 2 makes changes outside" in itself.view()["problem"] and itself.view()["can_turn_on"]
    assert [who for who, _ in itself.told()] == [world.people["admin"]]
    itself.turn_on("admin", since="2026-12-25T08:00")
    assert len(itself.look("2026-12-25T09:01")) == 1


def test_a_later_version_that_only_says_when_or_changes_nothing_outside_goes_on(itself):
    itself.on(DAILY, PATH, since="2026-12-25T07:00")
    save(itself, DAILY.replace("0 9", "0 10"), PATH)
    assert itself.look("2026-12-25T09:30") == [] and len(itself.look("2026-12-25T10:01")) == 1
    save(itself, DAILY.replace("0 9", "0 10"), PATH.replace("Approve the change", "Say yes"), based_on=2)
    assert itself.look("2026-12-26T10:01") == [] and "Version 3" in itself.view()["problem"]
    save(itself, DAILY.replace("0 9", "0 10"), WAIT, based_on=3)
    assert itself.view()["problem"] is None


def test_what_a_call_brings_is_part_of_what_was_turned_on(itself):
    itself.on(CALLED, PATH)
    save(itself, CALLED.replace("${body.repository.name}", "${body.other}"), PATH)
    with pytest.raises(calls_in.NotNow, match="is not the one that was turned on"):
        itself.receive(itself.call())


def test_a_signed_call_stops_with_the_right_to_open_that_door(itself, world):
    itself.on(CALLED, who="admin")
    world.role("admin", "editor")  # who may still start runs by hand
    with pytest.raises(calls_in.NotNow, match="has left, or may no longer"):
        itself.receive(itself.call())
    world.role("admin", "admin")
    assert itself.receive(itself.call())[1]


def test_one_that_only_a_person_starts_now_can_be_turned_off_and_not_on(itself):
    itself.on(DAILY)
    save(itself, "{by: hand}", WAIT, let_run=False)
    shown = itself.view()
    assert shown["problem"] == by_itself.BY_HAND_NOW and shown["can_turn_off"] and not shown["can_turn_on"]


def test_whoever_the_ticket_is_from_is_not_the_other_person(itself, world):
    itself.on(REVIEW, approve("[role:editor]"), who="admin")
    itself.ticket(status="review", created_by_type="user", created_by_id=str(world.people["editor2"]))
    [run_id] = itself.look()
    world.go(run_id)
    with pytest.raises(answers.NotYours, match="started with your ticket"):
        world.answer(run_id, "approve", "editor2")
    world.answer(run_id, "approve", "admin2")
    assert world.go(run_id).state == "finished"


# --- the Mission and the cards ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("more, at_once", [("", 3), (", at_once: 2", 2), (", at_once: 1", 1)])
def test_as_many_agents_work_at_once_as_the_step_says_up_to_the_limit(world, more, at_once):
    run_id = world.start('  - {id: read, title: Read, for_each: [a, b, c, d, e, f], agent: Reviewer, does: "Read ${item}"%s}\n' % more)
    with world.sessions() as db:
        assert db.get(OrchestrationRun, world.run(run_id).mission_id).max_concurrent == at_once


def test_a_card_that_was_open_at_the_upgrade_can_still_be_answered(world):
    run_id = world.start(PATH)
    world.go(run_id)
    path = next(Path(__file__).parents[1].glob("alembic/versions/prd320_w4_starts_*.py"))
    spec = importlib.util.spec_from_file_location("w4", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    def details():
        with world.sessions() as db:
            return db.execute(text("SELECT details FROM approval_grants WHERE workspace_id = :ws"), {"ws": world.id}).scalar()
    after = details()
    with world.sessions() as db:
        db.execute(text(migration._ONE_ASKER))
        db.commit()
    before = details()
    assert before["asker"] == world.people["editor"] and "askers" not in before
    with world.sessions() as db:
        for statement in migration._UP:
            if "approval_grants" in statement:
                db.execute(text(statement))
        db.commit()
    assert json.dumps(details(), sort_keys=True) == json.dumps(after, sort_keys=True)
    world.answer(run_id, "approve", "admin")


def test_a_start_that_is_off_is_not_looked_at_by_a_late_fault(itself, world):
    itself.on(DAILY)
    with world.sessions() as db:
        by_itself.turn_off(db, world.id, itself.id, by=world.people["admin"])
        db.commit()
        due.could_not(db, itself.start_id)
        assert db.get(WorkflowStart, itself.start_id).problem is None
