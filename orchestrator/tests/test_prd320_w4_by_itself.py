"""PRD-320 US-402 and US-403: a workflow that starts by itself: when, how often, in whose name, and who can still approve it."""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import workflow_calls
from config import config
from core import editions
from core.database.database import get_db
from core.models.core import BoardTask
from core.models.workflow_definitions import WorkflowRun, WorkflowStart
from services.workflow_engine import answers, by_itself, calls_in, due, store, views
from services.workflow_engine.clock import WorkflowClock
from tests.helpers_prd320 import flow
from tests.test_prd320_w1_approvals import approve

pytest_plugins = ("tests.helpers_prd320",)

WAIT = "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
DAILY = '{by: schedule, at: "0 9 * * *", zone: Europe/London, with: {repo: acme/shop, pull: 7}}'
REVIEW = '{by: ticket, column: review, with: {repo: "${ticket.title}", pull: 7}}'
CALLED = '{by: webhook, with: {repo: "${body.repository.name}", pull: "${body.number}"}}'
BODY = {"repository": {"name": "acme/shop"}, "number": 12}


def utc(said):
    return datetime.fromisoformat(said).replace(tzinfo=timezone.utc)


class Itself:
    def __init__(self, world):
        self.world = world

    def file(self, starts, steps=WAIT):
        return flow(steps).replace("starts: {by: hand}", f"starts: {starts}")

    def on(self, starts, steps=WAIT, who="admin", *, since=None):
        """Save it and turn it on. ``since``: as if that was when."""
        self.id = self.world.save(self.file(starts, steps))
        return self.turn_on(who, since=since)

    def turn_on(self, who="admin", *, since=None):
        with self.world.sessions() as db:
            made, self.secret = by_itself.turn_on(db, self.world.id, self.id, by=self.world.people[who])
            if since:
                made.looked_at = utc(since)
            db.commit()
            self.start_id = made.id
        return self

    def look(self, now=None):
        with self.world.sessions() as db:
            return due.look(db, self.start_id, utc(now) if now else None)

    def runs(self):
        with self.world.sessions() as db:
            return [(run.facts, run.because) for run in db.query(WorkflowRun).filter_by(definition_id=self.id).order_by(WorkflowRun.started_at, WorkflowRun.about)]

    def view(self, who="admin"):
        with self.world.sessions() as db:
            return by_itself.view(db, store.definition(db, self.world.id, self.id), self.world.people[who])

    def row(self):
        with self.world.sessions() as db:
            return db.query(WorkflowStart).filter_by(id=self.start_id).one()

    def ticket(self, title="acme/shop", status="inbox", **more):
        with self.world.sessions() as db:
            made = BoardTask(workspace_id=self.world.id, title=title, status=status, **more)
            db.add(made)
            db.commit()
            return made.id

    def move(self, ticket, status):
        """As the dispatcher does it: straight in the table, with nothing told."""
        with self.world.sessions() as db:
            db.execute(text("UPDATE board_tasks SET status = :to WHERE id = :id"), {"to": status, "id": ticket})
            db.commit()

    def told(self):
        with self.world.sessions() as db:
            return db.execute(text("SELECT user_id, message FROM notifications WHERE workspace_id = :ws AND event_type = 'workflow_not_started'"),
                              {"ws": self.world.id}).all()

    def call(self, body=BODY, call_id="msg_1", *, ago=0, secret=None, sent=None):
        raw, stamp = json.dumps(body).encode() if not isinstance(body, bytes) else body, str(int(datetime.now(timezone.utc).timestamp()) - ago)
        signed = calls_in.sign(secret or self.secret, call_id, stamp, raw)
        return calls_in.Call(call_id, stamp, f"v1,{signed}", sent if sent is not None else raw)

    def receive(self, call):
        with self.world.sessions() as db:
            run, is_new = calls_in.receive(db, self.start_id, call)
            db.commit()
            return run.id, is_new


@pytest.fixture
def itself(world):
    return Itself(world)


# --- on a schedule --------------------------------------------------------------------------------------------------------------------

def test_a_start_that_was_missed_happens_once_late_and_says_so(itself):
    itself.on(DAILY, since="2026-12-20T12:00")
    assert len(itself.look("2026-12-25T11:30")) == 1  # the server was down for five of them
    assert itself.look("2026-12-25T11:31") == [] and itself.look("2026-12-25T12:30") == []
    [(facts, because)] = itself.runs()
    assert facts == {"repo": "acme/shop", "pull": 7}
    assert because == {"by": "schedule", "planned": "2026-12-25T09:00:00+00:00", "late": True}
    assert len(itself.look("2026-12-26T09:00:04")) == 1
    assert itself.runs()[-1][1]["late"] is False


def test_the_night_that_a_time_comes_twice_starts_one_run(itself):
    twice = DAILY.replace("0 9 * * *", "30 1 * * *")
    itself.on(twice, since="2027-10-30T12:00")
    for hour in range(0, 4):
        for minute in (29, 30, 31):
            itself.look(f"2027-10-31T{hour:02}:{minute}")
    assert len(itself.runs()) == 1
    with itself.world.sessions() as db:  # turning it off and on in between makes no second one of the same time either
        by_itself.turn_off(db, itself.world.id, itself.id, by=itself.world.people["admin"])
        db.commit()
    itself.turn_on(since="2027-10-31T00:00").look("2027-10-31T01:45")
    assert len(itself.runs()) == 1


def test_it_knows_the_time_that_it_was_for(itself):
    itself.on(DAILY.replace("acme/shop", '"week of ${schedule.time}"'), since="2026-12-24T12:00").look("2026-12-25T10:00")
    assert itself.runs()[0][0]["repo"] == "week of 2026-12-25T09:00:00+00:00"


def test_a_run_that_is_called_by_its_time_says_it_as_people_do(itself, world):
    source = itself.file(DAILY.replace("repo: acme/shop", 'day: "${schedule.time}"')).replace("facts: {repo: text,", "facts: {day: time,")
    itself.id = world.save("\n".join("about: Day of ${day}" if line.startswith("about:") else line for line in source.split("\n")))
    [run_id] = itself.turn_on(since="2026-12-24T12:00").look("2026-12-25T10:00")
    assert world.run(run_id).about == "Day of 25 Dec 2026, 09:00 UTC"


def test_another_time_in_a_later_version_counts_from_then_and_makes_up_for_nothing(itself, world):
    itself.on(DAILY, since="2026-12-25T07:00")
    itself.look("2026-12-25T08:29")
    with world.sessions() as db:
        saved = store.save(db, world.id, itself.id, itself.file(DAILY.replace("0 9", "0 8")), saved_by=world.people["editor"], based_on=1)
        assert saved.version == 2
        db.commit()
    assert itself.look("2026-12-25T08:30") == [] and itself.look("2026-12-25T09:30") == []
    assert len(itself.look("2026-12-26T08:00:01")) == 1
    assert itself.view()["says"] == "Every day at 08:00, London time"


def test_two_servers_that_look_at_once_start_one(itself):
    itself.on(DAILY, since="2026-12-25T08:00")
    with itself.world.sessions() as first:
        first.query(WorkflowStart).filter_by(id=itself.start_id).with_for_update().one()
        assert itself.look("2026-12-25T09:01") == []  # the other one has it
        first.rollback()
    assert len(itself.look("2026-12-25T09:01")) == 1


def test_the_clock_starts_what_is_due_and_one_that_breaks_holds_up_no_other(itself, world, monkeypatch):
    itself.on(DAILY, since="2026-12-01T00:00")
    look = due.look

    def breaks_first(db, start_id, now=None):
        if start_id != itself.start_id:
            raise RuntimeError("broken")
        return look(db, start_id, now)
    monkeypatch.setattr(due, "look", breaks_first)
    monkeypatch.setattr(due, "to_look_at", lambda db: [uuid.uuid4(), itself.start_id])
    clock = WorkflowClock(world.sessions)

    async def once():
        await clock.tick()
        await clock.settle()
    asyncio.run(once())
    assert len(itself.runs()) == 1 and itself.runs()[0][1]["late"] is True


# --- by a ticket -------------------------------------------------------------------------------------------------------------------------

def test_a_ticket_that_comes_into_the_column_starts_a_run_and_those_that_were_there_do_not(itself):
    was_there, comes = itself.ticket(status="review"), itself.ticket(title="acme/web")
    itself.on(REVIEW)
    assert itself.look() == []
    itself.move(comes, "review")
    assert len(itself.look()) == 1 and itself.look() == []
    [(facts, because)] = itself.runs()
    assert facts["repo"] == "acme/web" and because["ticket"] == comes and because["column"] == "review" and because["number"]
    itself.move(was_there, "done")
    itself.look()
    itself.move(was_there, "review")  # it left, and is back
    assert len(itself.look()) == 1


def test_a_ticket_that_comes_back_while_its_run_is_open_starts_no_second_one(itself):
    ticket = itself.ticket()
    itself.on(REVIEW)
    for _ in range(3):
        itself.move(ticket, "review")
        itself.look()
        itself.move(ticket, "in_progress")
        itself.look()
    assert len(itself.runs()) == 1


def test_a_runs_own_ticket_starts_nothing(itself):
    itself.on(REVIEW)
    itself.ticket(status="review", planning_data={"workflow": str(uuid.uuid4())})
    assert itself.look() == []


def test_another_column_in_a_later_version_starts_nothing_for_what_is_there(itself, world):
    itself.ticket(status="done")
    itself.on(REVIEW)
    with world.sessions() as db:
        store.save(db, world.id, itself.id, itself.file(REVIEW.replace("review", "done")), saved_by=world.people["editor"], based_on=1)
        db.commit()
    assert itself.look() == []
    itself.move(itself.ticket(), "done")
    assert len(itself.look()) == 1


def test_a_loop_ends_at_the_most_that_one_may_start_and_the_rest_wait_for_room(itself, monkeypatch):
    monkeypatch.setattr(config, "WORKFLOW_STARTS_PER_HOUR", 2)
    itself.on(REVIEW)
    for _ in range(4):
        itself.ticket(status="review")
    assert len(itself.look()) == 2 and itself.look() == []
    assert "2 runs in the last hour" in itself.view()["last_problem"]["why"]
    assert len(itself.told()) == 1  # once, not at each look
    later = datetime.now(timezone.utc) + timedelta(minutes=61)
    with itself.world.sessions() as db:
        assert len(due.look(db, itself.start_id, later)) == 2
    assert itself.view()["last_problem"] is None


# --- by a signed call --------------------------------------------------------------------------------------------------------------------

def test_a_signed_call_starts_a_run_and_the_same_one_again_does_not(itself):
    itself.on(CALLED)
    run, is_new = itself.receive(itself.call())
    assert is_new and itself.receive(itself.call()) == (run, False)
    assert itself.runs() == [({"repo": "acme/shop", "pull": 12}, {"by": "webhook", "call": "msg_1"})]
    assert itself.receive(itself.call(call_id="msg_2"))[1] and len(itself.runs()) == 2


@pytest.mark.parametrize("wrong", [
    dict(ago=301), dict(ago=-301), dict(secret="whsec_" + "A" * 43 + "="), dict(sent=b'{"number": 13}'), dict(call_id="x" * 201)])
def test_an_old_or_changed_or_wrongly_signed_call_is_refused(itself, wrong):
    itself.on(CALLED)
    with pytest.raises(calls_in.NotSigned):
        itself.receive(itself.call(**wrong))
    assert itself.runs() == []


def test_the_id_and_the_time_are_part_of_what_is_signed(itself):
    itself.on(CALLED)
    good = itself.call()
    for changed in (calls_in.Call("msg_other", good.timestamp, good.signatures, good.body), calls_in.Call(good.id, str(int(good.timestamp) - 1), good.signatures, good.body),
                    calls_in.Call(good.id, good.timestamp, good.signatures.replace("v1,", "v2,"), good.body), calls_in.Call(good.id, "٣" * 10, good.signatures, good.body)):
        with pytest.raises(calls_in.NotSigned):
            itself.receive(changed)
    several = calls_in.Call(good.id, good.timestamp, f"v1,AAAA {good.signatures}", good.body)  # while a sender changes its secret
    assert itself.receive(several)[1]


@pytest.mark.parametrize("body, says", [
    (b"not json", "has to be JSON"), (b"[1]", "has to be a JSON object"), ({"number": 12}, "could not start"), ({**BODY, "number": "12"}, "could not start")])
def test_a_signed_call_that_cannot_start_a_run_says_so_and_can_be_sent_again(itself, body, says):
    itself.on(CALLED)
    with pytest.raises(calls_in.NotAccepted, match=says):
        itself.receive(itself.call(body))
    if says == "could not start":
        assert itself.view()["last_problem"]["why"] and itself.told()
    assert itself.receive(itself.call())[1] and itself.view()["last_problem"] is None


def test_the_route_takes_no_session_and_tells_a_stranger_nothing(itself, world):
    itself.on(CALLED)
    app = FastAPI()
    app.include_router(workflow_calls.router)

    def session():
        with world.sessions() as db:
            yield db
    app.dependency_overrides[get_db] = session
    client, good = TestClient(app), itself.call()

    def send(start_id, call, **more):
        return client.post(f"/api/workflow-calls/{start_id}", content=call.body, headers={
            "webhook-id": call.id, "webhook-timestamp": call.timestamp, "webhook-signature": call.signatures, **more})
    first, again = send(itself.start_id, good), send(itself.start_id, good)
    assert (first.status_code, again.status_code) == (202, 200) and first.json()["run"] == again.json()["run"]
    unknown, unsigned = send(uuid.uuid4(), good), client.post(f"/api/workflow-calls/{itself.start_id}", json=BODY)
    assert unknown.status_code == unsigned.status_code == 401 and unknown.json() == unsigned.json()
    assert send(itself.start_id, itself.call(b"{" + b" " * workflow_calls.MAX_BYTES + b"}", "msg_9")).status_code == 413


def test_the_secret_is_shown_once_kept_encrypted_and_gone_when_it_is_off(itself, world):
    itself.on(CALLED)
    kept = itself.row().secret_encrypted
    shown = itself.view()
    assert itself.secret.startswith("whsec_") and itself.secret not in kept
    assert itself.secret not in json.dumps(shown, default=str)
    assert shown["secret_configured"] is True and not any(k == "secret" or k.endswith("_encrypted") for k in shown)
    call = itself.call()
    with world.sessions() as db:
        by_itself.turn_off(db, world.id, itself.id, by=world.people["admin"])
        db.commit()
    assert itself.row().secret_encrypted is None
    with pytest.raises(calls_in.NotSigned):
        itself.receive(call)


# --- in whose name ------------------------------------------------------------------------------------------------------------------------

def test_neither_who_turned_it_on_nor_who_saved_it_is_the_other_person_of_an_approval(itself, world):
    """The editor saved it (``World.save``), and an admin turned it on."""
    steps = approve("[role:editor]")
    itself.on(DAILY, steps, since="2026-12-25T08:00")
    [run_id] = itself.look("2026-12-25T09:00:01")
    world.go(run_id)
    for asked_for_it in ("admin", "editor"):
        with pytest.raises(answers.NotYours, match="whoever asked for the run"):
            world.answer(run_id, "approve", asked_for_it)
    world.answer(run_id, "approve", "editor2")
    assert world.run(run_id).started_by == world.people["admin"]


def test_it_stops_when_whoever_turned_it_on_may_not_start_runs_any_more_and_the_admins_hear_of_it(itself, world):
    itself.on(DAILY, who="editor2", since="2026-12-25T08:00")
    world.role("editor2", None)
    assert itself.look("2026-12-25T09:00:01") == []
    shown = itself.view()
    assert shown["problem"] == by_itself.HAS_LEFT and not shown["on"] and shown["can_turn_on"]
    assert {person for person, _ in itself.told()} == {world.people[one] for one in ("owner", "admin", "admin2")}
    itself.turn_on("admin", since="2026-12-25T09:30")  # somebody else takes it over
    assert itself.look("2026-12-25T10:00") == [] and len(itself.look("2026-12-26T09:00:01")) == 1


def test_archiving_turns_it_off_and_restoring_does_not_turn_it_on(itself, world):
    itself.on(DAILY, since="2026-12-25T08:00")
    with world.sessions() as db:
        store.set_archived(db, world.id, itself.id, True, by=world.people["editor"])
        store.set_archived(db, world.id, itself.id, False, by=world.people["editor"])
        db.commit()
    assert itself.look("2026-12-25T09:01") == [] and itself.view()["turned_on_by"] is None


def test_a_version_that_starts_another_way_has_to_be_turned_on_again(itself, world):
    itself.on(DAILY, since="2026-12-25T08:00")
    with world.sessions() as db:
        store.save(db, world.id, itself.id, itself.file(REVIEW), saved_by=world.people["editor"], based_on=1)
        db.commit()
    assert itself.look("2026-12-25T09:01") == [] and itself.view()["problem"] == by_itself.ANOTHER_WAY
    itself.turn_on()
    assert itself.view()["on"] and itself.view()["says"] == "A ticket that comes into Review"


@pytest.mark.parametrize("starts, who, why", [
    ("{by: hand}", "admin", "nothing to turn on"), (DAILY, "viewer", "may start runs"), (CALLED, "editor", "Only an owner or admin"), (DAILY, "stranger", "may start runs")])
def test_who_may_turn_on_what(itself, starts, who, why):
    with pytest.raises(by_itself.CannotTurnItOn, match=why):
        itself.on(starts, who=who)


def test_it_is_on_once(itself):
    itself.on(DAILY)
    with pytest.raises(by_itself.CannotTurnItOn, match="on already"):
        itself.turn_on("owner")


@pytest.mark.parametrize("starts", [REVIEW, CALLED])
def test_an_edition_that_starts_no_work_from_outside_refuses_it_and_one_that_was_on_starts_nothing(itself, monkeypatch, starts):
    itself.on(starts)
    call = itself.call() if itself.secret else None
    monkeypatch.setattr(editions, "current", lambda: editions.CAPABILITIES["enterprise"])
    itself.ticket(status="review")
    if call:
        with pytest.raises(calls_in.ForbiddenInEdition, match="starts no work"):
            itself.receive(call)
    else:
        assert itself.look() == []
    assert itself.runs() == [] and itself.view()["problem"] == by_itself.NOT_IN_THIS_EDITION
    with pytest.raises(by_itself.CannotTurnItOn, match="starts no work"):
        itself.turn_on()


def test_the_run_says_what_started_it(itself, world):
    itself.on(DAILY, since="2026-12-25T08:00")
    [run_id] = itself.look("2026-12-25T11:00")
    with world.sessions() as db:
        shown = views.run(db, world.id, run_id, world.people["owner"])
        audit = db.execute(text("SELECT details FROM audit_logs WHERE workspace_id = :ws AND action = 'workflow_run:started'"), {"ws": world.id}).scalar()
        actions = db.execute(text("SELECT action FROM audit_logs WHERE workspace_id = :ws AND action LIKE 'workflow_start:%'"), {"ws": world.id}).scalars().all()
    assert shown["because"] == {"by": "schedule", "planned": "2026-12-25T09:00:00+00:00", "late": True}
    assert audit["by_itself"]["late"] is True and actions == ["workflow_start:turned_on"]
