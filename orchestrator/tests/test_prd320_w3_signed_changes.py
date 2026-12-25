"""PRD-320 US-306: a step that asks for a change which people sign (PRD-316), and waits until the Executor says how it went."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from services.workflow_engine import calls, views
from services.workflow_engine.checks import checks_here
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.picture import draw
from tests.helpers_prd316 import CHANGES, EXECUTOR, Board, template
from tests.helpers_prd320 import flow

pytest_plugins = ("tests.helpers_prd320",)

SCALE = """  - id: scale
    title: Scale it up
%s    check: change.signed
    with:
      executor: """ + EXECUTOR + """
      template: scale-service
      values: [{name: replicas, value: "6"}, {name: service, value: "${repo}"}, {name: tag, value: v1.2}]
      resource: acme/payments
      paths: [deploy/api.yaml]
      pass_if: "< 0.01"
      window_seconds: 600
      could_break: Payments could run out of database connections
"""
FLOW = SCALE % ""
FACTS = {"repo": "payments-api", "pull": 12}


class Signers(Board):
    """The people and the Executor of PRD-316, in the workspace of this file's runs."""

    def __init__(self, world, db, monkeypatch) -> None:
        self.db, self._patch, self.told, self.ws, self._rows_of_its_own = db, monkeypatch, [], world.id, 0
        self._stand_in_for_the_notice()
        self.api_key = self._server_key(self.ws)
        self.owner, self.second = self.person("owner"), self.person("owner")


@pytest.fixture
def signers(world, monkeypatch):
    with world.sessions() as db:
        made = Signers(world, db, monkeypatch)
        made.register(made.owner, made.second)
        made.introduce(made.owner, made.second, templates=[template(risk="medium")])
        yield made
        db.rollback()
        people = [made.owner.pk, made.second.pk]
        for table in ("change_proposals", "approver_keys", "workspace_members"):
            db.execute(text(f"DELETE FROM {table} WHERE workspace_id = :ws AND {'true' if table != 'workspace_members' else 'user_id = ANY(:people)'}"),
                       {"ws": world.id, **({"people": people} if table == "workspace_members" else {})})
        db.execute(text("DELETE FROM users WHERE id = ANY(:people)"), {"people": people})
        db.commit()


def changes(world):
    with world.sessions() as db:
        return [tuple(row) for row in db.execute(text(
            "SELECT id::text, state, asked, asked_by_user FROM change_proposals WHERE workspace_id = :ws ORDER BY created_at"), {"ws": world.id})]


def asked(world, signers, steps=FLOW, by="editor"):
    """A run that has asked for its change, and the change."""
    run_id = world.start(steps, by=by, facts=FACTS)
    world.go(run_id)
    [(change, *_)] = changes(world)
    signers.db.expire_all()
    return run_id, change


def look_later(world, run_id, minutes=1):
    world.later += timedelta(minutes=minutes)
    return world.go(run_id)


def signed(world, signers):
    run_id, change = asked(world, signers)
    assert signers.draft(change, "medium").status_code == 200
    assert signers.sign(signers.owner, change).status_code == 200
    signers.work()  # the Executor collects it
    return run_id, change


def test_it_is_asked_for_once_in_the_name_of_whoever_started_the_run(world, signers):
    run_id, change = asked(world, signers)
    run = look_later(world, run_id)
    [(_, state, wanted, by)] = changes(world)
    assert (state, by, wanted["option"]) == ("requested", world.people["editor"], "scale")
    assert wanted["params"] == {"replicas": 6, "service": "payments-api", "tag": "v1.2"} and wanted["window_seconds"] == 600
    assert run.state == "running" and run.waits[0]["why"] == f"Waiting for the Executor {EXECUTOR} to write out the change"


def test_the_run_goes_on_only_when_the_change_is_made_and_checked(world, signers):
    run_id, change = asked(world, signers)
    signers.draft(change, "medium")
    assert "Waiting for people to sign the change on ticket" in look_later(world, run_id).waits[0]["why"]
    since = world.run(run_id).waits[0]["since"]
    signers.sign(signers.owner, change)
    signers.work()
    for status, why in (("applying", "is making the change"), ("applied", "its check is running")):
        assert signers.report(change, status).status_code == 200
        waits = look_later(world, run_id).waits[0]
        assert why in waits["why"] and waits["since"] == since
    signers.report(change, "verified")
    assert look_later(world, run_id).state == "finished"
    assert len(changes(world)) == 1


@pytest.mark.parametrize("reports, why", [
    (["refused"], "The Executor refused the change. The target moved"),
    (["applying", "applied", "rolling_back", "rolled_back"], "The change was made, and put back again. The target moved"),
])
def test_what_the_executor_ends_ends_the_step_with_its_reason(world, signers, reports, why):
    run_id, change = signed(world, signers)
    for status in reports:
        assert signers.report(change, status, detail="The target moved.").status_code == 200
    run = look_later(world, run_id)
    assert (run.state, world.step(run_id, "scale")["why"]) == ("failed", why)
    assert len(changes(world)) == 1


def test_one_that_nobody_signs_runs_out(world, signers):
    run_id, change = asked(world, signers)
    signers.draft(change, "medium")
    signers.db.execute(text("UPDATE approval_grants SET expires_at = now() - interval '1 minute' WHERE workspace_id = :ws"), {"ws": world.id})
    signers.db.commit()
    run = look_later(world, run_id)
    assert run.state == "failed" and world.step(run_id, "scale")["why"].startswith("Nobody signed this change in time")


def test_one_that_is_declined_ends_the_step(world, signers):
    run_id, change = asked(world, signers)
    signers.draft(change, "medium")
    assert signers.client(signers.owner).post(f"{CHANGES}/{change}/decline").status_code == 200
    run = look_later(world, run_id)
    assert run.state == "failed" and world.step(run_id, "scale")["why"] == "Declined. Nothing was applied"


@pytest.mark.parametrize("status, left", [("rollback_blocked", "could not be put back"), (None, "The time ran out after the Executor had collected the approval")])
def test_when_nobody_can_tell_whether_it_is_there_a_person_looks(world, signers, status, left):
    run_id, change = signed(world, signers)
    if status:
        for each in ("applying", "applied", "rolling_back", status):
            signers.report(change, each)
    else:
        signers.db.execute(text("UPDATE change_proposals SET approval_ends_at = 1 WHERE id = :id"), {"id": change})
        signers.db.commit()
    run = look_later(world, run_id)
    [card] = world.cards(run_id, "scale")
    assert run.state == "running" and card.details["sort"] == "ask" and left in card.details["error"]
    world.answer(run_id, "scale", "admin", "happened", values={"change": change, "signed-by": "the owner"})
    assert world.go(run_id).state == "finished" and len(changes(world)) == 1


def test_a_paused_run_asks_for_no_new_change_when_the_last_one_did_not_happen(world, signers):
    run_id, change = signed(world, signers)
    for each in ("applying", "applied", "rolling_back", "rollback_blocked"):
        signers.report(change, each)
    look_later(world, run_id)
    world.control("pause", run_id)
    world.answer(run_id, "scale", "admin", "did_not")
    assert look_later(world, run_id, minutes=4).state == "paused" and len(changes(world)) == 1
    world.control("resume", run_id)
    world.go(run_id)
    assert len(changes(world)) == 2


def test_a_number_written_with_a_nought_is_the_same_change(world, signers):
    run_id, _ = asked(world, signers, FLOW.replace('"6"', '"06"'))
    assert changes(world)[0][2]["params"]["replicas"] == 6
    look_later(world, run_id)
    assert world.step(run_id, "scale")["why"].startswith("Waiting for the Executor") and len(changes(world)) == 1


def test_a_stop_while_it_is_being_asked_for_takes_it_back_at_once(world, signers):
    run_id = world.start(FLOW, facts=FACTS)
    [claim] = world.look(run_id).claims
    world.control("stop", run_id)
    world.look(run_id)
    world.make(claim)
    world.go(run_id)
    assert [state for _, state, *_ in changes(world)] == ["declined"]


def test_a_worker_that_dies_before_it_is_saved_asks_for_no_second_one(world, signers):
    run_id = world.start(FLOW, facts=FACTS)
    [claim] = world.look(run_id).claims
    assert asyncio.run(calls.make(claim)).how == "not yet"  # and nobody writes it down
    look_later(world, run_id, minutes=5)
    assert len(changes(world)) == 1


def test_what_became_of_it_is_still_found_out_after_a_stop(world, signers):
    run_id, change = signed(world, signers)
    world.control("stop", run_id)
    look_later(world, run_id)
    signers.report(change, "applying")
    signers.report(change, "applied")
    signers.report(change, "verified")
    look_later(world, run_id, minutes=6)
    assert world.run(run_id).state == "stopped" and world.steps(run_id)["scale"] == "done"
    assert world.step(run_id, "scale")["gave"]["change"] == change and world.step(run_id, "scale")["gave"]["signed-by"]


# --- a change that the run does not want any more

def state_of(world, change):
    [found] = [state for one, state, *_ in changes(world) if one == change]
    return found


def test_a_stop_takes_back_what_nobody_has_signed_yet(world, signers):
    run_id, change = asked(world, signers)
    signers.draft(change, "medium")
    look_later(world, run_id)
    world.control("stop", run_id)
    world.go(run_id)
    assert state_of(world, change) == "declined"
    signers.db.expire_all()
    assert signers.read(signers.owner, change)["signing"] is None, "nobody is offered it any more"
    step = world.step(run_id, "scale")
    assert (step["state"], step["why"]) == ("stopped", "The run ended, and this was not made") and world.run(run_id).look_again_at is None


def test_so_does_a_stop_after_the_signature_and_before_the_executor_has_it(world, signers):
    run_id, change = asked(world, signers)
    signers.draft(change, "medium")
    signers.sign(signers.owner, change)
    world.control("stop", run_id)
    world.go(run_id)
    assert state_of(world, change) == "declined"


WINDOW = "  - {id: night, title: The night window, wait: {for: 1s, no_later_than: \"%s\"}}\n"


def test_a_window_that_closes_while_people_sign_takes_it_back(world, signers):
    ends = datetime.now(timezone.utc) + timedelta(minutes=30)
    run_id = world.start(WINDOW % ends.isoformat() + SCALE % "    after: [night]\n", facts=FACTS)
    world.go(run_id)
    look_later(world, run_id)
    [(change, *_)] = changes(world)
    signers.db.expire_all()
    signers.draft(change, "medium")
    assert look_later(world, run_id, minutes=5).state == "running"
    run = look_later(world, run_id, minutes=40)
    assert run.state == "failed" and state_of(world, change) == "declined"
    assert world.step(run_id, "scale")["why"].startswith("It is too late. The night window ended at")


def test_the_run_is_looked_at_when_the_window_closes_and_when_a_yes_runs_out(world, signers):
    ends = datetime.now(timezone.utc) + timedelta(minutes=180)
    yes = "  - {id: ok, title: Is it fine, approval: [{from: [role:admin]}], valid_for: 2h}\n"
    run_id = world.start(yes + (WINDOW % ends.isoformat()).replace("title: The night window,", "title: The night window, after: [ok],") + SCALE % "    after: [night]\n", facts=FACTS)
    world.go(run_id)
    world.answer(run_id, "ok", "admin")
    world.go(run_id)
    with world.sessions() as db:
        runs_out = db.execute(text("SELECT expires_at FROM approval_grants WHERE workspace_id = :ws AND status = 'granted'"), {"ws": world.id}).scalar()
    look_later(world, run_id)  # the window is open, and the change is asked for
    look_later(world, run_id, minutes=118)
    assert world.run(run_id).look_again_at == runs_out
    assert look_later(world, run_id, minutes=121).state == "failed" and changes(world)[0][1] == "declined"


def test_a_paused_run_says_that_it_can_still_be_signed_and_takes_it_back_in_time(world, signers):
    ends = datetime.now(timezone.utc) + timedelta(minutes=30)
    run_id = world.start(WINDOW % ends.isoformat() + SCALE % "    after: [night]\n", facts=FACTS)
    world.go(run_id)
    look_later(world, run_id)
    [(change, *_)] = changes(world)
    world.control("pause", run_id)
    with world.sessions() as db:
        assert "Scale it up: the change can still be signed and made. Stop the run to take it back" in views.run(db, world.id, run_id, reader=None)["paused_because"]
    assert look_later(world, run_id, minutes=40).state == "paused" and state_of(world, change) == "declined"
    world.control("resume", run_id)
    assert world.go(run_id).state == "failed"


@pytest.mark.parametrize("other", [{"window_seconds": 60}, {"blast_radius": "Nothing"}, {"params": {"replicas": 3, "service": "payments-api", "tag": "v1.2"}}])
def test_another_change_under_the_name_of_the_step_does_not_stand_in_for_it(world, signers, other):
    """Anyone who may ask for changes chooses the ticket and the option. Here even the starter of the run does."""
    from services.changes.asking import Ask, Asker, ask_for_change
    from services.changes.records import utc_now
    run_id = world.start(FLOW, facts=FACTS)
    ticket = signers.db.execute(text("SELECT t.id FROM board_tasks t JOIN workflow_runs r ON r.mission_id = t.orchestration_run_id WHERE r.id = :r"), {"r": run_id}).scalar()
    wanted = {"template": "scale-service", "params": {"replicas": 6, "service": "payments-api", "tag": "v1.2"}, "resource": "acme/payments",
              "paths": ["deploy/api.yaml"], "pass_if": "< 0.01", "window_seconds": 600, "blast_radius": "Payments could run out of database connections"}
    decoy = ask_for_change(signers.db, world.id, Ask(task_id=ticket, option="scale", executor_id=EXECUTOR, **{**wanted, **other}),
                           Asker(user_pk=world.people["editor"]), now=utc_now())
    signers.db.commit()
    signers.db.execute(text("UPDATE change_proposals SET state = 'verified' WHERE id = :id"), {"id": decoy.id})
    signers.db.commit()
    run = world.go(run_id)
    assert run.state == "running" and [state for _, state, *_ in changes(world)] == ["verified", "requested"]


def test_the_longer_people_take_the_less_often_it_is_asked(world, signers):
    run_id, _ = asked(world, signers)
    look_later(world, run_id, minutes=60)
    again = datetime.fromisoformat(world.step(run_id, "scale")["again_at"])
    assert again - (datetime.now(timezone.utc) + world.later) > timedelta(minutes=2)


def test_an_approver_never_asks_for_it_and_a_yes_does_not_stand_in_for_the_signature(world, signers):
    run_id = world.start("  - {id: agree, title: Agree, approval: [{from: [role:admin]}]}\n" + SCALE % "    after: [agree]\n", facts=FACTS)
    world.go(run_id)
    assert changes(world) == []
    world.answer(run_id, "agree", "admin")
    assert world.go(run_id).state == "running"
    [(_, state, _, by)] = changes(world)
    assert (state, by) == ("requested", world.people["editor"])


@pytest.mark.parametrize("was, now, why", [
    (EXECUTOR, "nobody", "There is no Executor called nobody here"),
    ("template: scale-service", "template: drop-table", "The Executor has no template called drop-table"),
    ('value: "6"', "value: six", "replicas must be a whole number from"),
])
def test_what_the_executor_does_not_allow_fails_the_step(world, signers, was, now, why):
    run = world.go(world.start(FLOW.replace(was, now), facts=FACTS))
    assert run.state == "failed" and why in world.step(run.id, "scale")["why"]
    assert changes(world) == []


def test_whoever_started_the_run_has_to_be_allowed_to_ask(world, signers):
    run_id = world.start(FLOW, facts=FACTS)
    world.role("editor", "viewer")
    assert world.go(run_id).state == "failed" and changes(world) == []


# --- the file ------------------------------------------------------------------------------------------------------------------------------

def test_the_picture_says_that_people_sign_it(world):
    with world.sessions() as db:
        here = checks_here(db, world.id)
        [card] = draw(parse(flow(FLOW), here).body, here)["cards"]
        said = [" ".join(part.get("text", part.get("fact", "")) for part in line["parts"]) for line in card["lines"]]
        assert card["changes"] and not card["unapproved"] and any("People sign the exact change on its own card" in line for line in said)
        with pytest.raises(BadWorkflow, match="people sign this change itself"):
            parse(flow(FLOW + "    without_approval: true\n"), here)
