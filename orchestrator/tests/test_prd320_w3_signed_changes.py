"""PRD-320 US-306: a step that asks for a change which people sign (PRD-316), and waits until the Executor says how it went."""
from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from sqlalchemy import text

from services.workflow_engine import calls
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
    world.answer(run_id, "scale", "admin", "happened", values={})
    assert world.go(run_id).state == "finished" and len(changes(world)) == 1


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
