"""PRD-320 US-107 and US-108: the routes, who may use each, and our own path from start to finish."""
from __future__ import annotations

import uuid
from datetime import timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import workflow_definitions, workflow_rules, workflow_runs
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import BoardTask
from services.workflow_engine import examples
from tests.helpers_prd320 import FACTS, PASSED, flow
from tests.test_prd320_w1_approvals import PATH, approve
from tests.test_prd320_w1_checks import SQUASHED, hub  # noqa: F401  (a fixture)
from tests.test_prd320_w1_engine import WAIT

pytest_plugins = ("tests.helpers_prd320",)

FILE = flow("  - {id: rest, title: Rest, wait: {for: 1h}}\n")


class Site:
    """The routers, called by one person or thing at a time."""

    def __init__(self, world):
        self.world, self.ctx = world, None
        app = FastAPI()
        app.include_router(workflow_definitions.router)
        app.include_router(workflow_runs.router)
        app.include_router(workflow_rules.router)
        app.dependency_overrides[get_request_context_hybrid] = lambda: self.ctx

        def session():
            with world.sessions() as db:
                yield db
        app.dependency_overrides[get_db] = session
        self.client = TestClient(app)

    def be(self, who, lane="session"):
        """``who`` is one of the world's people, signed in as ``core.auth.session_lane`` does it."""
        claims = {"source": "auth_session", "user_id": self.world.people[who]} if lane == "session" else {}
        self.ctx = RequestContext(workspace_id=self.world.id, auth_type=lane, user=UserContext(
            id=self.world.email(who), email=self.world.email(who), system_role="user", raw_claims=claims))
        return self

    def __call__(self, method, path, expect=200, **given):
        said = self.client.request(method, f"/api/{path}", **({"json": given} if method != "GET" else {"params": given}))
        assert said.status_code == expect, said.text
        return said.json()

    def says(self, method, path, expect, **given):
        return self(method, path, expect, **given)["detail"]


@pytest.fixture
def site(world):
    return Site(world).be("editor")


def test_a_workflow_is_saved_read_changed_and_archived(site):
    made = site("POST", "workflow-definitions", 201, source=FILE, note="First")
    one = f"workflow-definitions/{made['id']}"
    read = site("GET", one)
    assert (read["source"], read["version"], read["versions"][0]["saved_by"]) == (FILE, 1, "Editor")
    assert [card["title"] for card in read["picture"]["cards"]] == ["Rest"]
    later = FILE.replace("1h", "2h")
    assert site("POST", f"{one}/versions", 201, source=later, based_on=1)["version"] == 2
    assert "Version 2 was saved after" in site.says("POST", f"{one}/versions", 409, source=FILE.replace("1h", "3h"), based_on=1)
    assert site("GET", one, version=1)["source"] == FILE and site("GET", one)["source"] == later
    assert site("POST", f"{one}/archive")["archived"] and site("GET", "workflow-definitions")["workflows"] == []
    assert "archived" in site.says("POST", f"{one}/runs", 422, facts=FACTS)
    site("POST", f"{one}/restore")
    assert [row["name"] for row in site("GET", "workflow-definitions")["workflows"]] == ["live"]


def test_a_wrong_file_is_refused_with_its_line(site):
    bad = FILE.replace("wait:", "wiat:")
    assert "line 7" in site.says("POST", "workflow-definitions", 422, source=bad)
    drawn = site("POST", "workflow-definitions/picture", source=bad)
    assert drawn["picture"] is None and drawn["problem"]["line"] == 7
    assert site("POST", "workflow-definitions/picture", source=FILE)["picture"]["cards"]


def test_files_are_loaded_after_a_look(site):
    files = [{"path": "workflows/live.yaml", "source": FILE}]
    assert site("POST", "workflow-definitions/load", files=files) == {"good": True, "saved": False, "files": [
        {"path": "workflows/live.yaml", "name": "live", "result": "new", "version": 1, "error": None, "line": None, "id": None, "waits": False, "runs": None}]}
    assert site("GET", "workflow-definitions")["workflows"] == []
    assert site("POST", "workflow-definitions/load", files=files, dry_run=False)["saved"]
    assert len(site("GET", "workflow-definitions")["workflows"]) == 1


def test_a_run_is_started_answered_and_stopped(site, world):
    made = site("POST", "workflow-definitions", 201, source=flow(PATH))
    assert "a second person" in site.says("POST", f"workflow-definitions/{made['id']}/runs", 422, facts=FACTS)
    assert "You wrote this version" in site.says("POST", f"workflow-definitions/{made['id']}/versions/1/let-run", 409)
    site.be("admin2")("POST", f"workflow-definitions/{made['id']}/versions/1/let-run")
    started = site.be("editor")("POST", f"workflow-definitions/{made['id']}/runs", 201, facts=FACTS)
    run, run_id = f"workflow-runs/{started['id']}", uuid.UUID(started["id"])
    world.go(run_id)
    seen = site("GET", run)
    card, = seen["cards"]
    assert (card["yours"], card["why_not"], card["from"]) == (False, "This is for an owner or admin.", "an owner or admin")
    assert card["covers"][0]["inputs"] == [{"label": "repo", "value": "acme/shop"}, {"label": "number", "value": 12}]
    assert "owner or admin" in site.says("POST", f"{run}/cards/{card['id']}/answer", 403, answer="yes")

    site.be("admin")
    assert site("GET", run)["cards"][0]["yours"]
    site("POST", f"{run}/cards/{card['id']}/answer", answer="yes", reason="Tested it")
    assert "already answered" in site.says("POST", f"{run}/cards/{card['id']}/answer", 409, answer="yes")
    assert world.go(run_id).state == "finished"
    done = site("GET", run)
    assert done["steps"]["approve"]["approvals"][0]["by"] == "Admin" and done["steps"]["approve"]["approvals"][0]["reason"] == "Tested it"
    assert done["changed"] == ["Merge pull request 12 in acme/shop"] and done["cards"] == []
    assert "ended" in site.says("POST", f"{run}/stop", 409)


def test_pause_resume_and_stop(site, world):
    run_id = world.start(WAIT)
    run = f"workflow-runs/{run_id}"
    world.go(run_id)
    assert site("POST", f"{run}/pause")["state"] == "paused"
    assert "not running" in site.says("POST", f"{run}/pause", 409)
    assert site("POST", f"{run}/resume")["state"] == "running"
    stopped = site("POST", f"{run}/stop")
    assert (stopped["state"], stopped["outcome"]) == ("stopped", "Stopped by Editor")


def test_the_oldest_wait_comes_first(site, world):
    first, second = world.start(PATH), world.start(PATH)
    world.go(second)
    world.later = timedelta(minutes=1)
    world.go(first)
    assert [row["id"] for row in site("GET", "workflow-runs")["runs"]] == [str(second), str(first)]
    site("POST", f"workflow-runs/{second}/stop")
    assert [row["id"] for row in site("GET", "workflow-runs", state="ended")["runs"]] == [str(second)]


WRITES = [
    ("workflow-definitions", {"source": FILE}), ("workflow-definitions/load", {"files": [{"path": "a", "source": FILE}]}),
    ("workflow-definitions/{id}/versions", {"source": FILE, "based_on": 1}), ("workflow-definitions/{id}/versions/1/let-run", {}), ("workflow-definitions/{id}/archive", {}),
    ("workflow-definitions/{id}/restore", {}), ("workflow-definitions/{id}/runs", {"facts": FACTS}),
    ("workflow-runs/{run}/pause", {}), ("workflow-runs/{run}/resume", {}), ("workflow-runs/{run}/stop", {}),
    ("workflow-runs/{run}/cards/{card}/answer", {"answer": "yes"}), ("workflow-runs/{run}/cards/{card}/take-back", {}),
    ("workflow-runs/{run}/cards/{card}/stand-in", {"person": 1, "reason": "Away"}),
]


@pytest.fixture
def places(world):
    run = world.start(PATH)
    world.go(run)
    return {"id": world.run(run).definition_id, "run": run, "card": world.cards(run, "approve")[0].id}


@pytest.mark.parametrize("path, given", WRITES)
def test_only_a_person_writes(site, places, path, given):
    """On a local install a call with no sign-in is the owner's everywhere else, and an agent's own request looks the same."""
    assert "Only a person" in site.be("owner", "anonymous").says("POST", path.format(**places), 403, **given)


@pytest.mark.parametrize("edition, what", [("local", "LOCAL_REMOTE_ACCESS=paired"), ("saas", "Sign in")])
def test_a_caller_nobody_knows_is_told_first_and_how_to_change_it(site, places, monkeypatch, edition, what):
    from config import config

    assert site("GET", "workflow-definitions")["only_looking"] is None
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    site.be("owner", "anonymous")
    assert what in site("GET", "workflow-definitions")["only_looking"]
    assert what in site("GET", f"workflow-runs/{places['run']}")["cards"][0]["why_not"]


@pytest.mark.parametrize("path, given", [one for one in WRITES if "/cards/" not in one[0]])
def test_a_viewer_neither_saves_nor_starts(site, places, path, given):
    assert "Permission denied" in site.be("viewer").says("POST", path.format(**places), 403, **given)


@pytest.mark.parametrize("path, given", WRITES)
def test_a_stranger_does_nothing(site, places, path, given):
    site.be("stranger")("POST", path.format(**places), 403, **given)


def test_a_named_viewer_answers_their_card(site, world):
    run = world.start(approve(sources=f"[person:{world.email('viewer')}]"))
    world.go(run)
    card = world.cards(run, "approve")[0].id
    assert site.be("viewer")("GET", f"workflow-runs/{run}")["cards"][0]["yours"]
    site("POST", f"workflow-runs/{run}/cards/{card}/answer", answer="yes")
    assert world.go(run).state == "finished"


def test_a_card_is_answered_on_its_own_run_only(site, world):
    one, other = world.start(PATH), world.start(PATH)
    world.go(one)
    card = world.cards(one, "approve")[0].id
    assert "no such card" in site.be("admin").says("POST", f"workflow-runs/{other}/cards/{card}/answer", 404, answer="yes")


def test_a_finished_run_opens_the_same_after_its_mission_is_gone(site, world):
    world.outside.answers = [PASSED]
    run = world.start(PATH)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    was = site("GET", f"workflow-runs/{run}")
    with world.sessions() as db:  # what the Missions tick does to a finished Mission after 30 days
        db.execute(text("DELETE FROM orchestration_runs WHERE id = :id"), {"id": world.run(run).mission_id})
        db.commit()
    now = site("GET", f"workflow-runs/{run}")
    assert now.pop("mission_id") is None and was.pop("mission_id") and now == was


# --- US-108: our own path ---------------------------------------------------------------------------------------------------

@pytest.fixture
def ours(site, world, hub):  # noqa: F811  (the fixture above)
    """``change-to-live``, saved from the example and started on a ticket."""
    offered = next(one for one in site("GET", "workflow-definitions")["examples"] if one["name"] == "change-to-live")
    made = site("POST", "workflow-definitions", 201, source=offered["source"])
    with world.sessions() as db:
        ticket = BoardTask(workspace_id=world.id, title="Add a till", status="inbox")
        db.add(ticket)
        db.commit()
        number = f"#{ticket.workspace_seq:04d}"
    site.be("admin2")("POST", f"workflow-definitions/{made['id']}/versions/1/let-run")
    run = site.be("editor")("POST", f"workflow-definitions/{made['id']}/runs", 201, facts={"repo": "acme/shop", "pull": 12, "ticket": number})
    return uuid.UUID(run["id"])


def test_a_change_goes_live_from_start_to_finish(site, world, hub, ours):  # noqa: F811
    hub.tests = [("in_progress", None)]
    assert world.go(ours).waits[0]["why"] and world.steps(ours) == {"tests": "waiting"}
    hub.tests, world.later = [("completed", "success")], timedelta(minutes=5)
    world.go(ours)
    world.agent_ends(ours, '{"risk": "low", "findings": "Reads well"}')
    world.go(ours)
    card, = site.be("admin")("GET", f"workflow-runs/{ours}")["cards"]
    assert card["covers"][0]["says"] == f"Merge pull request 12 in acme/shop into main, at commit {'a' * 40}"
    assert {"label": "findings", "value": "Reads well"} in card["found"][1]["found"]
    site("POST", f"workflow-runs/{ours}/cards/{card['id']}/answer", answer="yes")
    assert world.go(ours).state == "finished" and len(hub.merges) == 1
    assert world.step(ours, "merge")["answer"] == {"merged_as": SQUASHED} and world.step(ours, "close")["answer"] == {"status": "closed"}


def test_tests_that_fail_end_it_with_no_merge(world, hub, ours):  # noqa: F811
    hub.tests = [("completed", "failure")]
    ended = world.go(ours)
    assert ended.state == "failed" and hub.merges == [] and "tests: failed" in ended.outcome
    assert "review" not in world.steps(ours) or world.steps(ours)["review"] != "done"


def test_every_example_can_be_saved(site):
    for one in examples.offered():
        site("POST", "workflow-definitions", 201, source=one["source"])


def test_what_a_person_enters_is_asked_for_and_shown_in_the_files_order(site, world):
    run = world.start("  - {id: send, title: Send it, people: [role:editor], does: Send it, gives: {sent-to: number, all: yes/no}}\n"
                      "  - {id: next, title: Next, after: [send], people: [role:editor], does: Look}\n")
    world.go(run)
    card, = site("GET", f"workflow-runs/{run}")["cards"]
    assert [part["label"] for part in card["gives"]] == ["sent to", "all"]
    site("POST", f"workflow-runs/{run}/cards/{card['id']}/answer", answer="done", values={"sent-to": 3, "all": True})
    world.go(run)
    assert [part["label"] for part in site("GET", f"workflow-runs/{run}")["steps"]["send"]["found"]] == ["sent to", "all"]


def test_an_approval_that_needs_two_is_one_card_that_says_so(site, world):
    run = world.start(approve(more="        count: 2\n"))
    world.go(run)
    card, = site.be("admin")("GET", f"workflow-runs/{run}")["cards"]
    assert card["still_needed"] == 2
    site("POST", f"workflow-runs/{run}/cards/{card['id']}/answer", answer="yes")
    assert site.be("admin2")("GET", f"workflow-runs/{run}")["cards"][0]["still_needed"] == 1


def test_a_yes_that_was_taken_back_says_by_whom(site, world):
    run = world.start(approve(sources="[role:editor]") + "  - {id: rest, title: Rest, after: [approve], wait: {for: 2h}}\n", by="owner")
    world.go(run)
    card = world.answer(run, "approve", "editor")
    world.go(run)
    world.take_back(card, "admin")
    yes, = site("GET", f"workflow-runs/{run}")["steps"]["approve"]["approvals"]
    assert yes["taken_back"]["by"] == "Admin" and yes["taken_back"]["at"]
