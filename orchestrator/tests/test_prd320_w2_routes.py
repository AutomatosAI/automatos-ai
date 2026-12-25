"""PRD-320 US-201, US-205 and US-206: the routes of drafts, who may use each, and what if."""
from __future__ import annotations

import uuid
from dataclasses import replace

import pytest
from sqlalchemy import text

from api import workflow_drafts
from services.workflow_engine import drafts
from tests.helpers_prd320 import FACTS, flow
from tests.test_prd320_w1_routes import Site

pytest_plugins = ("tests.helpers_prd320",)

FILE = flow("""  - {id: approve, title: Approve it, approval: [{from: [role:admin], count: 2}]}   # both of them
  - {id: merge, title: Merge it, after: [approve], check: test.merge, with: {repo: "${repo}", number: "${pull}"}}
""")
COUNT = ["steps", 0, "approval", 0, "count"]


@pytest.fixture
def site(world):
    there = Site(world).be("editor")
    there.client.app.include_router(workflow_drafts.router)
    return there


@pytest.fixture
def made(site):
    return site("POST", "workflow-definitions", 201, source=FILE)["id"]


def test_an_edit_on_the_picture_is_a_draft_until_it_is_saved(site, made):
    one = f"workflow-definitions/{made}"
    assert COUNT in [edit["path"] for edit in site("GET", one)["edits"]["approve"]]
    draft = site("POST", "workflow-drafts", 201, workflow=made, based_on=1, edits=[{"path": COUNT, "value": 1}])
    assert draft["source"] == FILE.replace("count: 2", "count: 1") and draft["warnings"] and not draft["by_auto"]
    assert site("GET", one)["version"] == 1 and [row["id"] for row in site("GET", one)["drafts"]] == [draft["id"]]
    again = site("POST", "workflow-drafts", 201, draft=draft["id"], edits=[{"path": ["title"], "value": "Go live"}])
    assert [row["id"] for row in site("GET", "workflow-drafts")["drafts"]] == [again["id"]]
    assert "newer draft" in site.says("POST", f"workflow-drafts/{draft['id']}/save", 409)
    assert site("POST", f"workflow-drafts/{again['id']}/save", 201) == {"id": made, "version": 2}
    now = site("GET", one)
    assert (now["title"], now["source"], now["drafts"]) == ("Go live", again["source"], [])
    assert site("GET", f"workflow-drafts/{again['id']}")["edits"] == {}


def test_a_draft_that_auto_wrote_stays_marked_as_auto_s(site, made, world):
    with world.sessions() as db:
        first = drafts.make(db, world.id, FILE.replace("count: 2", "count: 1"), made_for=world.people["editor"], by_auto=True, definition_id=uuid.UUID(made))
        db.commit()
        again = site("POST", "workflow-drafts", 201, draft=str(first.id), edits=[{"path": ["title"], "value": "Go live"}])
    assert again["by_auto"]
    site("POST", f"workflow-drafts/{again['id']}/save", 201)
    with world.sessions() as db:
        kept, = db.execute(text("SELECT details FROM audit_logs WHERE workspace_id = :ws AND action = 'workflow:saved' ORDER BY id DESC LIMIT 1"), {"ws": world.id}).one()
    assert kept["written_by"] == "auto"


def test_what_cannot_be_edited_is_refused(site, made):
    for path, value, expect in ((["steps", 0, "id"], "x", 422), (COUNT, "two", 422), (COUNT, 0, 422), (["steps", 9, "title"], "x", 422)):
        site("POST", "workflow-drafts", expect, workflow=made, based_on=1, edits=[{"path": path, "value": value}])
    site("POST", "workflow-drafts", 404, edits=[{"path": COUNT, "value": 1}])
    assert site("GET", "workflow-drafts")["drafts"] == []


def test_an_edit_of_an_old_version_is_refused(site, made):
    site("POST", f"workflow-definitions/{made}/versions", 201, source=FILE.replace("count: 2", "count: 3"), based_on=1)
    assert "version 2" in site.says("POST", "workflow-drafts", 409, workflow=made, based_on=1, edits=[{"path": COUNT, "value": 1}])


def test_only_a_person_who_may_change_workflows_makes_saves_or_throws_away(site, made):
    draft = site("POST", "workflow-drafts", 201, workflow=made, based_on=1, edits=[{"path": COUNT, "value": 1}])["id"]
    for who, lane in (("viewer", "session"), ("editor", "api_key")):
        site.be(who, lane)
        site("POST", "workflow-drafts", 403, workflow=made, based_on=1, edits=[{"path": COUNT, "value": 1}])
        site("POST", f"workflow-drafts/{draft}/save", 403)
        site("POST", f"workflow-drafts/{draft}/throw-away", 403)
    site.be("viewer")
    assert site("GET", f"workflow-drafts/{draft}")["state"] == "open"
    site.be("editor")
    assert site("POST", f"workflow-drafts/{draft}/throw-away")["state"] == "thrown_away"


def test_another_workspace_is_not_reached(site, made):
    draft = site("POST", "workflow-drafts", 201, workflow=made, based_on=1, edits=[{"path": COUNT, "value": 1}])["id"]
    site.ctx = replace(site.ctx, workspace_id=uuid.uuid4())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("core.auth.workspace_permission.resolve_workspace_role", lambda *a, **k: "owner")
        site("GET", f"workflow-drafts/{draft}", 404)
        site("POST", f"workflow-drafts/{draft}/save", 404)
        site("POST", "workflow-drafts", 404, workflow=made, edits=[{"path": COUNT, "value": 1}])


def test_the_path_shown_is_the_path_that_a_run_takes(site, world, notices):
    steps = """  - {id: small, title: Small, when: {fact: pull, under: 10}, wait: {for: 1s}}
  - {id: big, title: Big, when: {fact: pull, at_least: 10}, tell: [role:owner], says: Big one}
  - {id: rest, title: Rest, after: [small, big], wait: {for: 1h}}
"""
    for pull in (3, 10, 12):
        shown = site("POST", "workflow-definitions/path", source=flow(steps), given={"pull": pull})
        run_id = world.start(steps, facts={**FACTS, "pull": pull})
        world.go(run_id)
        assert [one for one, state in world.steps(run_id).items() if state == "off"] == [one for one in ("small", "big", "rest") if one not in shown["ran"]]
    assert site("POST", "workflow-definitions/path", source=flow(steps), given={})["questions"][0]["label"] == "pull"
