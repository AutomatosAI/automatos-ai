"""The first check without a commit, the repositories of a workspace, and Auto's way to the front page."""
from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import pdlc_apps, workspace_github
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.composio import client as composio_client, gate
from core.database.database import get_db
from modules.tools.discovery.handlers_pdlc_concierge import PDLC_CONCIERGE_HANDLERS
from services import native_github
from services.workflow_engine.checks.base import CheckFailed, NoAnswer
from tests.helpers_pdlc_words import COMMIT, Place, bell, db_session, tests_said as suite

FIXTURES = (bell, db_session)  # Used here by name.
SECRET = "Bad credentials for ghs_secret at 10.0.0.1"


@pytest.fixture(autouse=True)
def _local(bell, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


@pytest.fixture
def place(db_session):
    return Place(db_session)


def _client(place, router, who="admin"):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides.update({
        get_db: lambda: place.db, get_request_context_hybrid: place.client(who).app.dependency_overrides[get_request_context_hybrid]})
    return TestClient(app)


# --- the first check --------------------------------------------------------------------------------------------------------------

@pytest.fixture
def checks(monkeypatch):
    """What the app's check was asked for, and what GitHub says that the newest commit is."""
    seen = {"commits": [], "newest": (True, COMMIT)}

    async def newest(_workspace, _owner, _name, branch):
        seen["branch"] = branch
        if isinstance(seen["newest"], Exception):
            raise seen["newest"]
        return seen["newest"]

    async def run(_db, *, commit, **_rest):
        seen["commits"].append(commit)
        return suite("passed")

    monkeypatch.setattr(pdlc_apps, "_fetch_branch_head_raw", newest)
    monkeypatch.setattr(pdlc_apps, "execute_app_check", run)
    monkeypatch.setattr(pdlc_apps, "record_baseline_and_audit", lambda _db, *, run_id, commit, row, **_rest: _record(row, run_id, commit))
    return seen


def _record(row, run_id, commit):
    row.main_baseline = {"run_id": str(run_id), "commit": commit, "outcome": "passed"}
    return row.main_baseline


@pytest.mark.parametrize("body", [{}, {"commit": None}])
def test_without_a_commit_the_newest_of_the_default_branch_is_checked(place, checks, body):
    answer = _client(place, pdlc_apps.router).post(f"/api/v1/pdlc/apps/{place.app.id}/baseline", json=body)
    assert answer.status_code == 200, answer.text
    assert (answer.json()["commit"], checks["commits"], checks["branch"]) == (COMMIT, [COMMIT], "main")
    again = _client(place, pdlc_apps.router).post(
        f"/api/v1/pdlc/apps/{place.app.id}/baseline", json={"commit": answer.json()["commit"], "run_id": answer.json()["run_id"]}).json()
    assert (again["status"], again["commit"], len(checks["commits"])) == ("completed", COMMIT, 1)


@pytest.mark.parametrize(("newest", "words"), [
    (CheckFailed("GitHub is not connected: ghs_secret"), "GitHub is not connected."), (NoAnswer(SECRET), "GitHub did not answer."),
    ((False, None), "GitHub has no branch 'main' in this repository."),
])
def test_why_the_newest_commit_is_not_known_is_said_in_words(place, checks, newest, words):
    checks["newest"] = newest
    answer = _client(place, pdlc_apps.router).post(f"/api/v1/pdlc/apps/{place.app.id}/baseline", json={})
    assert answer.status_code == 422 and answer.json()["detail"].startswith(words)
    assert "secret" not in answer.text and checks["commits"] == []


def test_a_commit_that_is_sent_keeps_its_rules_and_a_run_needs_its_commit(place, checks):
    client, where = _client(place, pdlc_apps.router), f"/api/v1/pdlc/apps/{place.app.id}/baseline"
    assert client.post(where, json={"commit": "abc"}).status_code == 422
    assert client.post(where, json={"commit": "z" * 40}).status_code == 400
    assert client.post(where, json={"run_id": "11111111-1111-4111-8111-111111111111"}).status_code == 422
    assert client.post(where, json={"commit": "3" * 40}).json()["commit"] == "3" * 40
    assert "branch" not in checks
    assert _client(place, pdlc_apps.router, "viewer").post(where, json={}).status_code == 403


# --- the repositories -----------------------------------------------------------------------------------------------------------------

def _repos(place):
    return _client(place, workspace_github.router).get(f"/api/workspaces/{place.workspace.id}/github/repos")


def test_the_repositories_name_the_account_of_the_github_app(place, monkeypatch):
    async def listed(*_args, **_rest):
        return [{"name": "portal", "full_name": "acme/portal"}]

    monkeypatch.setattr(native_github, "find_workspace_github_app", lambda *_a: (object(), {}))
    monkeypatch.setattr(native_github, "list_installation_repos", listed)
    assert _repos(place).json()["account"] == "acme"


def test_no_raw_error_of_github_reaches_the_reader(place, monkeypatch):
    async def broken(*_args, **_rest):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(native_github, "find_workspace_github_app", lambda *_a: (object(), {}))
    monkeypatch.setattr(native_github, "list_installation_repos", broken)
    answer = _repos(place)
    assert (answer.status_code, answer.json()["detail"]) == (502, workspace_github._CANNOT_LIST)

    says = {"success": False, "error": SECRET}
    monkeypatch.setattr(native_github, "find_workspace_github_app", lambda *_a: None)
    monkeypatch.setattr(gate, "composio_allowed", lambda: True)
    monkeypatch.setattr(workspace_github, "_get_entity_id", lambda *_a: "entity")
    monkeypatch.setattr(composio_client, "get_composio_client", lambda: type("Client", (), {"execute_action": lambda *_a, **_k: says})())
    answer = _repos(place)
    assert (answer.status_code, answer.json()["detail"]) == (502, workspace_github._CANNOT_LIST)
    says["error"] = "ConnectedAccountNotFound: x"
    assert _repos(place).status_code == 424
    says.update(success=True, data={"data": {"repositories": [{"full_name": "someone/else"}]}})
    assert (_repos(place).status_code, _repos(place).json()["account"]) == (200, None)


# --- Auto ---------------------------------------------------------------------------------------------------------------------------------

def test_auto_gives_the_same_front_page_to_the_same_person_and_nothing_to_others(place, db_session):
    place.check(waits=True)
    ask = PDLC_CONCIERGE_HANDLERS["platform_pdlc_home"]

    def asked(person):
        return asyncio.run(ask(db_session, place.workspace.id, {"_driving_user_id": person.id}))

    seen = asked(place.people["bob"])
    assert seen.pop("success") is True
    assert seen == place.client("bob").get("/api/v1/pdlc/home").json() and seen["waiting_total"] == 1
    assert asked(Place(db_session, "Other").people["admin"])["error_code"] == "not_allowed"
