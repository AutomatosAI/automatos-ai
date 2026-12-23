"""PRD-294 Wave 2 (US-203, US-205; §4.5, D13, D18): a prompt's test runs through their routes, and Make live
knowing the test.

* The router serves exactly four routes, each a plain ``def`` calling ``_require_admin(ctx`` first; a key or a
  person who is not a system admin gets the prompts routes' 403 on each, and no run is started.
* Starting a run answers 202 at once with the run ``queued``, started by the admin's ``users.id``, and queues one
  job of the runner's kind keyed by the run, in the same transaction. A second start while it is queued is 409.
* A run that cannot start is refused with 422 and one sentence: no live version, the live version itself, no
  cases, more cases than the cap, a model that is not usable.
* Runs are listed newest first and read one by one with their results; a run of another prompt is 404; a run
  left running past ``RUN_STALE_AFTER`` reads as failed, saying why.
* The estimate counts the model calls and names both models; with no earlier finished run on the same model
  it gives no cost and says so, with some it is their average cost per case times the cases.
* Make live of an untested draft goes live, its change row and audit row saying "without a test"; after a
  finished run the audit row names that run. The answer and the version list carry the latest run.
* Every contract's model setting has a reader; the planner's prompt runs on ``PLANNER_MODEL``.

Postgres (``tests/helpers_prd294_prompts.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import inspect
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import admin_prompt_runs, admin_prompts
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm.call_map import Route
from core.models.system_prompts import (
    RUN_DONE,
    RUN_FAILED,
    RUN_QUEUED,
    RUN_RUNNING,
    SystemPromptTestCase,
    SystemPromptTestRun,
)
from core.services import prompt_run_reads, prompt_test_route, prompt_test_runs
from core.services.prompt_contracts import CONTRACTS
from core.services.prompt_contracts.case_input import case_input_keys
from core.services.prompt_test_route import CallArgs
from core.services.prompt_test_runner import RUN_KIND
from tests.helpers_prd294_prompts import (  # noqa: F401 - fixtures used by name
    BASE, REASON, SLUG, audit_rows, changes, clerk_ctx, db_session, filled, person, settle, stored_prompt,
    version_id,
)

ROUTES = {
    ("GET", f"{BASE}/{{prompt_id}}/runs/estimate"), ("POST", f"{BASE}/{{prompt_id}}/runs"),
    ("GET", f"{BASE}/{{prompt_id}}/runs"), ("GET", f"{BASE}/{{prompt_id}}/runs/{{run_id}}"),
}


@pytest.fixture(scope="module")
def job_table(test_engine):
    """``jobs.jobs`` in the test database (made when it predates it)."""
    from core.models.jobs import Job

    Job.__table__.create(test_engine, checkfirst=True)


@pytest.fixture
def api(db_session, seed_workspace, monkeypatch, job_table):  # noqa: F811
    """Both prompts routers, called by a system admin signed in with Clerk; every model route is usable."""
    workspace_id = uuid.UUID(seed_workspace())
    admin = person(db_session)
    settle(db_session)
    monkeypatch.setattr(prompt_test_runs, "call_args", lambda slug, db, ws: CallArgs("planner", None, "model-a"))
    monkeypatch.setattr(prompt_test_runs, "judge_args", lambda: CallArgs("orchestrator", "openai", "judge-model"))
    monkeypatch.setattr(prompt_test_runs, "where_it_goes",
                        lambda args: Route(args.provider or "openai", args.model, "on"))
    state = NS(db=db_session, ws=workspace_id, admin=admin, ctx=clerk_ctx(workspace_id, admin))
    app = FastAPI()
    app.include_router(admin_prompts.router)
    app.include_router(admin_prompt_runs.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: state.ctx
    app.dependency_overrides[get_db] = lambda: db_session
    state.client = TestClient(app)
    yield state


def _prompt(api, *expectations):
    """The prompt with version 1 live and version 2 a draft, and one case per expectation (None: a text check)."""
    prompt = stored_prompt(api.db, versions=[(filled(), "active"), (filled(extra=" Be brief."), "draft")])
    values = {key: f"An example {key}" for key in case_input_keys(SLUG)}
    for index, expectation in enumerate(expectations):
        api.db.add(SystemPromptTestCase(prompt_id=prompt.id, name=f"Case {index + 1}", input=values,
                                        must_contain=["Scout"], expectation=expectation))
        api.db.flush()
    settle(api.db)
    return prompt


def _draft(api, prompt) -> str:
    return version_id(api.db, prompt.id, 2)


def _run_row(api, prompt, state, started_at=None, **values):
    run = SystemPromptTestRun(prompt_id=prompt.id, draft_version_id=uuid.UUID(_draft(api, prompt)),
                              live_version_id=uuid.UUID(version_id(api.db, prompt.id, 1)), route_service="planner",
                              route_provider="openai", route_model="model-a", state=state,
                              started_at=started_at or datetime.utcnow(), **values)
    api.db.add(run)
    api.db.flush()
    settle(api.db)
    return run


def _runs(api, prompt_id) -> list:
    api.db.expire_all()
    return api.db.query(SystemPromptTestRun).filter(SystemPromptTestRun.prompt_id == prompt_id).all()


def _jobs(api, run_id) -> list:
    return [tuple(row) for row in api.db.execute(text(
        "SELECT kind, idempotency_key FROM jobs.jobs WHERE idempotency_key = :k"), {"k": str(run_id)})]


def _key(api):
    principal = UserContext(id="service", email="service@example.invalid", system_role="super_admin")
    return RequestContext(workspace_id=api.ws, user=principal, auth_type="api_key", api_key_id="env")


def test_the_router_serves_exactly_these_routes_each_a_plain_def_checking_first():
    routes = [route for route in admin_prompt_runs.router.routes if isinstance(route, APIRoute)]
    assert {(method, route.path) for route in routes for method in route.methods} == ROUTES
    for route in routes:
        assert not inspect.iscoroutinefunction(route.endpoint), route.path
        assert "_require_admin(ctx" in inspect.getsource(route.endpoint), route.path


@pytest.mark.parametrize("caller", ["api key", "member"])
def test_every_route_refuses_a_key_or_a_person_who_is_not_an_admin(api, caller):
    prompt = _prompt(api, None)
    run = _run_row(api, prompt, RUN_DONE)
    api.ctx = _key(api) if caller == "api key" else clerk_ctx(api.ws, person(api.db, role="user"))
    settle(api.db)
    root = f"{BASE}/{prompt.id}/runs"
    for resp in (api.client.get(f"{root}/estimate", params={"version_id": _draft(api, prompt)}),
                 api.client.post(root, json={"version_id": _draft(api, prompt)}),
                 api.client.get(root), api.client.get(f"{root}/{run.id}")):
        assert (resp.status_code, resp.json()) == (403, {"detail": admin_prompts.ADMIN_REQUIRED}), resp.request.url
    assert [r.id for r in _runs(api, prompt.id)] == [run.id]


def test_a_start_answers_at_once_with_a_queued_run_and_its_job_and_a_second_start_is_refused(api):
    prompt = _prompt(api, None, "It names Scout.")
    resp = api.client.post(f"{BASE}/{prompt.id}/runs", json={"version_id": _draft(api, prompt)})
    assert resp.status_code == 202, resp.text
    started = resp.json()
    assert (started["state"], started["started_by"], started["draft_version_number"],
            started["live_version_number"], started["route"]) == (
        RUN_QUEUED, api.admin.pk, 2, 1, {"service": "planner", "provider": "openai", "model": "model-a"})
    assert _jobs(api, started["id"]) == [(RUN_KIND, started["id"])]

    again = api.client.post(f"{BASE}/{prompt.id}/runs", json={"version_id": _draft(api, prompt)})
    assert (again.status_code, again.json()) == (409, {"detail": prompt_test_runs.ALREADY_RUNNING})
    assert len(_runs(api, prompt.id)) == 1


def _refusal(api, prompt, version_number):
    resp = api.client.post(f"{BASE}/{prompt.id}/runs", json={"version_id": version_id(api.db, prompt.id, version_number)})
    assert resp.status_code == 422, resp.text
    assert _runs(api, prompt.id) == []
    return resp.json()["detail"]


def test_a_run_that_cannot_start_is_refused_with_one_sentence(api, monkeypatch):
    prompt = _prompt(api, None, None)
    assert _refusal(api, prompt, 1) == prompt_test_runs.IS_THE_LIVE_VERSION
    monkeypatch.setattr(prompt_test_runs, "MAX_CASES_PER_RUN", 1)
    assert _refusal(api, prompt, 2) == prompt_test_runs.TOO_MANY_CASES.format(cap=1, count=2)
    monkeypatch.setattr(prompt_test_runs, "MAX_CASES_PER_RUN", 25)
    monkeypatch.setattr(prompt_test_runs, "where_it_goes", lambda args: Route(None, None, "not_set"))
    assert _refusal(api, prompt, 2) == prompt_test_runs.MODEL_NOT_USABLE

    no_cases = stored_prompt(api.db, slug="task-decomposer", versions=[(filled("task-decomposer"), "active"),
                                                                       (filled("task-decomposer", " New"), "draft")])
    settle(api.db)
    assert _refusal(api, no_cases, 2) == prompt_test_runs.NO_CASES
    no_live = stored_prompt(api.db, slug="mission-replanner", versions=[(filled("mission-replanner"), "draft")])
    settle(api.db)
    assert _refusal(api, no_live, 1) == prompt_test_runs.NO_LIVE_VERSION


def test_runs_are_listed_newest_first_read_with_results_and_a_stopped_one_reads_failed(api):
    prompt = _prompt(api, None)
    old = _run_row(api, prompt, RUN_RUNNING, started_at=datetime.utcnow() - prompt_run_reads.RUN_STALE_AFTER
                   - timedelta(minutes=1))
    done = _run_row(api, prompt, RUN_DONE, results=[{"case_id": "c", "name": "Case 1", "changed": True}],
                    cases_run=1, answers_changed=1, total_cost=0.02)
    listed = api.client.get(f"{BASE}/{prompt.id}/runs").json()
    assert [(r["id"], r["state"]) for r in listed] == [(str(done.id), RUN_DONE), (str(old.id), RUN_FAILED)]
    assert listed[1]["error"] == prompt_run_reads.STOPPED and "results" not in listed[0]

    read = api.client.get(f"{BASE}/{prompt.id}/runs/{done.id}").json()
    assert (read["results"], read["total_cost"], read["cases_run"]) == (
        [{"case_id": "c", "name": "Case 1", "changed": True}], 0.02, 1)
    other = stored_prompt(api.db, slug="task-decomposer")
    settle(api.db)
    assert api.client.get(f"{BASE}/{other.id}/runs/{done.id}").status_code == 404


def test_the_estimate_counts_calls_and_gives_a_cost_only_from_earlier_runs_on_the_same_model(api):
    prompt = _prompt(api, None, "It names Scout.", "It is short.")
    params = {"version_id": _draft(api, prompt)}
    first = api.client.get(f"{BASE}/{prompt.id}/runs/estimate", params=params).json()
    assert (first["cases"], first["answer_calls"], first["judge_calls"], first["model_calls"]) == (3, 6, 4, 10)
    assert (first["estimated_cost"], first["runs_used"]) == (None, 0) and "no cost is given" in first["basis"]
    assert (first["route"]["model"], first["judge_route"]["model"]) == ("model-a", "judge-model")

    _run_row(api, prompt, RUN_DONE, cases_run=2, total_cost=0.04)  # 0.02 a case
    elsewhere = _run_row(api, prompt, RUN_DONE, cases_run=1, total_cost=9.0)
    api.db.query(SystemPromptTestRun).filter(SystemPromptTestRun.id == elsewhere.id).update(
        {SystemPromptTestRun.route_model: "another-model"}, synchronize_session=False)
    settle(api.db)
    second = api.client.get(f"{BASE}/{prompt.id}/runs/estimate", params=params).json()
    assert (second["runs_used"], second["estimated_cost"]) == (1, pytest.approx(0.06))


def test_make_live_of_an_untested_draft_is_recorded_without_a_test(api):
    prompt = _prompt(api, None)
    resp = api.client.post(f"{BASE}/{prompt.id}/versions/{_draft(api, prompt)}/activate", json={"reason": REASON})
    assert resp.status_code == 200, resp.text
    assert resp.json()["latest_run"] is None
    [change] = changes(api.db, prompt.id)
    assert change.without_test is True
    [row] = audit_rows(api.db, prompt.id)
    assert (row.details["without_test"], row.details["test_run_id"]) == (True, None)
    listed = api.client.get(f"{BASE}/{prompt.id}/changes").json()
    assert listed[0]["without_test"] is True


def test_make_live_after_a_finished_run_names_it_and_the_versions_carry_their_latest_run(api):
    prompt = _prompt(api, None)
    _run_row(api, prompt, RUN_FAILED, started_at=datetime.utcnow() - timedelta(minutes=5))
    done = _run_row(api, prompt, RUN_DONE, cases_run=1, draft_passed=1, live_failed=1)
    versions = api.client.get(f"{BASE}/{prompt.id}/versions").json()
    assert [(v["version_number"], (v["latest_run"] or {}).get("id")) for v in versions] == [(2, str(done.id)), (1, None)]

    resp = api.client.post(f"{BASE}/{prompt.id}/versions/{_draft(api, prompt)}/activate", json={"reason": REASON})
    assert resp.status_code == 200, resp.text
    latest = resp.json()["latest_run"]
    assert (latest["id"], latest["state"], latest["draft_passed"], latest["live_failed"]) == (str(done.id), RUN_DONE,
                                                                                              1, 1)
    [change] = changes(api.db, prompt.id)
    [row] = audit_rows(api.db, prompt.id)
    assert change.without_test is False
    assert (row.details["without_test"], row.details["test_run_id"]) == (False, str(done.id))


def test_every_contracts_model_setting_has_a_reader_and_the_planner_runs_on_its_model():
    settings = {contract.route.model_setting for contract in CONTRACTS.values()} - {None}
    assert settings <= set(prompt_test_route.RESOLVERS)
    assert prompt_test_route.call_args("task-decomposer", None, None) == CallArgs(
        "planner", None, config.PLANNER_MODEL or None)
    assert prompt_test_route.call_args("workspace-digest", None, None) == CallArgs("digest")
