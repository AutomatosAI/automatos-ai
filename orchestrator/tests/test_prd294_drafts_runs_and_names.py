"""PRD-294 (§4.4, §4.5): deleting a draft under test, starting a run under the prompt's lock, a prompt that does
not exist, a change that loses a race, and who made each version, change and run, by name.

* A draft whose test run is queued or running cannot be deleted (409, one sentence); once the run has ended, or
  stopped long ago and is closed, it can, and its runs go with it.
* A start locks the prompt before it reads the live version; an insert clash on the one-active-run index is
  "already being tested", a draft gone meanwhile is "not found", and any other clash is not dressed as either.
* Every list route of a prompt that does not exist answers 404: versions, cases, changes, compare, runs.
* Saving a draft, and Make live, that lose a race in the database (the IntegrityError forced) answer 409 with one
  sentence and change nothing: no version, no change row, no audit row; the live version stays live.
* Versions, changes and runs answer the display name of the person who made them, null when the system made
  them or the person no longer exists; a list's names are read in one query.

Postgres (``tests/helpers_prd294_prompts.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from api import admin_prompt_cases, admin_prompt_runs, admin_prompts
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm.call_map import Route
from core.models.system_prompts import (
    RUN_DONE,
    RUN_ONE_ACTIVE_INDEX,
    RUN_QUEUED,
    RUN_RUNNING,
    SystemPromptChange,
    SystemPromptTestCase,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from core.services import prompt_run_reads, prompt_test_runs, prompt_versions
from core.services.prompt_contracts.case_input import case_input_keys
from core.services.prompt_test_route import CallArgs
from tests.helpers_prd294_prompts import (  # noqa: F401 - fixtures used by name
    BASE, REASON, SLUG, audit_rows, changes, clerk_ctx, db_session, filled, person, settle, stored_prompt,
    version_id, versions,
)

ADMIN_NAME = "Ana Silva"
GONE_USER = 2_000_000_000  # a users.id no row holds


@pytest.fixture(scope="module")
def job_table(test_engine):
    """``jobs.jobs`` in the test database (made when it predates it)."""
    from core.models.jobs import Job

    Job.__table__.create(test_engine, checkfirst=True)


@pytest.fixture
def api(db_session, seed_workspace, monkeypatch, job_table):  # noqa: F811
    """The three prompts routers, called by a system admin named ``ADMIN_NAME``; every model route is usable."""
    workspace_id = uuid.UUID(seed_workspace())
    admin = person(db_session)
    db_session.execute(text("UPDATE users SET name = :n WHERE id = :i"), {"n": ADMIN_NAME, "i": admin.pk})
    settle(db_session)
    monkeypatch.setattr(prompt_test_runs, "call_args", lambda slug, db, ws: CallArgs("planner", None, "model-a"))
    monkeypatch.setattr(prompt_test_runs, "where_it_goes", lambda args: Route("openai", args.model, "on"))
    state = NS(db=db_session, ws=workspace_id, admin=admin, ctx=clerk_ctx(workspace_id, admin))
    app = FastAPI()
    for router in (admin_prompts.router, admin_prompt_cases.router, admin_prompt_runs.router):
        app.include_router(router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: state.ctx
    app.dependency_overrides[get_db] = lambda: db_session
    state.client = TestClient(app)
    yield state


def _prompt(api, cases: int = 1):
    """The prompt with version 1 live and version 2 a draft, and ``cases`` text-check cases."""
    prompt = stored_prompt(api.db, versions=[(filled(), "active"), (filled(extra=" Be brief."), "draft")])
    values = {key: f"An example {key}" for key in case_input_keys(SLUG)}
    for index in range(cases):
        api.db.add(SystemPromptTestCase(prompt_id=prompt.id, name=f"Case {index + 1}", input=values,
                                        must_contain=["Scout"]))
        api.db.flush()
    settle(api.db)
    return prompt


def _run_row(api, prompt, state, started_by=None, started_at=None):
    run = SystemPromptTestRun(prompt_id=prompt.id, draft_version_id=uuid.UUID(version_id(api.db, prompt.id, 2)),
                              live_version_id=uuid.UUID(version_id(api.db, prompt.id, 1)), route_service="planner",
                              route_provider="openai", route_model="model-a", state=state, started_by=started_by,
                              started_at=started_at or datetime.utcnow())
    api.db.add(run)
    api.db.flush()
    settle(api.db)
    return run


def _runs(api, prompt_id) -> list:
    api.db.expire_all()
    return api.db.query(SystemPromptTestRun).filter(SystemPromptTestRun.prompt_id == prompt_id).all()


def _delete_draft(api, prompt):
    return api.client.delete(f"{BASE}/{prompt.id}/versions/{version_id(api.db, prompt.id, 2)}")


def _clash(constraint: str) -> IntegrityError:
    return IntegrityError("INSERT", {}, NS(diag=NS(constraint_name=constraint)))


def _clash_on_flush(api, monkeypatch, pending_type, constraint: str = "a_unique_index") -> None:
    """The session's flush raises an IntegrityError on ``constraint`` while a ``pending_type`` row is pending."""
    real_flush = api.db.flush

    def flush(*args, **kwargs):
        if any(isinstance(row, pending_type) for row in api.db.new):
            raise _clash(constraint)
        return real_flush(*args, **kwargs)

    monkeypatch.setattr(api.db, "flush", flush)


# --------------------------------------------------------------------------- deleting a draft under test


@pytest.mark.parametrize("state", [RUN_QUEUED, RUN_RUNNING])
def test_a_draft_being_tested_cannot_be_deleted(api, state):
    prompt = _prompt(api)
    run = _run_row(api, prompt, state)

    resp = _delete_draft(api, prompt)

    assert (resp.status_code, resp.json()) == (409, {"detail": prompt_versions.DRAFT_BEING_TESTED})
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]
    assert [r.id for r in _runs(api, prompt.id)] == [run.id]


@pytest.mark.parametrize("ended", ["done", "stopped long ago"])
def test_a_draft_whose_run_has_ended_is_deleted_with_its_runs(api, ended):
    prompt = _prompt(api)
    if ended == "done":
        _run_row(api, prompt, RUN_DONE)
    else:
        _run_row(api, prompt, RUN_RUNNING,
                 started_at=datetime.utcnow() - prompt_run_reads.RUN_STALE_AFTER - timedelta(minutes=1))

    assert _delete_draft(api, prompt).status_code == 204
    assert versions(api.db, prompt.id) == [(1, "active")] and _runs(api, prompt.id) == []


# --------------------------------------------------------------------------- starting a run


def test_a_start_locks_the_prompt_before_it_reads_the_live_version(api, monkeypatch):
    prompt = _prompt(api)
    events = []
    real_find, real_ready = prompt_test_runs.find_prompt, prompt_test_runs.ready_run

    def find(db, prompt_id, *, lock=False):
        events.append(("find", lock))
        return real_find(db, prompt_id, lock=lock)

    def ready(*args, **kwargs):
        events.append(("ready", None))
        return real_ready(*args, **kwargs)

    monkeypatch.setattr(prompt_test_runs, "find_prompt", find)
    monkeypatch.setattr(prompt_test_runs, "ready_run", ready)

    resp = api.client.post(f"{BASE}/{prompt.id}/runs", json={"version_id": version_id(api.db, prompt.id, 2)})

    assert resp.status_code == 202, resp.text
    assert events.index(("find", True)) < events.index(("ready", None)), events


def test_an_insert_clash_on_the_one_active_run_index_is_already_running(api, monkeypatch):
    prompt = _prompt(api)
    _clash_on_flush(api, monkeypatch, SystemPromptTestRun, RUN_ONE_ACTIVE_INDEX)

    resp = api.client.post(f"{BASE}/{prompt.id}/runs", json={"version_id": version_id(api.db, prompt.id, 2)})

    assert (resp.status_code, resp.json()) == (409, {"detail": prompt_test_runs.ALREADY_RUNNING})
    assert _runs(api, prompt.id) == []


def test_any_other_insert_clash_is_not_reported_as_already_running(api, monkeypatch):
    prompt = _prompt(api)
    _clash_on_flush(api, monkeypatch, SystemPromptTestRun, "system_prompt_test_runs_some_check")

    with pytest.raises(IntegrityError):
        api.client.post(f"{BASE}/{prompt.id}/runs", json={"version_id": version_id(api.db, prompt.id, 2)})


def test_a_clash_is_read_by_its_index_and_a_draft_gone_meanwhile_is_not_found():
    gone, kept = NS(get=lambda model, key: None), NS(get=lambda model, key: object())
    draft = uuid.uuid4()

    running = prompt_test_runs._clash_refusal(kept, _clash(RUN_ONE_ACTIVE_INDEX), draft)
    vanished = prompt_test_runs._clash_refusal(gone, _clash("system_prompt_test_runs_draft_version_id_fkey"), draft)

    assert (running.status_code, running.message) == (409, prompt_test_runs.ALREADY_RUNNING)
    assert (vanished.status_code, vanished.message) == (404, prompt_versions.VERSION_NOT_FOUND)
    assert prompt_test_runs._clash_refusal(kept, _clash("another_index"), draft) is None


# --------------------------------------------------------------------------- a prompt that does not exist


@pytest.mark.parametrize("path", ["versions", "cases", "changes", "compare", "runs"])
def test_every_list_route_of_a_prompt_that_does_not_exist_is_404(api, path):
    resp = api.client.get(f"{BASE}/{uuid.uuid4()}/{path}")

    assert (resp.status_code, resp.json()) == (404, {"detail": prompt_versions.PROMPT_NOT_FOUND})


# --------------------------------------------------------------------------- a change that loses a race


def test_a_save_that_loses_a_race_answers_409_and_stores_nothing(api, monkeypatch):
    prompt = _prompt(api)
    _clash_on_flush(api, monkeypatch, SystemPromptVersion)

    resp = api.client.post(f"{BASE}/{prompt.id}/versions", json={"content": filled(extra=" Again."),
                                                                  "change_note": "try"})

    assert (resp.status_code, resp.json()) == (409, {"detail": prompt_versions.CONCURRENT_CHANGE})
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]


def test_a_make_live_that_loses_a_race_answers_409_and_changes_nothing(api, monkeypatch):
    prompt = _prompt(api)
    _clash_on_flush(api, monkeypatch, SystemPromptChange)

    resp = api.client.post(f"{BASE}/{prompt.id}/versions/{version_id(api.db, prompt.id, 2)}/activate",
                           json={"reason": REASON})

    assert (resp.status_code, resp.json()) == (409, {"detail": prompt_versions.CONCURRENT_CHANGE})
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]
    assert changes(api.db, prompt.id) == [] and audit_rows(api.db, prompt.id) == []


# --------------------------------------------------------------------------- who, by name


def test_a_saved_version_and_a_made_change_answer_the_persons_name_and_the_systems_null(api):
    prompt = _prompt(api)
    saved = api.client.post(f"{BASE}/{prompt.id}/versions", json={"content": filled(extra=" Again."),
                                                                   "change_note": "try"}).json()
    assert (saved["created_by"], saved["created_by_name"]) == (str(api.admin.pk), ADMIN_NAME)

    made = api.client.post(f"{BASE}/{prompt.id}/versions/{saved['id']}/activate", json={"reason": REASON})
    assert made.json()["created_by_name"] == ADMIN_NAME
    api.db.add(SystemPromptChange(prompt_id=prompt.id, to_version=1, from_version=None, action="reset",
                                  reason="On upgrade", made_by=None, made_at=datetime.utcnow() - timedelta(days=1)))
    api.db.add(SystemPromptChange(prompt_id=prompt.id, to_version=1, from_version=None, action="make_live",
                                  reason="Gone", made_by=GONE_USER, made_at=datetime.utcnow() - timedelta(days=2)))
    settle(api.db)

    listed = api.client.get(f"{BASE}/{prompt.id}/changes").json()
    assert [(c["made_by"], c["made_by_name"]) for c in listed] == [
        (api.admin.pk, ADMIN_NAME), (None, None), (GONE_USER, None)]
    by_number = {v["version_number"]: v for v in api.client.get(f"{BASE}/{prompt.id}/versions").json()}
    assert (by_number[1]["created_by"], by_number[1]["created_by_name"]) == ("system", None)
    assert by_number[3]["created_by_name"] == ADMIN_NAME


def test_a_run_answers_the_name_of_the_person_who_started_it(api):
    prompt = _prompt(api)
    started = api.client.post(f"{BASE}/{prompt.id}/runs", json={"version_id": version_id(api.db, prompt.id, 2)})
    assert started.status_code == 202, started.text
    run_id = started.json()["id"]
    assert started.json()["started_by_name"] == ADMIN_NAME
    api.db.query(SystemPromptTestRun).filter(SystemPromptTestRun.id == uuid.UUID(run_id)).update(
        {SystemPromptTestRun.state: RUN_DONE}, synchronize_session=False)
    _run_row(api, prompt, RUN_DONE, started_by=None, started_at=datetime.utcnow() - timedelta(hours=1))

    assert api.client.get(f"{BASE}/{prompt.id}/runs/{run_id}").json()["started_by_name"] == ADMIN_NAME
    assert [r["started_by_name"] for r in api.client.get(f"{BASE}/{prompt.id}/runs").json()] == [ADMIN_NAME, None]
    draft = next(v for v in api.client.get(f"{BASE}/{prompt.id}/versions").json() if v["version_number"] == 2)
    assert draft["latest_run"]["started_by_name"] == ADMIN_NAME


def test_a_list_reads_its_names_in_one_query(api, monkeypatch):
    prompt = _prompt(api)
    others = [person(api.db) for _ in range(3)]
    for number, someone in enumerate(others, start=3):
        api.db.add(SystemPromptVersion(prompt_id=prompt.id, version_number=number, content=filled(extra=f" {number}"),
                                       status="archived", created_by=str(someone.pk)))
        api.db.flush()
        _run_row(api, prompt, RUN_DONE, started_by=someone.pk,
                 started_at=datetime.utcnow() - timedelta(minutes=number))
    calls = []
    real_names_of = admin_prompts.names_of

    def counted(db, user_ids, agent_ids):
        calls.append(sorted(user_ids))
        return real_names_of(db, user_ids, agent_ids)

    monkeypatch.setattr(admin_prompts, "names_of", counted)

    listed = api.client.get(f"{BASE}/{prompt.id}/versions").json()
    assert len(listed) == 5 and calls == [sorted(someone.pk for someone in others)]
    calls.clear()
    assert len(api.client.get(f"{BASE}/{prompt.id}/runs").json()) == 3 and len(calls) == 1
