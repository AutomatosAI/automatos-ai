"""PRD-294 Wave 2 (US-201, §4.5): a prompt's test cases, listed, added, edited and deleted by a system admin.

* The router serves exactly four routes, each a plain ``def`` calling ``_require_admin(ctx`` first; a key (API
  or SDK) or a person who is not a system admin gets the prompts routes' 403 on each, and nothing changes.
* An admin adds a case (stored with their ``users.id``), lists it, replaces it and deletes it.
* A case's input names exactly the keys the prompt takes (``case_input_keys``): a key outside them or one left
  out is refused with 422 and the sentence naming the keys it takes, and nothing is stored. A section of
  Auto's prompt takes the chat message only.
* A case with no check, or a name over its size, is refused (422); a name another case holds is a conflict.
* A starter case can be edited and deleted. Deleted, it stays deleted: the seed does not write it again on a
  later run, edited or renamed it is not rewritten, and its name is free for a new case.
"""
from __future__ import annotations

import inspect
import uuid
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from api import admin_prompt_cases, admin_prompts
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.system_prompts import CASE_NAME_MAX_CHARS, CASE_NEEDS_A_CHECK, SystemPromptTestCase
from core.seeds.prompt_test_cases.case import StarterCase
from core.seeds.seed_prompt_test_cases import seed_prompt_test_cases
from core.services.prompt_cases import NAME_TAKEN
from core.services.prompt_contracts.case_input import case_input_keys, case_input_refusal
from tests.helpers_prd294_prompts import (  # noqa: F401 - fixtures used by name
    BASE, SLUG, clerk_ctx, db_session, person, settle, stored_prompt,
)

AUTO_SECTION = "auto-plan-mode"
INPUT = {key: f"An example {key}" for key in sorted(case_input_keys(SLUG))}
BODY = {"name": "Names the agent", "input": INPUT, "must_contain": ["Scout"], "must_not_contain": [],
        "expectation": None}
ROUTES = {
    ("GET", f"{BASE}/{{prompt_id}}/cases"), ("POST", f"{BASE}/{{prompt_id}}/cases"),
    ("PUT", f"{BASE}/{{prompt_id}}/cases/{{case_id}}"), ("DELETE", f"{BASE}/{{prompt_id}}/cases/{{case_id}}"),
}


@pytest.fixture
def api(db_session, seed_workspace):  # noqa: F811
    """The case routes, called by a system admin signed in with Clerk; ``api.ctx`` can be swapped."""
    workspace_id = uuid.UUID(seed_workspace())
    admin = person(db_session)
    settle(db_session)
    state = NS(db=db_session, ws=workspace_id, admin=admin, ctx=clerk_ctx(workspace_id, admin))
    app = FastAPI()
    app.include_router(admin_prompt_cases.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: state.ctx
    app.dependency_overrides[get_db] = lambda: db_session
    state.client = TestClient(app)
    yield state


def _rows(db, prompt_id) -> list:
    db.expire_all()
    return db.query(SystemPromptTestCase).filter(SystemPromptTestCase.prompt_id == prompt_id).all()


def _key(auth_type):
    def _ctx(api):
        principal = UserContext(id="service", email="service@example.invalid", system_role="super_admin")
        return RequestContext(workspace_id=api.ws, user=principal, auth_type=auth_type, api_key_id="env")
    return _ctx


CALLERS = {
    "api key": _key("api_key"),
    "sdk key": _key("sdk_key"),
    "member": lambda api: clerk_ctx(api.ws, person(api.db, role="user")),
}


def test_the_router_serves_exactly_these_routes_each_a_plain_def_checking_first():
    routes = [route for route in admin_prompt_cases.router.routes if isinstance(route, APIRoute)]
    assert {(method, route.path) for route in routes for method in route.methods} == ROUTES
    for route in routes:
        assert not inspect.iscoroutinefunction(route.endpoint), route.path
        assert "_require_admin(ctx" in inspect.getsource(route.endpoint), route.path


@pytest.mark.parametrize("caller", list(CALLERS))
def test_every_route_refuses_a_key_or_a_person_who_is_not_an_admin(api, caller):
    prompt = stored_prompt(api.db)
    settle(api.db)
    added = api.client.post(f"{BASE}/{prompt.id}/cases", json=BODY).json()
    api.ctx = CALLERS[caller](api)
    settle(api.db)
    root = f"{BASE}/{prompt.id}/cases"
    for resp in (api.client.get(root), api.client.post(root, json={**BODY, "name": "Another"}),
                 api.client.put(f"{root}/{added['id']}", json={**BODY, "must_contain": ["Quill"]}),
                 api.client.delete(f"{root}/{added['id']}")):
        assert (resp.status_code, resp.json()) == (403, {"detail": admin_prompts.ADMIN_REQUIRED}), resp.request.url
    assert [(row.name, row.must_contain) for row in _rows(api.db, prompt.id)] == [("Names the agent", ["Scout"])]


def test_an_admin_adds_lists_replaces_and_deletes_a_case(api):
    prompt = stored_prompt(api.db)
    settle(api.db)
    root = f"{BASE}/{prompt.id}/cases"

    added = api.client.post(root, json=BODY)
    assert added.status_code == 201, added.text
    case = added.json()
    assert (case["name"], case["input"], case["must_contain"], case["seeded"], case["created_by"]) == (
        "Names the agent", INPUT, ["Scout"], False, api.admin.pk)
    assert [c["id"] for c in api.client.get(root).json()] == [case["id"]]

    edited = api.client.put(f"{root}/{case['id']}", json={**BODY, "must_contain": [], "expectation": "It names Scout."})
    assert edited.status_code == 200, edited.text
    assert (edited.json()["must_contain"], edited.json()["expectation"]) == ([], "It names Scout.")

    assert api.client.delete(f"{root}/{case['id']}").status_code == 204
    assert api.client.get(root).json() == [] and _rows(api.db, prompt.id) == []
    assert api.client.delete(f"{root}/{case['id']}").status_code == 404


@pytest.mark.parametrize("change", ["an unknown key", "a key left out"])
def test_an_input_that_does_not_fit_the_prompt_is_refused_naming_the_keys_it_takes(api, change):
    prompt = stored_prompt(api.db)
    settle(api.db)
    given = {**INPUT, "message": "Hello"} if change == "an unknown key" else {k: v for k, v in INPUT.items()
                                                                              if k != "task"}
    resp = api.client.post(f"{BASE}/{prompt.id}/cases", json={**BODY, "input": given})
    sentence = case_input_refusal(SLUG, given)
    assert (resp.status_code, resp.json()) == (422, {"detail": sentence})
    assert ("message" if change == "an unknown key" else "leaves out task") in sentence
    assert sentence.endswith(f"It takes {', '.join(sorted(INPUT))}.")
    assert _rows(api.db, prompt.id) == []


def test_an_edit_is_checked_as_an_addition_is(api):
    prompt = stored_prompt(api.db)
    settle(api.db)
    case = api.client.post(f"{BASE}/{prompt.id}/cases", json=BODY).json()
    resp = api.client.put(f"{BASE}/{prompt.id}/cases/{case['id']}", json={**BODY, "input": {"message": "Hi"}})
    assert resp.status_code == 422
    assert [row.input for row in _rows(api.db, prompt.id)] == [INPUT]


def test_a_section_of_autos_prompt_takes_the_chat_message_only(api):
    prompt = stored_prompt(api.db, slug=AUTO_SECTION)
    settle(api.db)
    root = f"{BASE}/{prompt.id}/cases"
    chat = {**BODY, "input": {"message": "Plan the spring newsletter before you send anything."}}
    assert api.client.post(root, json=chat).status_code == 201
    resp = api.client.post(root, json={**chat, "name": "With a goal", "input": {**chat["input"], "goal": "x"}})
    assert (resp.status_code, resp.json()["detail"]) == (422, case_input_refusal(AUTO_SECTION, ["message", "goal"]))
    assert resp.json()["detail"].endswith("It takes message.")


def test_a_case_with_no_check_or_too_long_a_name_is_refused_and_a_name_in_use_is_a_conflict(api):
    prompt = stored_prompt(api.db)
    settle(api.db)
    root = f"{BASE}/{prompt.id}/cases"
    no_check = api.client.post(root, json={**BODY, "must_contain": [], "expectation": "  "})
    assert no_check.status_code == 422 and CASE_NEEDS_A_CHECK in no_check.text
    long_name = api.client.post(root, json={**BODY, "name": "x" * (CASE_NAME_MAX_CHARS + 1)})
    assert long_name.status_code == 422
    assert api.client.post(root, json=BODY).status_code == 201
    clash = api.client.post(root, json=BODY)
    assert (clash.status_code, clash.json()) == (409, {"detail": NAME_TAKEN})
    assert len(_rows(api.db, prompt.id)) == 1


def test_a_deleted_starter_case_stays_deleted_and_an_edited_one_is_never_rewritten(api):
    prompt = stored_prompt(api.db)
    starters = {SLUG: (StarterCase(name="Seeded", input=INPUT, must_contain=("Scout",)),)}
    assert seed_prompt_test_cases(api.db, starters).created == 1
    root = f"{BASE}/{prompt.id}/cases"
    [seeded] = api.client.get(root).json()
    assert (seeded["name"], seeded["seeded"], seeded["created_by"]) == ("Seeded", True, None)

    renamed = api.client.put(f"{root}/{seeded['id']}", json={**BODY, "name": "Renamed"}).json()
    assert (renamed["name"], renamed["seeded"]) == ("Renamed", True)
    assert seed_prompt_test_cases(api.db, starters).created == 0
    assert [c["name"] for c in api.client.get(root).json()] == ["Renamed"]

    assert api.client.delete(f"{root}/{seeded['id']}").status_code == 204
    assert api.client.get(root).json() == []
    assert seed_prompt_test_cases(api.db, starters).created == 0
    assert api.client.get(root).json() == []
    [kept] = _rows(api.db, prompt.id)
    assert kept.deleted_at is not None and kept.seeded_as == "Seeded"

    assert api.client.post(root, json={**BODY, "name": "Renamed"}).status_code == 201
