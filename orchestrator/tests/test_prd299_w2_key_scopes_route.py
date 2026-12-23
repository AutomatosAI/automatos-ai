"""PRD-299 US-204 (section 5.8): GET /api/api-keys/scopes, what the key screen offers a server key.

- It answers whoever may list the keys (the same dependency as GET /api/api-keys), and refuses a server key
  and a caller with no credential exactly as that list does.
- Its scopes are core's (``VALID_PERMISSIONS``), each with its words (``core/auth/scope_descriptions.py``);
  under each, exactly the actions ``OFFERED_BY_SCOPE`` opens, with the registry's level, and marked when the
  action waits for a person on a key's call.
- "read everything" and "read and write" hold only scopes of the answer, both hold mcp:connect, and "read
  everything" holds no scope that writes.
- It says whether the MCP route is on, and its path is the MCP router's own.
- The route is in the committed manifest and a parity rule decides it.
"""
from __future__ import annotations

import inspect
import json
import uuid
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.api_keys as api_keys_api
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.scope_descriptions import NOT_ON_THE_KEY_SCREEN, SCOPE_WORDS
from core.auth.scopes import (
    AGENTS_CHAT, APPROVALS_READ, MCP_CONNECT, PLAYBOOKS_EXECUTE, TASKS_READ, TASKS_WRITE, VALID_PERMISSIONS,
)
from core.security.server_key_actions import OFFERED_BY_SCOPE, READ_SUFFIX, WAITS_FOR_A_PERSON, WRITE_SUFFIX
from core.security.server_key_route_actions import LIVE_ON_A_KEYS_CALL
from services import key_scope_choices as choices_mod
from tests.helpers_prd299 import drop_workspace, make_workspace, mint_server_key

ORCH = Path(__file__).resolve().parent.parent
LIST = "/api/api-keys"
SCOPES = "/api/api-keys/scopes"
LEVELS = {"read", "write", "destructive"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = make_workspace(new_session, "prd299-key-screen")
    yield ws
    drop_workspace(new_session, ws)


def _member(ws: str = "00000000-0000-0000-0000-0000000002a9") -> RequestContext:
    user = UserContext(id="clerk-204", clerk_user_id="clerk-204", email="member@example.com", system_role="user")
    return RequestContext(workspace_id=uuid.UUID(ws), user=user, auth_type="clerk")


def _client(ctx=None) -> TestClient:
    """The keys router alone; with ``ctx``, the request's context is that caller's."""
    app = FastAPI()
    app.include_router(api_keys_api.router)
    if ctx is not None:
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app, raise_server_exceptions=False)


def _answer(monkeypatch, enabled: bool = False) -> dict:
    monkeypatch.setattr(config, "MCP_SERVER_ENABLED", enabled)
    response = _client(_member()).get(SCOPES)
    assert response.status_code == 200, response.text
    return response.json()


def _scopes(answer: dict) -> dict:
    return {choice["scope"]: choice for category in answer["categories"] for choice in category["scopes"]}


def _preset(answer: dict, preset_id: str) -> list:
    return next(preset["scopes"] for preset in answer["presets"] if preset["id"] == preset_id)


# --------------------------------------------------------------------------- who may call


def test_the_route_is_plain_def_and_takes_the_key_lists_own_caller():
    route = next(r for r in api_keys_api.router.routes if r.path == SCOPES and "GET" in r.methods)
    listed = next(r for r in api_keys_api.router.routes if r.path == LIST and "GET" in r.methods)
    assert not inspect.iscoroutinefunction(api_keys_api.list_key_scope_choices)
    assert [d.call for d in route.dependant.dependencies] == [get_request_context_hybrid]
    assert get_request_context_hybrid in [d.call for d in listed.dependant.dependencies]
    assert not route.dependencies and not listed.dependencies  # no permission gate on either


def test_a_member_is_answered(monkeypatch):
    answer = _answer(monkeypatch)
    assert answer["categories"] and len(answer["presets"]) == 2
    assert answer["mcp"]["scope"] == MCP_CONNECT


def test_a_server_key_is_refused_as_the_key_list_refuses_it(new_session, workspace):
    key = mint_server_key(new_session, workspace, [MCP_CONNECT, TASKS_READ])["key"]
    client = _client()
    headers = {"Authorization": f"Bearer {key}"}
    listed, offered = client.get(LIST, headers=headers), client.get(SCOPES, headers=headers)
    assert offered.status_code == listed.status_code
    assert offered.status_code in (401, 403)
    assert "categories" not in offered.text


def test_no_credential_is_refused_as_the_key_list_refuses_it(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_AUTH", True)
    client = _client()
    listed, offered = client.get(LIST), client.get(SCOPES)
    assert offered.status_code == listed.status_code == 401


# --------------------------------------------------------------------------- the scopes and what each opens


def test_every_scope_is_one_core_gives_a_key_and_the_screen_offers(monkeypatch):
    answer = _answer(monkeypatch)
    scopes = _scopes(answer)
    assert set(scopes) <= set(VALID_PERMISSIONS)
    assert set(scopes) == set(VALID_PERMISSIONS) - NOT_ON_THE_KEY_SCREEN
    # A category stands where its first scope stands in core's list, and holds its scopes in core's order.
    by_category: dict = {}
    for scope in VALID_PERMISSIONS:
        if scope in scopes:
            by_category.setdefault(scope.split(":", 1)[0], []).append(scope)
    answered = [[choice["scope"] for choice in category["scopes"]] for category in answer["categories"]]
    assert answered == list(by_category.values())
    assert [category["category"] for category in answer["categories"]] == list(by_category)


def test_each_scope_has_its_words_and_its_category(monkeypatch):
    answer = _answer(monkeypatch)
    for category in answer["categories"]:
        for choice in category["scopes"]:
            words = SCOPE_WORDS[choice["scope"]]
            assert (choice["label"], choice["description"]) == (words.label, words.description)
            assert choice["access"] == ("write" if words.writes else "read")
            assert choice["scope"].split(":")[0] == category["category"]
            assert choice["label"].startswith(category["label"])


def test_the_actions_under_each_scope_are_exactly_what_it_opens_over_mcp(monkeypatch):
    for scope, choice in _scopes(_answer(monkeypatch)).items():
        assert [action["name"] for action in choice["actions"]] == list(OFFERED_BY_SCOPE.get(scope, ()))
        for action in choice["actions"]:
            assert action["level"] in LEVELS and action["description"]
            assert "\n" not in action["description"]


def test_an_action_that_waits_for_a_person_is_marked(monkeypatch):
    from modules.tools.discovery.action_registry import get_action_registry

    registry = get_action_registry()
    actions = [action for choice in _scopes(_answer(monkeypatch)).values() for action in choice["actions"]]
    for action in actions:
        definition = registry.get(action["name"])
        waits = ((definition.requires_confirmation or action["name"] in WAITS_FOR_A_PERSON)
                 and action["name"] not in LIVE_ON_A_KEYS_CALL)  # PRD-300: what the owner lets a key's call run
        assert action["waits_for_a_person"] is bool(waits), action["name"]
        assert action["level"] == choices_mod._level(definition.permission_level)
    marked = {action["name"] for action in actions if action["waits_for_a_person"]}
    assert WAITS_FOR_A_PERSON <= marked
    assert any(registry.get(name).requires_confirmation for name in marked - WAITS_FOR_A_PERSON)


def test_the_route_tools_under_a_scope_are_those_it_opens(monkeypatch):
    from services.mcp_server.route_tools import opened_for

    for scope, choice in _scopes(_answer(monkeypatch)).items():
        assert [tool["name"] for tool in choice["tools"]] == [tool.name for tool in opened_for([scope])]


# --------------------------------------------------------------------------- the two choices


def test_the_presets_hold_only_scopes_of_the_answer_and_both_hold_mcp_connect(monkeypatch):
    answer = _answer(monkeypatch)
    scopes = _scopes(answer)
    for preset in answer["presets"]:
        assert preset["scopes"][0] == MCP_CONNECT
        assert set(preset["scopes"]) <= set(scopes)
        assert len(preset["scopes"]) == len(set(preset["scopes"]))


def test_read_everything_holds_every_read_that_opens_an_action_and_nothing_that_writes(monkeypatch):
    answer = _answer(monkeypatch)
    scopes = _scopes(answer)
    reads = _preset(answer, choices_mod.READ_EVERYTHING)
    assert all(scopes[scope]["access"] == "read" for scope in reads)
    opening = {s for s in OFFERED_BY_SCOPE if s.endswith(READ_SUFFIX) and OFFERED_BY_SCOPE[s]}
    assert opening | {MCP_CONNECT, APPROVALS_READ} <= set(reads)
    assert not any(scope.endswith(WRITE_SUFFIX) for scope in reads)


def test_read_and_write_adds_the_writes_that_open_an_action_a_playbooks_run_and_the_chat(monkeypatch):
    answer = _answer(monkeypatch)
    both = _preset(answer, choices_mod.READ_AND_WRITE)
    writes = {s for s in OFFERED_BY_SCOPE if s.endswith(WRITE_SUFFIX) and OFFERED_BY_SCOPE[s]}
    assert set(_preset(answer, choices_mod.READ_EVERYTHING)) <= set(both)
    assert writes | {PLAYBOOKS_EXECUTE, AGENTS_CHAT, TASKS_WRITE} <= set(both)
    assert "reports:write" not in both and "chat" not in both


# --------------------------------------------------------------------------- the MCP route


def test_it_says_whether_the_mcp_route_is_on_and_where(monkeypatch):
    import api.mcp_server as mcp_route

    assert _answer(monkeypatch, enabled=False)["mcp"]["enabled"] is False
    on = _answer(monkeypatch, enabled=True)["mcp"]
    assert on == {"enabled": True, "path": choices_mod.MCP_ROUTE_PATH, "scope": MCP_CONNECT}
    assert any(r.path == choices_mod.MCP_ROUTE_PATH and "POST" in r.methods for r in mcp_route.router.routes)


# --------------------------------------------------------------------------- the words, the manifest, the rule


def test_every_scope_the_screen_offers_has_words_and_no_words_name_a_scope_that_does_not_exist():
    offered = set(VALID_PERMISSIONS) - NOT_ON_THE_KEY_SCREEN
    assert set(SCOPE_WORDS) == offered
    assert NOT_ON_THE_KEY_SCREEN <= set(VALID_PERMISSIONS)
    for scope, words in SCOPE_WORDS.items():
        assert words.label and words.description and "\n" not in words.description, scope
        if scope.endswith(READ_SUFFIX):
            assert not words.writes, scope
        if scope.endswith(WRITE_SUFFIX):
            assert words.writes, scope


def test_a_description_is_its_first_sentence_on_one_line():
    assert choices_mod.one_line("List tasks.  Use when\nasked.") == "List tasks."
    assert choices_mod.one_line("No full stop\nhere") == "No full stop here"
    assert choices_mod.one_line(None) == ""


def test_the_route_is_in_the_manifest_and_a_parity_rule_decides_it():
    from scripts import mcp_route_parity as parity

    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text())
    assert {"method": "GET", "path": SCOPES} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])
    rule = parity.winning_rule(parity.load_rules(), "GET", SCOPES)
    assert rule is not None and rule.pattern.raw == f"GET {SCOPES}" and rule.reason == "keys-and-secrets"
