"""PRD-287 US-408: a server key's model allow-list is read and changed after the key is made.

* ``GET /api/api-keys`` answers each key's ``model_allow_list`` (never the key itself).
* ``PATCH /api/api-keys/{key_id}`` takes only ``model_allow_list`` (a list, or null to clear it), behind exactly
  the gate creating a key has: ``workspace:manage``, then a fresh sign-in in the hosted edition. Another
  workspace's key, a revoked key and an unknown id are the same 404; a key that is not a server key is 422 with a
  sentence; a bad shape or any other field is 422. Nothing changes on a refusal, and nothing but the list changes
  on a success. A key's chat turn afterwards obeys the new list.

The real router on a mini app with the step-up handler, the REAL permission gate (only the caller's workspace
role is stubbed) and the REAL step-up dependency, over real Postgres with real keys. The app-wide step-up set is
pinned in ``test_prd261_b2_wire.py`` (``ACCOUNT_STEP_UP_ROUTES``) and ``test_prd261_c1_wire.py``.
"""
from __future__ import annotations

import inspect
import json
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import text

import api.api_keys as api_keys_api
import core.auth.workspace_permission as permission_mod
from api import chat
from api.chat_models import ChatRequest
from config import config
from core.auth import step_up
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.scopes import AGENTS_CHAT
from core.database.database import get_db
from consumers.chatbot.lean_request import (
    ALLOW_LIST_MAX_ENTRIES,
    ALLOW_LIST_MODEL_ID_MAX_CHARS,
    ALLOW_LIST_PROVIDER_MAX_CHARS,
)
from core.services.api_key_service import (
    KEY_TAKES_NO_MODEL_LIST,
    MODULE_KEY_LIST_REFUSED,
    ApiKeyService,
)

ORCH = Path(__file__).resolve().parents[1]
KEYS = "/api/api-keys"
ONE_KEY = "/api/api-keys/{key_id}"
HAIKU = [{"provider": "anthropic", "model_id": "claude-haiku-5-5"}]
SONNET = [{"provider": "anthropic", "model_id": "claude-sonnet-5-5"}]
LEAN = {"runtime_profile": "lean", "model_allow_list": HAIKU + SONNET}
ASKED = {"content": "Roll for the gate."}
NOT_FOUND = "API key not found"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    with eng.begin() as conn:  # a test database built before the columns
        conn.execute(text("ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS model_allow_list JSONB"))
        conn.execute(text("ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS service_user_id INTEGER "
                          "REFERENCES users(id) ON DELETE SET NULL"))
    yield eng
    eng.dispose()


@pytest.fixture
def workspaces(new_session):
    """Two workspaces; the first has a lean agent, GM, that may answer on Haiku or Sonnet."""
    ws, other = str(uuid.uuid4()), str(uuid.uuid4())
    s = new_session()
    for wid in (ws, other):
        s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'w4-key-models')"), {"id": wid})
    gm = s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, public_id) "
        "VALUES ('GM', 'custom', CAST(:w AS uuid), 'active', CAST(:c AS jsonb), gen_random_uuid()) RETURNING id"),
        {"w": ws, "c": json.dumps(LEAN)}).scalar()
    s.commit()
    s.close()
    yield SimpleNamespace(ws=uuid.UUID(ws), other=uuid.UUID(other), gm=gm)
    _sweep(new_session, (ws, other))


def _sweep(new_session, ids) -> None:
    s = new_session.sweep()
    users = s.execute(text("SELECT service_user_id FROM sdk_api_keys WHERE workspace_id = ANY(CAST(:ids AS uuid[])) "
                           "AND service_user_id IS NOT NULL"), {"ids": list(ids)}).scalars().all()
    for table in ("llm_usage", "chats", "agents", "sdk_api_keys"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id = ANY(CAST(:ids AS uuid[]))"),  # noqa: S608
                  {"ids": list(ids)})
    if users:
        s.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": users})
    s.execute(text("DELETE FROM workspaces WHERE id = ANY(CAST(:ids AS uuid[]))"), {"ids": list(ids)})
    s.commit()
    s.close()


@pytest.fixture
def caller(monkeypatch):
    """The hosted edition; the caller's workspace role (an owner unless a test says otherwise) is stubbed."""
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    who = SimpleNamespace(role="owner")
    monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda db, ctx: who.role)
    return who


def _clerk(ws, fva=(0, -1)):
    claims = {"sub": "clerk-408", "iat": int(time.time())}
    if fva is not None:
        claims["fva"] = list(fva)
    user = UserContext(id="clerk-408", clerk_user_id="clerk-408", email="owner@example.com",
                       system_role="user", raw_claims=claims)
    return RequestContext(workspace_id=ws, user=user, auth_type="clerk")


def _client(new_session, ctx) -> TestClient:
    app = FastAPI()
    step_up.install_step_up_handler(app)
    app.include_router(api_keys_api.router)
    db = new_session()
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app, raise_server_exceptions=False)


def _mint(new_session, ws, *, key_type="server", model_allow_list=HAIKU) -> str:
    s = new_session()
    try:
        made = ApiKeyService.create_api_key(s, ws, "acme game", key_type=key_type, permissions=[AGENTS_CHAT],
                                            allowed_domains=["https://acme.example"], model_allow_list=model_allow_list)
    finally:
        s.close()
    return made["id"]


def _stored(new_session, key_id):
    """Everything the update must leave alone, and the list it may change."""
    s = new_session()
    try:
        return s.execute(text("SELECT name, key_type, permissions, expires_at, is_active, model_allow_list "
                              "FROM sdk_api_keys WHERE id = CAST(:id AS uuid)"), {"id": key_id}).one()._asdict()
    finally:
        s.close()


def _patch(new_session, ctx, key_id, body):
    return _client(new_session, ctx).patch(f"{KEYS}/{key_id}", json=body)


# --------------------------------------------------------------------------- the route's shape


def _route(method, path):
    return next(r for r in api_keys_api.router.routes if r.path == path and method in r.methods)


def _gate(route):
    """The route's permission gate and step-up check, in the order they run."""
    marks = []
    for dep in route.dependant.dependencies:
        for attr in (permission_mod.PERMISSION_MARKER_ATTR, step_up.STEP_UP_MARKER_ATTR):
            if getattr(dep.call, attr, None) is not None:
                marks.append((attr, getattr(dep.call, attr)))
    return marks


def test_the_update_is_plain_def_gated_as_creating_a_key_is_and_in_the_manifest():
    assert not inspect.iscoroutinefunction(api_keys_api.update_api_key_model_list)
    created = _gate(_route("POST", KEYS))
    assert created == [(permission_mod.PERMISSION_MARKER_ATTR, "workspace:manage"),
                       (step_up.STEP_UP_MARKER_ATTR, config.STEP_UP_MAX_AGE_MINUTES)]
    assert _gate(_route("PATCH", ONE_KEY)) == created
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text())
    assert {"method": "PATCH", "path": ONE_KEY} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])


# --------------------------------------------------------------------------- reading and changing the list


def test_the_list_answers_each_keys_model_allow_list_and_never_the_key(new_session, workspaces, caller):
    server = _mint(new_session, workspaces.ws)
    public = _mint(new_session, workspaces.ws, key_type="public", model_allow_list=None)
    answer = _client(new_session, _clerk(workspaces.ws)).get(KEYS)
    assert answer.status_code == 200, answer.text
    listed = {item["id"]: item for item in answer.json()}
    assert (listed[server]["model_allow_list"], listed[public]["model_allow_list"]) == (HAIKU, None)
    assert all("key" not in item for item in listed.values())


def test_an_owner_sets_the_list_then_clears_it_and_nothing_else_changes(new_session, workspaces, caller):
    key_id = _mint(new_session, workspaces.ws)
    before = _stored(new_session, key_id)
    answer = _patch(new_session, _clerk(workspaces.ws), key_id, {"model_allow_list": HAIKU + SONNET})
    assert answer.status_code == 200, answer.text
    assert (answer.json()["id"], answer.json()["model_allow_list"]) == (key_id, HAIKU + SONNET)
    assert "key" not in answer.json()
    assert _stored(new_session, key_id) == {**before, "model_allow_list": HAIKU + SONNET}
    for cleared in (None, []):
        answer = _patch(new_session, _clerk(workspaces.ws), key_id, {"model_allow_list": cleared})
        assert (answer.status_code, answer.json()["model_allow_list"]) == (200, None)
        assert _stored(new_session, key_id) == {**before, "model_allow_list": None}


def test_without_the_permission_or_a_fresh_sign_in_nothing_changes(new_session, workspaces, caller):
    key_id = _mint(new_session, workspaces.ws)
    caller.role = "editor"
    refused = _patch(new_session, _clerk(workspaces.ws), key_id, {"model_allow_list": SONNET})
    assert refused.status_code == 403 and "clerk_error" not in refused.json()
    caller.role = "owner"
    for stale in (None, (config.STEP_UP_MAX_AGE_MINUTES + 5, -1)):
        refused = _patch(new_session, _clerk(workspaces.ws, fva=stale), key_id, {"model_allow_list": SONNET})
        assert refused.status_code == 403, refused.text
        assert refused.json()["code"] == step_up.STEP_UP_CODE
    assert _stored(new_session, key_id)["model_allow_list"] == HAIKU


def test_another_workspaces_key_a_revoked_key_and_an_unknown_id_are_the_same_404(new_session, workspaces, caller):
    theirs = _mint(new_session, workspaces.other)
    revoked = _mint(new_session, workspaces.ws)
    s = new_session()
    assert ApiKeyService.revoke_api_key(s, uuid.UUID(revoked), workspaces.ws)
    s.close()
    for key_id in (theirs, revoked, str(uuid.uuid4())):
        refused = _patch(new_session, _clerk(workspaces.ws), key_id, {"model_allow_list": SONNET})
        assert (refused.status_code, refused.json()["detail"]) == (404, NOT_FOUND)
    assert _stored(new_session, theirs)["model_allow_list"] == HAIKU
    assert _stored(new_session, revoked)["model_allow_list"] == HAIKU


def test_a_key_that_is_not_a_server_key_takes_no_list(new_session, workspaces, caller):
    public = _mint(new_session, workspaces.ws, key_type="public", model_allow_list=None)
    refused = _patch(new_session, _clerk(workspaces.ws), public, {"model_allow_list": HAIKU})
    assert (refused.status_code, refused.json()["detail"]) == (422, KEY_TAKES_NO_MODEL_LIST.format(key_type="public"))
    assert _stored(new_session, public)["model_allow_list"] is None


def test_a_key_a_module_owns_keeps_its_list(new_session, workspaces, caller):
    key_id = _mint(new_session, workspaces.ws)
    s = new_session()
    try:
        s.execute(text("UPDATE sdk_api_keys SET module_id = 'crew' WHERE id = CAST(:id AS uuid)"), {"id": key_id})
        s.commit()
    finally:
        s.close()
    before = _stored(new_session, key_id)

    refused = _patch(new_session, _clerk(workspaces.ws), key_id, {"model_allow_list": SONNET})

    assert (refused.status_code, refused.json()["detail"]) == (409, MODULE_KEY_LIST_REFUSED.format(module="crew"))
    assert _stored(new_session, key_id) == before


@pytest.mark.parametrize("body", [
    {},  # the list is required: null clears it, leaving it out is a mistake
    {"model_allow_list": "claude-sonnet-5-5"},
    {"model_allow_list": [{"provider": "anthropic"}]},
    {"model_allow_list": [{"provider": "anthropic", "model_id": " "}]},
    {"model_allow_list": SONNET, "permissions": ["admin"]},
    {"model_allow_list": SONNET, "name": "renamed"},
    {"model_allow_list": SONNET, "key_type": "public"},
    {"model_allow_list": SONNET, "expires_at": None},
    {"model_allow_list": [{**SONNET[0], "note": "x"}]},  # nothing but the two keys
    {"model_allow_list": [{"provider": "anthropic", "model_id": "m", "": "x"}]},
    {"model_allow_list": [{"provider": "a" * (ALLOW_LIST_PROVIDER_MAX_CHARS + 1), "model_id": "m"}]},
    {"model_allow_list": [{"provider": "a", "model_id": "m" * (ALLOW_LIST_MODEL_ID_MAX_CHARS + 1)}]},
    {"model_allow_list": [{"provider": "a", "model_id": f"m{n}"} for n in range(ALLOW_LIST_MAX_ENTRIES + 1)]},
])
def test_a_bad_shape_or_any_other_field_is_a_422_and_nothing_changes(new_session, workspaces, caller, body):
    key_id = _mint(new_session, workspaces.ws)
    before = _stored(new_session, key_id)
    refused = _patch(new_session, _clerk(workspaces.ws), key_id, body)
    assert refused.status_code == 422, refused.text
    assert _stored(new_session, key_id) == before


def test_a_list_at_each_bound_is_taken(new_session, workspaces, caller):
    key_id = _mint(new_session, workspaces.ws)
    edge = [{"provider": "p" * ALLOW_LIST_PROVIDER_MAX_CHARS, "model_id": "m" * ALLOW_LIST_MODEL_ID_MAX_CHARS}]
    full = [{"provider": "p", "model_id": f"m{n}"} for n in range(ALLOW_LIST_MAX_ENTRIES)]
    for body in (edge, full):
        answer = _patch(new_session, _clerk(workspaces.ws), key_id, {"model_allow_list": body})
        assert (answer.status_code, answer.json()["model_allow_list"]) == (200, body)


def test_the_create_body_is_bounded_by_the_same_check():
    from api.api_keys import checked_model_allow_list

    assert checked_model_allow_list([{"provider": "p", "model_id": f"m{n}"} for n in range(ALLOW_LIST_MAX_ENTRIES)])
    for bad in ([{"provider": "p", "model_id": "m", "extra": "x"}],
                [{"provider": "p" * (ALLOW_LIST_PROVIDER_MAX_CHARS + 1), "model_id": "m"}],
                [{"provider": "p", "model_id": f"m{n}"} for n in range(ALLOW_LIST_MAX_ENTRIES + 1)]):
        with pytest.raises(ValueError):
            checked_model_allow_list(bad)


# --------------------------------------------------------------------------- the key's turns obey the new list


def _ask(new_session, key_id, ws, **request):
    ctx = SimpleNamespace(workspace_id=ws, auth_type="sdk_key", api_key_id=key_id,
                          user=SimpleNamespace(id=f"sdk:{key_id}", email=None, clerk_user_id=None, system_role="service"))
    s = new_session()
    try:
        return chat._checked_lean_request(s, ctx, ChatRequest(message=ASKED, **request))
    finally:
        s.close()


def test_a_key_turn_after_the_update_obeys_the_new_list(new_session, workspaces, caller, monkeypatch):
    # The local edition, as test_afp_w1_headless_chat.py checks a key's turn; there the update needs no sign-in.
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "LEAN_TURNS_ENABLED", True)
    key_id = _mint(new_session, workspaces.ws)
    assert _ask(new_session, key_id, workspaces.ws, agentId=workspaces.gm, model="claude-haiku-5-5").model
    answer = _patch(new_session, _clerk(workspaces.ws), key_id, {"model_allow_list": SONNET})
    assert answer.status_code == 200, answer.text
    with pytest.raises(HTTPException) as refused:
        _ask(new_session, key_id, workspaces.ws, agentId=workspaces.gm, model="claude-haiku-5-5")
    assert refused.value.status_code == 422 and "key's model allow-list" in refused.value.detail
    asked = _ask(new_session, key_id, workspaces.ws, agentId=workspaces.gm, model="claude-sonnet-5-5")
    assert asked.model.model == "claude-sonnet-5-5"
