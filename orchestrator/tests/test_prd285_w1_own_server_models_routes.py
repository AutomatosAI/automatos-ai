"""PRD-285 US-103: the models on a workspace's own model server, through their four routes.

``/api/marketplace/llm/own-server``: ``GET /models/available``, ``POST /models``,
``PATCH /models/{id}`` and ``DELETE /models/{id}``, over an in-memory SQLite database
(``helpers_prd285_w1_own_server``). What is pinned here:

- a model is added only with its context window; the size check refuses a model that would have
  no room to read; a name is once per server (Wave 4, §5.12): a name the install's list or another
  workspace holds is added beside it, and a name this workspace already added is refused with the reason;
- an added model is free, this workspace's, listed by the catalogue and can be saved on an agent;
- the workspace's row is the model added (PRD-287 US-306): no ``workspace_models`` row is written, and
  with none the model is listed (the catalogue, Auto's list), saved on an agent and called; removing it
  removes a ``workspace_models`` row an earlier release wrote for it;
- ``max_output_tokens: null`` resets to the default; the name cannot change;
- another workspace's model, or the install's, is a 404 and nothing changes;
- a model an agent uses cannot be removed, and the answer names the agent;
- with no own server: 409 with the sentence; an unreachable server: 502 with the plain sentence.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import api.llm_marketplace as mp
import api.own_server_models as osm
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from core.llm import own_server_models as own
from core.models.core import LLMModel, WorkspaceModel
from services import provider_access
from tests.helpers_prd285_w1_own_server import (
    OWN,
    SAVED,
    SAVED_HOST,
    WINDOW,
    add_agent,
    add_install_model,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    keys_read_as_stored,
    permitted_context,
    sqlite_sessions,
)

MODELS = "/api/marketplace/llm/own-server/models"
CATALOG = "/api/marketplace/llm/catalog"
MODEL = "gpt-oss-20b"
SMALL_TURN = 4_000  # PRD-285 US-104: the least room to read, lowered for the tests of an 8,000 window


@pytest.fixture
def sessions(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    monkeypatch.setattr(osm, "callable_providers", lambda _db, _ws: {OWN})  # no credential store or env lookups
    # PRD-287 US-301: an agent's model save asks the callable rule itself; the install's stores hold nothing
    # here (the credential table is not built), so a workspace's own server is what it can call.
    monkeypatch.setattr(provider_access, "operator_workspace_slugs", lambda _db: [])
    monkeypatch.setattr(provider_access, "credential_store_slugs", lambda _db, _slugs: [])
    return sqlite_sessions()


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()


def _client(sessions, workspace_id) -> TestClient:
    app = FastAPI()
    app.include_router(osm.router)
    app.include_router(mp.router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    return TestClient(app)


def _rows(db, model_id=MODEL):
    db.expire_all()
    return db.query(LLMModel).filter(LLMModel.serving_provider == OWN, LLMModel.model_id == model_id).all()


# ── adding ─────────────────────────────────────────────────────────────────


def test_adding_a_model_needs_its_context_window(sessions, db):
    workspace = add_workspace(db, own_server=True)
    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL})
    assert answer.status_code == 422
    assert _rows(db) == []


def test_an_added_model_is_free_this_workspaces_and_its_row_is_the_model(sessions, db):
    workspace = add_workspace(db, own_server=True)

    answer = _client(sessions, workspace).post(MODELS, json={"model_id": f"  {MODEL} ", "context_window": WINDOW})

    assert answer.status_code == 201, answer.text
    body = answer.json()
    assert (body["model_id"], body["serving_provider"], body["is_free"]) == (MODEL, OWN, True)
    assert "is_installed" not in body  # PRD-287 §4.3
    assert body["max_output_tokens"] == 4_096  # a quarter of 32,768 is 8,192: capped at 4,096
    (row,) = _rows(db)
    assert (row.provider, row.workspace_id, row.sourcing, row.status) == (OWN, workspace, "own", "active")
    assert (row.input_cost_per_1k_tokens, row.output_cost_per_1k_tokens) == (0.0, 0.0)
    assert db.query(WorkspaceModel).filter(WorkspaceModel.workspace_id == workspace).count() == 0  # US-306


def test_a_small_window_gets_a_quarter_of_it_to_write(sessions, db, monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", SMALL_TURN)  # 8,000 leaves 5,600 to read
    workspace = add_workspace(db, own_server=True)
    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": 8_000})
    assert answer.status_code == 201 and answer.json()["max_output_tokens"] == 2_000


def test_a_model_with_no_room_to_read_is_refused_with_the_sentence(sessions, db):
    workspace = add_workspace(db, own_server=True)
    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": 4_096,
                                                             "max_output_tokens": 4_096})
    assert answer.status_code == 422
    assert answer.json()["detail"] == own.size_refusal(4_096, 4_096)
    assert "must be less than its context window" in answer.json()["detail"]
    assert _rows(db) == []


def test_a_name_the_installs_list_holds_is_added_beside_it(sessions, db):
    workspace = add_workspace(db, own_server=True)
    add_install_model(db, MODEL)

    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": 2 * WINDOW})

    assert answer.status_code == 201, answer.text  # PRD-285 W4 (§5.12): a name is once per server
    assert {(row.workspace_id, row.context_window) for row in _rows(db)} == {(None, WINDOW), (workspace, 2 * WINDOW)}


def test_a_name_another_workspace_added_is_added_beside_it_and_theirs_is_unchanged(sessions, db):
    rival = add_workspace(db, own_server=True, name="Rival Labs")
    add_workspace_model(db, rival, MODEL)
    workspace = add_workspace(db, own_server=True)

    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": 2 * WINDOW})

    assert answer.status_code == 201, answer.text
    assert {(row.workspace_id, row.context_window) for row in _rows(db)} == {(rival, WINDOW), (workspace, 2 * WINDOW)}


def test_a_name_this_workspace_already_added_is_refused_with_the_reason(sessions, db):
    workspace = add_workspace(db, own_server=True)
    add_workspace_model(db, workspace, MODEL)

    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": 2 * WINDOW})

    assert (answer.status_code, answer.json()["detail"]) == (409, f"{MODEL} is already added.")
    assert [(row.workspace_id, row.context_window) for row in _rows(db)] == [(workspace, WINDOW)]


def test_without_its_own_server_a_workspace_cannot_add_a_model(sessions, db):
    workspace = add_workspace(db)
    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": WINDOW})
    assert (answer.status_code, answer.json()["detail"]) == (409, own.NO_SERVER)
    assert _rows(db) == []


def test_an_install_locked_to_bedrock_refuses_the_add(monkeypatch, sessions, db):
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "bedrock")
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", "amazon.nova-lite-v1:0")
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", "amazon.nova-lite-v1:0")
    workspace = add_workspace(db, own_server=True)

    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": WINDOW})

    assert answer.status_code == 422 and "install model policy" in answer.json()["detail"]
    assert _rows(db) == []


# ── the added model is listed and can be saved on an agent ─────────────────


def _catalogue(sessions, workspace) -> list:
    """The catalogue's models as ``workspace`` reads them (the popup's read, PRD-287 §4.3)."""
    answer = _client(sessions, workspace).get(CATALOG)
    assert answer.status_code == 200, answer.text
    return answer.json()["models"]


def test_an_added_model_is_in_the_catalogue_and_can_be_saved_on_an_agent(sessions, db):
    from api.agent_model_config import checked_model_config

    workspace = add_workspace(db, own_server=True)
    _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": WINDOW})

    assert [(m["model_id"], m["serving_provider"]) for m in _catalogue(sessions, workspace)] == [(MODEL, OWN)]

    agent = SimpleNamespace(name="Analyst", is_system_agent=False)
    saved = checked_model_config(db, workspace, agent, {"provider": OWN, "model_id": MODEL, "max_tokens": 1_000})
    assert (saved["provider"], saved["model_id"]) == (OWN, MODEL)


def test_a_model_added_on_its_own_server_is_listed_saved_and_called_with_no_workspace_models_row(
        sessions, db, monkeypatch):
    import asyncio

    from api.agent_model_config import checked_model_config
    from core.llm.clients.base import LLMConfig, LLMProvider
    from core.llm.providers import NO_KEY_PLACEHOLDER
    from modules.tools.discovery.handlers_marketplace import ADDED_BY_THE_WORKSPACE, list_workspace_models

    monkeypatch.setattr(own, "_open_session", sessions)  # the no-row-no-run check reads this database
    workspace = add_workspace(db, own_server=True)
    added = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": WINDOW})
    assert added.status_code == 201, added.text
    db.expire_all()
    assert db.query(WorkspaceModel).count() == 0  # PRD-287 US-306: the workspace's row is the model added

    [listed] = _catalogue(sessions, workspace)
    assert (listed["model_id"], listed["serving_provider"], listed["callable"]) == (MODEL, OWN, True)
    auto_lists = asyncio.run(list_workspace_models(db, workspace, {}))["models"]
    assert [(m["model_id"], m["source"]) for m in auto_lists] == [(MODEL, ADDED_BY_THE_WORKSPACE)]
    agent = SimpleNamespace(name="Analyst", is_system_agent=False)
    saved = checked_model_config(db, workspace, agent, {"provider": OWN, "model_id": MODEL, "max_tokens": 1_000})
    assert (saved["provider"], saved["model_id"]) == (OWN, MODEL)
    call = LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=NO_KEY_PLACEHOLDER, max_tokens=1_024,
                     base_url=SAVED, endpoint_from_key=True)
    own.refuse_a_model_not_added(call, workspace)  # no raise: the call has its row


def test_the_catalogue_lists_only_the_serving_servers_rows(sessions, db):
    on_own = add_workspace(db, own_server=True)
    on_install = add_workspace(db, name="Install's")
    add_install_model(db, "install-model")
    add_workspace_model(db, on_own, MODEL)

    def listed(workspace):
        return [m["model_id"] for m in _catalogue(sessions, workspace)]

    assert listed(on_own) == [MODEL]
    assert listed(on_install) == ["install-model"]


def test_a_model_not_added_cannot_be_saved_and_the_answer_says_where_to_add_it(sessions, db):
    from api.agent_model_config import checked_model_config

    workspace = add_workspace(db, own_server=True)
    add_install_model(db, MODEL)  # the install's list names it; this workspace's server does not
    agent = SimpleNamespace(name="Analyst", is_system_agent=False)

    with pytest.raises(HTTPException) as refused:
        checked_model_config(db, workspace, agent, {"provider": OWN, "model_id": MODEL})

    assert refused.value.status_code == 400
    assert refused.value.detail == own.not_added_sentence(MODEL, True)


# ── changing ───────────────────────────────────────────────────────────────


def test_a_null_max_output_tokens_resets_to_the_default(sessions, db, monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", SMALL_TURN)  # 8,000 leaves 5,600 to read
    workspace = add_workspace(db, own_server=True)
    row = add_workspace_model(db, workspace, MODEL)
    client = _client(sessions, workspace)

    assert client.patch(f"{MODELS}/{row.id}", json={"max_output_tokens": 1_000}).json()["max_output_tokens"] == 1_000
    answer = client.patch(f"{MODELS}/{row.id}", json={"context_window": 8_000, "max_output_tokens": None})

    assert answer.status_code == 200, answer.text
    assert (answer.json()["context_window"], answer.json()["max_output_tokens"]) == (8_000, 2_000)


def test_a_change_runs_the_size_check_again(sessions, db):
    workspace = add_workspace(db, own_server=True)
    row = add_workspace_model(db, workspace, MODEL)
    answer = _client(sessions, workspace).patch(f"{MODELS}/{row.id}", json={"context_window": 4_096})
    assert answer.status_code == 422 and answer.json()["detail"] == own.size_refusal(4_096, 4_096)
    assert _rows(db)[0].context_window == WINDOW


def test_a_models_name_cannot_change(sessions, db):
    workspace = add_workspace(db, own_server=True)
    row = add_workspace_model(db, workspace, MODEL)
    client = _client(sessions, workspace)

    answer = client.patch(f"{MODELS}/{row.id}", json={"model_id": "another-name"})

    assert (answer.status_code, answer.json()["detail"]) == (422, own.NAME_FIXED)
    assert [r.model_id for r in _rows(db)] == [MODEL]
    assert client.patch(f"{MODELS}/{row.id}", json={"model_id": MODEL, "supports_vision": True}).status_code == 200


def test_another_workspaces_model_or_the_installs_is_not_found_and_nothing_changes(sessions, db):
    owner = add_workspace(db, own_server=True, name="Owner")
    theirs = add_workspace_model(db, owner, MODEL)
    installs = add_install_model(db, "install-model")
    caller = _client(sessions, add_workspace(db, own_server=True))

    for row in (theirs, installs):
        changed = caller.patch(f"{MODELS}/{row.id}", json={"context_window": 8_000})
        removed = caller.delete(f"{MODELS}/{row.id}")
        assert (changed.status_code, changed.json()["detail"]) == (404, own.NOT_YOURS)
        assert (removed.status_code, removed.json()["detail"]) == (404, own.NOT_YOURS)
    db.expire_all()
    assert {r.model_id: r.context_window for r in db.query(LLMModel).all()} == {MODEL: WINDOW, "install-model": WINDOW}


# ── removing ───────────────────────────────────────────────────────────────


def test_a_model_an_agent_uses_cannot_be_removed_and_the_answer_names_the_agent(sessions, db):
    workspace = add_workspace(db, own_server=True)
    row = add_workspace_model(db, workspace, MODEL)
    add_agent(db, workspace, "Researcher", MODEL)
    add_agent(db, workspace, "Writer", MODEL, provider="openrouter")  # same name, another route: not a user

    answer = _client(sessions, workspace).delete(f"{MODELS}/{row.id}")

    assert answer.status_code == 409
    assert answer.json()["detail"] == f"{MODEL} is used by Researcher. Give that agent another model first."
    assert len(_rows(db)) == 1


def test_a_model_no_agent_uses_is_removed_with_the_install_an_earlier_release_wrote(sessions, db):
    workspace = add_workspace(db, own_server=True)
    row = add_workspace_model(db, workspace, MODEL)
    db.add(WorkspaceModel(workspace_id=workspace, model_id=row.id, is_active=True, source="marketplace"))
    db.commit()  # as a release before PRD-287 US-306 wrote it

    answer = _client(sessions, workspace).delete(f"{MODELS}/{row.id}")

    assert answer.status_code == 204 and answer.content == b""
    assert _rows(db) == []
    assert db.query(WorkspaceModel).filter(WorkspaceModel.workspace_id == workspace).count() == 0


# ── the models the server lists ────────────────────────────────────────────


def _server_lists(monkeypatch, *, models=None, unreachable=False):
    """A stubbed OpenAI SDK whose ``models.list()`` answers ``models`` (or cannot connect)."""
    calls = []

    class _Unreachable(Exception):
        pass

    class OpenAI:  # noqa: N801 - mirrors the SDK's name
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.models = SimpleNamespace(list=self._list)

        @staticmethod
        def _list():
            if unreachable:
                raise _Unreachable("connection refused")
            return SimpleNamespace(data=list(models or []))

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    module.APIConnectionError = _Unreachable
    monkeypatch.setitem(sys.modules, "openai", module)
    return calls


def test_the_available_list_names_each_model_its_window_and_whether_it_is_added(monkeypatch, sessions, db):
    workspace = add_workspace(db, own_server=True)
    add_workspace_model(db, workspace, MODEL)
    calls = _server_lists(monkeypatch, models=[SimpleNamespace(id=MODEL, max_model_len=131_072),
                                               SimpleNamespace(id="qwen3-8b")])

    answer = _client(sessions, workspace).get(f"{MODELS}/available")

    assert answer.status_code == 200, answer.text
    assert answer.json() == {"host": SAVED_HOST, "models": [
        {"model_id": MODEL, "context_window": 131_072, "added": True},
        {"model_id": "qwen3-8b", "context_window": None, "added": False},
    ]}
    assert [c["base_url"] for c in calls] == [SAVED] and calls[0]["max_retries"] == 0


def test_with_no_own_server_the_available_list_is_409_with_the_sentence(monkeypatch, sessions, db):
    calls = _server_lists(monkeypatch)
    answer = _client(sessions, add_workspace(db)).get(f"{MODELS}/available")
    assert (answer.status_code, answer.json()["detail"]) == (409, own.NO_SERVER)
    assert calls == []


def test_an_unreachable_server_is_502_with_the_plain_sentence(monkeypatch, sessions, db):
    _server_lists(monkeypatch, unreachable=True)
    answer = _client(sessions, add_workspace(db, own_server=True)).get(f"{MODELS}/available")
    assert answer.status_code == 502
    assert answer.json()["detail"] == f"Could not connect to the model server at {SAVED_HOST}."


def test_the_routes_are_in_the_manifest_and_every_route_is_gated():
    """All four, the list too: it makes the server call out with the workspace's key, as the key's Test does."""
    import json
    from pathlib import Path

    manifest = json.loads((Path(__file__).resolve().parents[1] / "reports" / "route-manifest.json").read_text())
    for method, path in (("GET", f"{MODELS}/available"), ("POST", MODELS), ("PATCH", f"{MODELS}/{{model_row_id}}"),
                         ("DELETE", f"{MODELS}/{{model_row_id}}")):
        assert {"method": method, "path": path} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])
    assert len(osm.router.routes) == 4
    for route in osm.router.routes:
        gates = [getattr(dep.call, PERMISSION_MARKER_ATTR, None) for dep in route.dependant.dependencies]
        assert "workspace:manage" in gates, route.path


def test_without_workspace_manage_the_list_is_refused_and_the_server_is_never_asked(monkeypatch, sessions, db):
    import core.auth.workspace_permission as wp

    asked = []
    monkeypatch.setattr(wp, "workspace_permission_granted", lambda _db, _ctx, permission: asked.append(permission))
    calls = _server_lists(monkeypatch, models=[SimpleNamespace(id=MODEL)])
    workspace = add_workspace(db, own_server=True)
    app = FastAPI()
    app.include_router(osm.router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: SimpleNamespace(workspace_id=workspace, user=None)

    answer = TestClient(app).get(f"{MODELS}/available")

    assert answer.status_code == 403 and answer.json()["detail"] == "Permission denied: workspace:manage"
    assert asked == ["workspace:manage"] and calls == []
