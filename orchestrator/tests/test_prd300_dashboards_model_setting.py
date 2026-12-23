"""PRD-300 — the "Model for dashboards" setting, one of Auto's settings (Settings > Auto).

``GET /api/workspaces/current/orchestrator`` answers ``dashboards_model``: a provider and a model, or null for
"Same as Auto" (the default). Once one is saved, ``stored`` names both paths of the pair; both are in
``reset_paths``, and a reset of either takes it back to "Same as Auto". ``PUT`` saves the pair (owners and admins),
held to the checks a save of Auto's own model runs (``api.orchestrator_model_check``); null removes it. It is stored
in the workspace's settings, beside Auto's other settings: no migration.

DB-free: a fake workspace row and Auto row stand in for Postgres; the catalogue and the model policy are stubbed at
the functions the real check calls.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.workspaces as workspaces_api
import core.auth.workspace_permission as permission_mod
import services.auto_settings_values as values
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from consumers.chatbot.lean_request import TurnModel
from services import dashboards_model_setting as setting

WS_ID = uuid.uuid4()
ROUTE = "/api/workspaces/current/orchestrator"
RESET = ROUTE + "/reset"
INSTALL_DEFAULT = {"provider": "anthropic", "model_id": "claude-haiku-5-5"}
STRONGER = {"provider": "anthropic", "model_id": "claude-opus-5-5"}
PATHS = {"dashboards_model.provider", "dashboards_model.model_id"}
QUARANTINED = "model 'claude-opus-5-5' is quarantined in this workspace"


class _Query:
    def __init__(self, db):
        self._db = db

    def get(self, ident):
        return self._db.workspace if ident == WS_ID else None


class _FakeDB:
    """Answers ``db.query(Workspace).get(id)`` and counts commits."""

    def __init__(self, settings):
        self.workspace = SimpleNamespace(id=WS_ID, settings=settings)
        self.commits = 0

    def query(self, _model):
        return _Query(self)

    def commit(self):
        self.commits += 1


@pytest.fixture
def api(monkeypatch):
    """A client on the workspaces router as ``role``; the real model check, with the catalogue, the seat's policy
    and the change rule stubbed where it calls them, and what the policy was asked recorded."""
    seen = SimpleNamespace(policy=[], allowed=True)
    auto = SimpleNamespace(id=1, configuration={}, model_config={}, custom_persona_prompt=None, use_custom_persona=False)
    monkeypatch.setattr(workspaces_api, "_get_or_seed_auto_agent", lambda db, workspace_id: auto)
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda instance, key: None)
    monkeypatch.setattr(values, "install_default_llm", lambda: dict(INSTALL_DEFAULT))
    monkeypatch.setattr(workspaces_api, "apply_saved_heartbeat", lambda ws, settings: None)
    monkeypatch.setattr(workspaces_api, "weekly_review_or_none", lambda db, ws: None)
    monkeypatch.setattr("api.llm_marketplace.route_for_workspace", lambda db, model, provider, ws: object())
    monkeypatch.setattr("services.model_choice.change_refusal", lambda *args, **kwargs: None)
    monkeypatch.setattr("services.workspace_default_model.workspace_default_route", lambda db, ws: None)

    def _policy(db, workspace_id, model_id, *, orchestrator_seat, provider=None):
        seen.policy.append((model_id, provider, orchestrator_seat))
        return (True, "allowed") if seen.allowed else (False, QUARANTINED)

    monkeypatch.setattr("core.llm.model_policy.check_model_for_agent", _policy)

    def client(db, role="owner"):
        monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda _db, _ctx: role)
        app = FastAPI()
        app.include_router(workspaces_api.router)
        app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
            workspace_id=WS_ID, user=UserContext(id="person-1", clerk_user_id="clerk_person", system_role="user"),
            auth_type="clerk")
        app.dependency_overrides[get_db] = lambda: db
        return TestClient(app)

    seen.client = client
    return seen


def _stored(pair):
    return {"orchestrator": {"preferred_channel": "slack", setting.DASHBOARDS_MODEL: dict(pair)}}


# ── the read ─────────────────────────────────────────────────────────────────

def test_the_read_says_same_as_auto_by_default_and_not_stored(api):
    body = api.client(_FakeDB({})).get(ROUTE).json()

    assert body["dashboards_model"] is None and body["defaults"]["dashboards_model"] is None
    assert not PATHS & set(body["stored"])
    assert PATHS <= set(body["reset_paths"])


def test_the_read_gives_a_stored_model_and_marks_its_pair_stored(api):
    body = api.client(_FakeDB(_stored(STRONGER))).get(ROUTE).json()

    assert body["dashboards_model"] == STRONGER
    assert PATHS <= set(body["stored"]) and body["defaults"]["dashboards_model"] is None


@pytest.mark.parametrize("hand_edited", ["claude-opus-5-5", {"provider": "anthropic"}, {**STRONGER, "extra": 1}])
def test_a_stored_value_that_is_not_a_pair_reads_as_same_as_auto(api, hand_edited):
    db = _FakeDB({"orchestrator": {setting.DASHBOARDS_MODEL: hand_edited}})

    body = api.client(db).get(ROUTE).json()

    assert body["dashboards_model"] is None and not PATHS & set(body["stored"])
    assert setting.turn_model_of(db.workspace.settings) is None             # the turn agrees


# ── the save ─────────────────────────────────────────────────────────────────

def test_an_owner_saves_a_model_held_to_autos_seat(api):
    db = _FakeDB({"orchestrator": {"preferred_channel": "slack"}})

    reply = api.client(db).put(ROUTE, json={"dashboards_model": {"provider": " anthropic ", "model_id": "claude-opus-5-5"}})

    assert reply.status_code == 200, reply.text
    assert db.workspace.settings["orchestrator"] == {"preferred_channel": "slack", "dashboards_model": STRONGER}
    assert api.policy == [("claude-opus-5-5", "anthropic", True)]          # the orchestrator seat, as Auto's model
    assert reply.json()["orchestrator"]["dashboards_model"] == STRONGER
    assert PATHS <= set(api.client(db).get(ROUTE).json()["stored"])


def test_an_admin_saves_it_too(api):
    db = _FakeDB({})

    assert api.client(db, role="admin").put(ROUTE, json={"dashboards_model": STRONGER}).status_code == 200
    assert db.workspace.settings["orchestrator"]["dashboards_model"] == STRONGER


def test_a_model_the_seats_policy_blocks_is_refused_with_autos_sentence_and_nothing_is_stored(api):
    api.allowed = False
    db = _FakeDB({})

    reply = api.client(db).put(ROUTE, json={"dashboards_model": STRONGER})

    assert reply.status_code == 422
    assert reply.json()["detail"].startswith("Model rejected for the orchestrator (Auto) role: " + QUARANTINED)
    assert db.workspace.settings == {} and db.commits == 0


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_a_member_cannot_save_it(api, role):
    db = _FakeDB({})

    reply = api.client(db, role=role).put(ROUTE, json={"dashboards_model": STRONGER})

    assert reply.status_code == 403
    assert db.workspace.settings == {} and db.commits == 0 and api.policy == []


@pytest.mark.parametrize("value", [
    "claude-opus-5-5", {"model_id": "claude-opus-5-5"}, {"provider": "anthropic", "model_id": "  "},
    {**STRONGER, "temperature": 0.2}, {"provider": "anthropic", "model_id": "x" * 256},
])
def test_a_value_that_is_not_a_provider_and_a_model_is_a_400(api, value):
    db = _FakeDB({})

    reply = api.client(db).put(ROUTE, json={"dashboards_model": value})

    assert reply.status_code == 400 and reply.json()["detail"] == setting.NOT_A_MODEL
    assert db.workspace.settings == {} and api.policy == []


def test_saving_null_goes_back_to_same_as_auto(api):
    db = _FakeDB(_stored(STRONGER))

    reply = api.client(db).put(ROUTE, json={"dashboards_model": None})

    assert reply.status_code == 200 and api.policy == []
    assert db.workspace.settings["orchestrator"] == {"preferred_channel": "slack"}


def test_a_save_that_does_not_name_it_leaves_it_as_stored(api):
    db = _FakeDB(_stored(STRONGER))

    assert api.client(db).put(ROUTE, json={"communication_style": "concise"}).status_code == 200
    assert db.workspace.settings["orchestrator"]["dashboards_model"] == STRONGER and api.policy == []


# ── the reset ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", sorted(PATHS))
def test_a_reset_of_either_path_goes_back_to_same_as_auto(api, path):
    db = _FakeDB(_stored(STRONGER))

    reply = api.client(db).post(RESET, json={"path": path})

    assert reply.status_code == 200, reply.text
    assert db.workspace.settings["orchestrator"] == {"preferred_channel": "slack"} and db.commits == 1
    body = reply.json()
    assert body["dashboards_model"] is None and not PATHS & set(body["stored"])


def test_a_member_cannot_reset_it(api):
    db = _FakeDB(_stored(STRONGER))

    assert api.client(db, role="editor").post(RESET, json={"path": "dashboards_model.model_id"}).status_code == 403
    assert db.workspace.settings == _stored(STRONGER)


# ── the stored value as a turn reads it ──────────────────────────────────────

def test_the_turn_reads_the_stored_pair_and_nothing_for_same_as_auto():
    stored = _stored({"provider": "Anthropic", "model_id": "claude-opus-5-5"})

    assert setting.turn_model_of(stored) == TurnModel(provider="anthropic", model="claude-opus-5-5")
    assert setting.turn_model_of({}) is None and setting.turn_model_of(None) is None
    assert setting.turn_model_of({"orchestrator": {"dashboards_model": "claude-opus-5-5"}}) is None


def test_the_helpers_return_new_blocks():
    block = {"preferred_channel": "slack"}

    stored = setting.with_dashboards_model(block, {"dashboards_model": STRONGER})

    assert block == {"preferred_channel": "slack"} and stored is not block
    assert setting.without_dashboards_model(stored) == block and stored["dashboards_model"] == STRONGER
