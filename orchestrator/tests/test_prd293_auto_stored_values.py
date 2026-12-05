"""PRD-293 US-207 — the read of Auto's settings says each default and which values are stored; Reset removes one.

``GET /api/workspaces/current/orchestrator`` answers the values with the defaults filled in, and beside them
``defaults``, ``stored`` and ``reset_paths`` (services.auto_settings_values) and ``weekly_review``.
``POST /api/workspaces/current/orchestrator/reset`` removes the value stored for one path, from the workspace's
settings and Auto's row, so the next read shows the default and "not stored"; it is an owner's or admin's, as a save.

DB-free: a fake workspace row and Auto row stand in for Postgres; the install's default model is pinned.
"""
from __future__ import annotations

import inspect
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

WS_ID = uuid.uuid4()
ROUTE = "/api/workspaces/current/orchestrator"
RESET = ROUTE + "/reset"
INSTALL_DEFAULT = {"provider": "anthropic", "model_id": "claude-haiku-5-5"}
NO_REVIEW = {"last_at": None, "href": None}
CHOSEN_MODEL = {"provider": "openai", "model_id": "gpt-4o-mini", "source": "workspace_choice", "temperature": 0.4}
DEFAULTS = workspaces_api._ORCHESTRATOR_DEFAULTS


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


def _auto(configuration=None, model_config=None):
    return SimpleNamespace(id=1, configuration=configuration or {}, model_config=model_config or {},
                           custom_persona_prompt=None, use_custom_persona=False)


@pytest.fixture
def api(monkeypatch):
    """A client on the workspaces router as ``role``, with Auto's row given, the install's default model pinned,
    the model check and the heartbeat's scheduling recorded."""
    seen = SimpleNamespace(checked=[], scheduled=[], auto=_auto())
    monkeypatch.setattr(workspaces_api, "_get_or_seed_auto_agent", lambda db, workspace_id: seen.auto)
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda instance, key: None)
    monkeypatch.setattr(values, "install_default_llm", lambda: dict(INSTALL_DEFAULT))
    monkeypatch.setattr(workspaces_api, "install_default_llm", lambda: dict(INSTALL_DEFAULT))
    monkeypatch.setattr(workspaces_api, "validate_orchestrator_model", lambda db, ws, llm: seen.checked.append(llm))
    monkeypatch.setattr(workspaces_api, "apply_saved_heartbeat", lambda ws, settings: seen.scheduled.append(ws))
    monkeypatch.setattr(workspaces_api, "weekly_review_or_none", lambda db, ws: dict(NO_REVIEW))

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


# ── the read ─────────────────────────────────────────────────────────────────

def test_the_read_marks_a_stored_value_stored_and_an_unset_one_not_and_gives_each_default(api):
    api.auto = _auto(configuration={"proactive_level": "silent"}, model_config={"temperature": 0.4})
    db = _FakeDB({"orchestrator": {"heartbeat": {"interval_minutes": 60}, "preferred_channel": "slack"}})

    body = api.client(db).get(ROUTE).json()

    assert {"heartbeat.interval_minutes", "preferred_channel", "proactive_level", "llm.temperature"} <= set(
        body["stored"])
    assert not {"heartbeat.enabled", "thinking_level", "harness.mode", "llm.model_id", "llm.max_tokens"} & set(
        body["stored"])
    assert body["heartbeat"]["interval_minutes"] == 60 and body["defaults"]["heartbeat"]["interval_minutes"] == 30
    assert body["defaults"]["thinking_level"] == DEFAULTS["thinking_level"] == body["thinking_level"]
    assert body["defaults"]["harness"] == {"schedule": "weekly", "mode": "report_only"}
    assert body["defaults"]["llm"]["temperature"] == 0.7 and body["llm"]["temperature"] == 0.4
    assert {key: body["defaults"]["llm"][key] for key in INSTALL_DEFAULT} == INSTALL_DEFAULT
    assert body["weekly_review"] == NO_REVIEW


def test_every_field_the_screen_reads_is_still_there(api):
    body = api.client(_FakeDB({})).get(ROUTE).json()

    assert set(DEFAULTS) | {"llm"} <= set(body)
    assert set(body["defaults"]) == set(DEFAULTS) | {"llm"}
    assert set(body["reset_paths"]) == set(values.reset_paths(DEFAULTS))


def test_a_stored_value_equal_to_its_default_is_still_stored(api):
    api.auto = _auto(model_config={"temperature": 0.7})
    db = _FakeDB({"orchestrator": {"heartbeat": {"interval_minutes": 30}, "preferred_channel": "in_app"}})

    body = api.client(db).get(ROUTE).json()

    assert body["heartbeat"]["interval_minutes"] == body["defaults"]["heartbeat"]["interval_minutes"]
    assert {"heartbeat.interval_minutes", "preferred_channel", "llm.temperature"} <= set(body["stored"])


def test_autos_model_is_stored_only_once_the_workspace_chose_one(api):
    api.auto = _auto(model_config={**INSTALL_DEFAULT, "source": "platform_default", "platform_route": INSTALL_DEFAULT})
    assert "llm.model_id" not in api.client(_FakeDB({})).get(ROUTE).json()["stored"]

    api.auto = _auto(model_config=CHOSEN_MODEL)
    assert {"llm.provider", "llm.model_id"} <= set(api.client(_FakeDB({})).get(ROUTE).json()["stored"])


# ── reset ────────────────────────────────────────────────────────────────────

def test_reset_removes_the_stored_value_and_the_next_read_shows_the_default(api):
    db = _FakeDB({"orchestrator": {"heartbeat": {"enabled": True, "interval_minutes": 60}}})

    reply = api.client(db).post(RESET, json={"path": "heartbeat.interval_minutes"})

    assert reply.status_code == 200, reply.text
    assert db.workspace.settings["orchestrator"]["heartbeat"] == {"enabled": True}
    assert db.commits == 1 and api.scheduled == [str(WS_ID)]
    after = api.client(db).get(ROUTE).json()
    for body in (reply.json(), after):
        assert body["heartbeat"]["interval_minutes"] == DEFAULTS["heartbeat"]["interval_minutes"]
        assert "heartbeat.interval_minutes" not in body["stored"] and "heartbeat.enabled" in body["stored"]


def test_reset_of_a_field_autos_row_holds_removes_it_from_both(api):
    api.auto = _auto(configuration={"thinking_level": "high", "personality_mode": "friendly"})
    db = _FakeDB({"orchestrator": {"thinking_level": "high"}})

    body = api.client(db).post(RESET, json={"path": "thinking_level"}).json()

    assert "thinking_level" not in db.workspace.settings["orchestrator"]
    assert api.auto.configuration == {"personality_mode": "friendly"}
    assert body["thinking_level"] == DEFAULTS["thinking_level"] and "thinking_level" not in body["stored"]


def test_reset_of_autos_model_follows_the_install_default_again(api):
    api.auto = _auto(model_config=CHOSEN_MODEL)

    body = api.client(_FakeDB({})).post(RESET, json={"path": "llm.model_id"}).json()

    assert api.checked == [INSTALL_DEFAULT]  # the same model check a save runs
    assert {key: api.auto.model_config[key] for key in INSTALL_DEFAULT} == INSTALL_DEFAULT
    assert api.auto.model_config["temperature"] == 0.4  # only the model goes back
    assert body["llm"]["follows_install_default"] is True and "llm.model_id" not in body["stored"]


def test_reset_of_the_temperature_removes_it_from_autos_row(api):
    api.auto = _auto(model_config=CHOSEN_MODEL)

    body = api.client(_FakeDB({})).post(RESET, json={"path": "llm.temperature"}).json()

    assert "temperature" not in api.auto.model_config and api.auto.model_config["model_id"] == "gpt-4o-mini"
    assert body["llm"]["temperature"] == body["defaults"]["llm"]["temperature"]
    assert "llm.temperature" not in body["stored"]


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_an_editor_or_a_viewer_cannot_reset(api, role):
    db = _FakeDB({"orchestrator": {"heartbeat": {"interval_minutes": 60}}})

    reply = api.client(db, role=role).post(RESET, json={"path": "heartbeat.interval_minutes"})

    assert reply.status_code == 403
    assert db.workspace.settings == {"orchestrator": {"heartbeat": {"interval_minutes": 60}}} and db.commits == 0


@pytest.mark.parametrize("path", ["personality_mode", "custom_soul", "llm.max_tokens", "harness.schedule", "nonsense"])
def test_a_setting_with_no_default_to_go_back_to_is_refused_and_nothing_changes(api, path):
    db = _FakeDB({"orchestrator": {"personality_mode": "technical"}})

    reply = api.client(db).post(RESET, json={"path": path})

    assert reply.status_code == 400 and reply.json()["detail"] == values.NO_RESET
    assert db.workspace.settings == {"orchestrator": {"personality_mode": "technical"}} and db.commits == 0


def test_the_reset_is_a_plain_def_behind_the_save_permission():
    assert not inspect.iscoroutinefunction(workspaces_api.reset_orchestrator_setting)
    [route] = [r for r in workspaces_api.router.routes if getattr(r, "path", "") == RESET]
    assert route.methods == {"POST"}
    assert any(getattr(dep.call, permission_mod.PERMISSION_MARKER_ATTR, None) == "workspace:manage"
               for dep in route.dependant.dependencies)
