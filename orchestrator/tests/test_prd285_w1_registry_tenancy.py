"""PRD-285 US-104 (§5.4): ``GET /api/models/`` lists only the caller's own-server models.

``ModelRegistry.get_all_models`` listed every active ``llm_models`` row, so one workspace's models on
its own server reached every other workspace's model list. The registry now takes the caller's
workspace and lists every row not on ``own_server`` plus the ``own_server`` rows of the server that
serves that workspace (``own_server_models.listed_clause``): a workspace on its own server sees its
own models, one on the install's server sees the install's list, and with no workspace only the
install's list is listed (``install_rows_clause``).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.models_endpoints as models_endpoints
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm.model_registry import ModelRegistry
from tests.helpers_prd285_w1_own_server import (
    add_install_model,
    add_priced_model,
    add_workspace,
    add_workspace_model,
    keys_read_as_stored,
    sqlite_sessions,
)

THEIRS = "their-private-model"
INSTALLS = "install-listed-model"
HOSTED = "vendor/hosted-model"


@pytest.fixture
def sessions(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    keys_read_as_stored(monkeypatch)
    return sqlite_sessions()


@pytest.fixture
def world(sessions):
    db = sessions()
    owner = add_workspace(db, own_server=True, name="Owner")
    other_on_own = add_workspace(db, own_server=True, name="Other")
    on_install = add_workspace(db, name="Install")
    add_workspace_model(db, owner, THEIRS)
    add_install_model(db, INSTALLS)
    add_priced_model(db, HOSTED)
    yield sessions, db, owner, other_on_own, on_install
    db.close()


def _listed(sessions, workspace_id) -> set:
    app = FastAPI()
    app.include_router(models_endpoints.router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: SimpleNamespace(workspace_id=workspace_id,
                                                                                   user=None)
    answer = TestClient(app).get("/api/models/")
    assert answer.status_code == 200, answer.text
    return {model["model_id"] for model in answer.json()}


def test_another_workspaces_own_model_is_never_listed(world):
    sessions, _db, owner, other_on_own, on_install = world

    assert THEIRS in _listed(sessions, owner)
    assert THEIRS not in _listed(sessions, other_on_own)
    assert THEIRS not in _listed(sessions, on_install)


def test_each_workspace_lists_its_own_servers_models_and_every_other_provider(world):
    sessions, _db, owner, other_on_own, on_install = world

    assert _listed(sessions, owner) == {THEIRS, HOSTED}        # its own server: its own models only
    assert _listed(sessions, other_on_own) == {HOSTED}         # its own server, nothing added yet
    assert _listed(sessions, on_install) == {INSTALLS, HOSTED}  # the install's server: the install's list


def test_with_no_workspace_only_the_installs_list_is_listed(world):
    _sessions, db, owner, _other, _install = world

    assert {model.model_id for model in ModelRegistry(db).get_all_models()} == {INSTALLS, HOSTED}
    assert ModelRegistry(db).get_model(THEIRS, provider="own_server") is None
    assert ModelRegistry(db, owner).get_model(THEIRS, provider="own_server").model_id == THEIRS
