"""PRD-285 US-402 (§5.12): adding a model on a workspace's own server, after a lock and in a race.

Since Wave 4 the install's row of a name is seeded beside a workspace's row of it, so a lock on the
install's own model server no longer takes a workspace's row over: its catalogue sync sets the row
inactive. In-memory SQLite over the real tables (``helpers_prd285_w1_own_server``):

- once the lock is lifted, that row is not "added": the name can be added again, and the add brings
  the same row back, active, with the sizes and abilities just given, never a second row; a call is
  sized by it, nothing remembered from before is used, and a second add is a 409;
- the row is the model added: no add writes a ``workspace_models`` row (PRD-287 US-306), and one an
  earlier release wrote is kept as it was when the row comes back, a quarantine with it;
- a retired row stays removable by its id;
- when the add meets the unique rule after the name check missed, the answer says the name is already
  added, never that the workspace has no server;
- an add never makes the install's row: ``add_row`` refuses an id that is not a workspace's, and
  writes the workspace's id whatever ``fields`` says.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.own_server_models as osm
from config import config
from core import context_guard as cg
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import own_server_models as own
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.model_policy_install import current_install_policy
from core.llm.own_server_catalog import sync_own_server_catalog
from core.llm.own_server_lock import sync_locked_own_server_catalog
from core.llm.providers import NO_KEY_PLACEHOLDER
from core.models.core import LLMModel, WorkspaceModel
from tests.helpers_prd285_w1_own_server import (
    OWN,
    SAVED,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    keys_read_as_stored,
    permitted_context,
    sqlite_sessions,
)

NAME = "llama3"
LOCKED = "locked-model"
MODELS = "/api/marketplace/llm/own-server/models"
FIRST_WINDOW = 32_768
NEW_SIZES = {"context_window": 65_536, "max_output_tokens": 3_072}


def _unlocked(monkeypatch) -> None:
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")


def _locked(monkeypatch) -> None:
    """A lock on the install's own model server allowing one model of the install's list, not ``NAME``."""
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    for setting in ("ENTERPRISE_ALLOWED_MODELS", "ENTERPRISE_DEFAULT_MODEL", "ENTERPRISE_SYSTEM_MODEL"):
        monkeypatch.setattr(config, setting, LOCKED)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://models.internal.example:8000/v1")
    monkeypatch.setattr(config, "OWN_MODEL_MODELS", json.dumps([{"model_id": LOCKED, "context_window": 131_072}]))
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)


@pytest.fixture
def world(monkeypatch):
    """One workspace on its own model server, no lock."""
    _unlocked(monkeypatch)
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    monkeypatch.setattr(cg, "_context_windows", type(cg._context_windows)())
    monkeypatch.setattr(osm, "callable_providers", lambda _db, _ws: {OWN})  # no credential store or env lookups
    sessions = sqlite_sessions()
    monkeypatch.setattr(own, "_open_session", sessions)  # the no-row-no-run check reads this database
    db = sessions()
    first = add_workspace(db, own_server=True, name="First")
    yield SimpleNamespace(db=db, sessions=sessions, first=first)
    db.close()


def _client(world, workspace_id=None) -> TestClient:
    app = FastAPI()
    app.include_router(osm.router)

    def _db():
        session = world.sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(
        world.first if workspace_id is None else workspace_id)
    return TestClient(app)


def _installs(world, row_id: int) -> list:
    """The workspace's ``workspace_models`` rows of ``row_id``: none since PRD-287 US-306, unless an
    earlier release wrote one."""
    world.db.expire_all()
    return world.db.query(WorkspaceModel).filter_by(workspace_id=world.first, model_id=row_id).all()


def _retired_by_a_lock_then_lifted(world, monkeypatch, row_id: Optional[int] = None) -> int:
    """The workspace's ``NAME`` row (added here unless given), retired by the real lock sync; the lock
    then lifted."""
    if row_id is None:
        row_id = add_workspace_model(world.db, world.first, NAME, window=FIRST_WINDOW).id
    _locked(monkeypatch)
    sync_own_server_catalog(world.db, config.OWN_MODEL_MODELS)
    sync_locked_own_server_catalog(world.db, current_install_policy())
    _unlocked(monkeypatch)
    world.db.expire_all()
    assert world.db.get(LLMModel, row_id).status == own.INACTIVE
    return row_id


def _call() -> LLMConfig:
    return LLMConfig(provider=LLMProvider.OWN_SERVER, model=NAME, api_key=NO_KEY_PLACEHOLDER, max_tokens=1_024,
                     base_url=SAVED, endpoint_from_key=True)


def _rows_of_the_name(world) -> list:
    world.db.expire_all()
    return world.db.query(LLMModel).filter_by(serving_provider=OWN, model_id=NAME, workspace_id=world.first).all()


# ── a row a lock retired ───────────────────────────────────────────────────


def test_a_retired_row_is_not_added_and_its_name_is_no_clash(world, monkeypatch):
    _retired_by_a_lock_then_lifted(world, monkeypatch)
    assert NAME not in own.added_names(world.db, world.first)
    assert own.name_taken_sentence(world.db, NAME, world.first) is None


def test_adding_the_name_again_brings_the_same_row_back_with_the_new_sizes(world, monkeypatch):
    row_id = _retired_by_a_lock_then_lifted(world, monkeypatch)
    client = _client(world)

    answer = client.post(MODELS, json={"model_id": NAME, **NEW_SIZES, "supports_vision": True})

    assert (answer.status_code, answer.json()["id"]) == (201, row_id)
    [row] = _rows_of_the_name(world)
    assert (row.id, row.status, row.context_window, row.max_output_tokens, row.supports_vision) == (
        row_id, own.ACTIVE, NEW_SIZES["context_window"], NEW_SIZES["max_output_tokens"], True)
    assert _installs(world, row_id) == []  # the row is the model added (PRD-287 US-306)
    assert NAME in own.added_names(world.db, world.first)
    assert cg.get_context_window(NAME, world.db, provider=OWN, workspace_id=world.first) == NEW_SIZES["context_window"]
    own.refuse_a_model_not_added(_call(), world.first)  # no raise: the call has its row again

    again = client.post(MODELS, json={"model_id": NAME, **NEW_SIZES})
    assert (again.status_code, again.json()["detail"]) == (409, own.ALREADY_ADDED.format(model_id=NAME))
    assert len(_rows_of_the_name(world)) == 1


def test_a_window_remembered_from_before_the_lock_is_forgotten_when_the_row_comes_back(world, monkeypatch):
    row_id = add_workspace_model(world.db, world.first, NAME, window=FIRST_WINDOW).id
    assert cg.get_context_window(NAME, world.db, provider=OWN, workspace_id=world.first) == FIRST_WINDOW
    _retired_by_a_lock_then_lifted(world, monkeypatch, row_id)

    assert _client(world).post(MODELS, json={"model_id": NAME, **NEW_SIZES}).status_code == 201

    assert cg.get_context_window(NAME, world.db, provider=OWN, workspace_id=world.first) == NEW_SIZES["context_window"]


def test_an_install_row_an_earlier_release_wrote_is_kept_as_it_was_when_the_row_comes_back(world, monkeypatch):
    row_id = add_workspace_model(world.db, world.first, NAME, window=FIRST_WINDOW).id
    world.db.add(WorkspaceModel(workspace_id=world.first, model_id=row_id, is_active=False, source="marketplace",
                                approval_status="quarantined"))  # as a release before PRD-287 US-306 left it
    world.db.commit()
    _retired_by_a_lock_then_lifted(world, monkeypatch, row_id)

    assert _client(world).post(MODELS, json={"model_id": NAME, **NEW_SIZES}).status_code == 201

    [install] = _installs(world, row_id)
    assert (install.is_active, install.approval_status) == (False, "quarantined")  # the workspace's own restriction
    assert NAME in own.added_names(world.db, world.first)


def test_a_retired_row_stays_removable_by_its_id(world, monkeypatch):
    row_id = _retired_by_a_lock_then_lifted(world, monkeypatch)
    assert _client(world).delete(f"{MODELS}/{row_id}").status_code == 204
    assert _rows_of_the_name(world) == []


# ── the add race's answer ──────────────────────────────────────────────────


def test_a_clash_the_name_check_missed_is_answered_already_added(world, monkeypatch):
    add_workspace_model(world.db, world.first, NAME, window=FIRST_WINDOW)
    monkeypatch.setattr(own, "name_taken_sentence", lambda *_args: None)  # missed before and after the clash

    answer = _client(world).post(MODELS, json={"model_id": NAME, "context_window": FIRST_WINDOW})

    assert (answer.status_code, answer.json()["detail"]) == (409, own.ALREADY_ADDED.format(model_id=NAME))
    assert [row.context_window for row in _rows_of_the_name(world)] == [FIRST_WINDOW]


# ── an add never makes the install's row ───────────────────────────────────


def _fields(workspace_id=None) -> dict:
    return own.row_fields(NAME, FIRST_WINDOW, 4_096, supports_functions=True, supports_vision=False,
                          display_name=None, workspace_id=workspace_id)


@pytest.mark.parametrize("workspace_id", [None, "", "not-a-workspace"])
def test_add_row_refuses_an_id_that_is_not_a_workspaces(world, workspace_id):
    with pytest.raises(ValueError, match=re.escape(own.NO_WORKSPACE)):
        own.add_row(world.db, workspace_id, _fields())
    world.db.rollback()
    assert world.db.query(LLMModel).filter_by(model_id=NAME).count() == 0


def test_add_row_writes_the_workspaces_id_whatever_the_fields_say(world):
    row = own.add_row(world.db, str(world.first), _fields(workspace_id=None))
    world.db.commit()
    assert row.workspace_id == world.first
    assert _installs(world, row.id) == []  # the row is the model added (PRD-287 US-306)


def test_the_route_with_an_id_that_is_not_a_workspaces_makes_no_row(world):
    answer = _client(world, "not-a-workspace").post(MODELS, json={"model_id": NAME, "context_window": FIRST_WINDOW})
    assert answer.status_code == 409
    world.db.expire_all()
    assert world.db.query(LLMModel).filter_by(model_id=NAME).count() == 0
