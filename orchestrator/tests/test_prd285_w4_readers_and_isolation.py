"""PRD-285 US-402 (§5.12): with one name on several servers, every reader picks the serving server's row.

Since Wave 4 a model name is held once per server: two workspaces may each have ``llama3`` on their own
model servers, and the install's list (``OWN_MODEL_MODELS``, seeded and installed for every workspace)
may hold it too. A workspace must never see, install, change, remove, be judged by or be sized by
another workspace's row, by name or by row id, and a workspace on its own server never falls back to
the install's row. In-memory SQLite over the real tables (``helpers_prd285_w1_own_server``):

- the lists (``/installed``, ``/models``, ``/installed-ids``, Auto's ``platform_list_workspace_models``)
  and the registry give each workspace its own server's row of the name, once;
- detail, compare, install and uninstall by name act on the caller's server's row only;
- change and remove by row id reach only the caller's own row, and another workspace's agents never
  block a removal;
- the policy judges the caller's own install, and an agent's retired-route check reads no
  ``own_server`` row (a name there is no longer one row);
- two adds of one name racing in one workspace give one row and a 409 with the reason;
- under a lock on the install's own model server, with a workspace's row and the install's row of one
  name both present, only the install's row is active, listed and called.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.llm_marketplace as mp
import api.own_server_models as osm
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import own_server_models as own
from core.llm.model_registry import ModelRegistry
from core.llm.own_server_catalog import sync_own_server_catalog
from core.models.core import LLMModel, WorkspaceModel
from tests.helpers_prd285_w1_own_server import (
    OWN,
    add_agent,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    keys_read_as_stored,
    permitted_context,
    sqlite_sessions,
)

NAME = "llama3"
MARKETPLACE = "/api/marketplace/llm"
MODELS = f"{MARKETPLACE}/own-server/models"
WINDOWS = {"first": 49_152, "second": 65_536, "install": 131_072}
OTHER_ADDRESS = "http://10.0.0.6:8000/v1"


@pytest.fixture
def world(monkeypatch):
    """Two workspaces on their own servers and one on the install's, ``llama3`` on all three servers,
    the install's row seeded and installed for every workspace as start-up does."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    for module in (mp, osm):  # no credential store or env lookups: the providers a workspace can call
        monkeypatch.setattr(module, "_get_available_providers", lambda _db, _ws: {OWN})
    sessions = sqlite_sessions()
    db = sessions()
    first = add_workspace(db, own_server=True, name="First")
    second = add_workspace(db, own_server=True, name="Second", address=OTHER_ADDRESS)
    on_install = add_workspace(db, name="On the install's server")
    rows = {"first": add_workspace_model(db, first, NAME, window=WINDOWS["first"]),
            "second": add_workspace_model(db, second, NAME, window=WINDOWS["second"])}
    sync_own_server_catalog(db, json.dumps([{"model_id": NAME, "context_window": WINDOWS["install"]}]))
    rows["install"] = own.row_for_call(db, NAME, None)
    yield SimpleNamespace(db=db, sessions=sessions, first=first, second=second, on_install=on_install, rows=rows)
    db.close()


def _client(world, workspace_id) -> TestClient:
    app = FastAPI()
    app.include_router(osm.router)
    app.include_router(mp.router)

    def _db():
        session = world.sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    return TestClient(app)


def _everyone(world):
    """(workspace, the window of the row its calls use) for each of the three."""
    return ((world.first, WINDOWS["first"]), (world.second, WINDOWS["second"]), (world.on_install, WINDOWS["install"]))


def _windows_of_the_name(listed) -> list:
    return [m["context_window"] for m in listed if m["model_id"] == NAME]


def _install_of(world, workspace, key):
    world.db.expire_all()
    return world.db.query(WorkspaceModel).filter_by(workspace_id=workspace, model_id=world.rows[key].id).one_or_none()


# ── lists ──────────────────────────────────────────────────────────────────


def test_every_list_gives_each_workspace_its_own_servers_row_once(world):
    from modules.tools.discovery.handlers_marketplace import list_workspace_models

    for workspace, window in _everyone(world):
        client = _client(world, workspace)
        assert _windows_of_the_name(client.get(f"{MARKETPLACE}/installed").json()) == [window]
        assert _windows_of_the_name(client.get(f"{MARKETPLACE}/models").json()) == [window]
        assert client.get(f"{MARKETPLACE}/installed-ids").json()["routes"].count(f"{OWN}:{NAME}") == 1
        listed = asyncio.run(list_workspace_models(world.db, workspace, {}))["models"]
        assert [m["context_length"] for m in listed if m["model_id"] == NAME] == [window]
        registry = ModelRegistry(world.db, workspace)
        assert registry.get_model(NAME, provider=OWN).context_window == window
        assert [m.context_window for m in registry.get_all_models() if m.model_id == NAME] == [window]


# ── by name: detail, compare, install, uninstall ───────────────────────────


def test_detail_and_compare_show_the_callers_servers_row(world):
    for workspace, window in _everyone(world):
        client = _client(world, workspace)
        detail = client.get(f"{MARKETPLACE}/models/{NAME}", params={"provider": OWN})
        assert (detail.status_code, detail.json()["context_window"]) == (200, window)
        compared = client.get(f"{MARKETPLACE}/compare", params={"ids": f"{OWN}:{NAME},{NAME}"})
        assert [m["context_window"] for m in compared.json()["models"]] == [window, window]


def test_install_and_uninstall_by_name_act_on_the_callers_servers_row_only(world):
    first = _client(world, world.first)
    assert first.post(f"{MARKETPLACE}/models/{NAME}/uninstall", params={"provider": OWN}).status_code == 200
    assert _install_of(world, world.first, "first").is_active is False
    assert _install_of(world, world.first, "install").is_active is True  # the install's row: another server's
    assert _install_of(world, world.second, "second").is_active is True

    assert first.post(f"{MARKETPLACE}/models/{NAME}/install", params={"provider": OWN}).status_code == 200
    assert _install_of(world, world.first, "first").is_active is True

    on_install = _client(world, world.on_install)
    assert on_install.post(f"{MARKETPLACE}/models/{NAME}/install", params={"provider": OWN}).status_code == 200
    for key in ("first", "second"):  # never another workspace's row
        assert _install_of(world, world.on_install, key) is None


# ── by row id: change and remove ───────────────────────────────────────────


def test_another_workspaces_row_of_the_same_name_cannot_be_changed_or_removed(world):
    first = _client(world, world.first)
    for key in ("second", "install"):
        row_id = world.rows[key].id
        assert first.patch(f"{MODELS}/{row_id}", json={"context_window": 32_768}).status_code == 404
        assert first.delete(f"{MODELS}/{row_id}").status_code == 404
    world.db.expire_all()
    rows = world.db.query(LLMModel).filter(LLMModel.model_id == NAME).all()
    assert sorted(row.context_window for row in rows) == sorted(WINDOWS.values())


def test_removing_a_row_leaves_the_others_and_is_never_blocked_by_another_workspaces_agent(world):
    add_agent(world.db, world.second, "Second's analyst", NAME)
    first = _client(world, world.first)

    assert first.delete(f"{MODELS}/{world.rows['first'].id}").status_code == 204

    world.db.expire_all()
    owners = {row.workspace_id for row in world.db.query(LLMModel).filter(LLMModel.model_id == NAME)}
    assert owners == {world.second, None}
    assert _client(world, world.second).delete(f"{MODELS}/{world.rows['second'].id}").status_code == 409


# ── the policy and an agent's route ────────────────────────────────────────


def test_the_policy_judges_the_callers_own_servers_install_of_the_name(world):
    from core.llm.model_policy import check_model_for_agent

    for workspace in (world.on_install, world.first):  # each quarantines its install of the install's row
        _install_of(world, workspace, "install").approval_status = "quarantined"
        world.db.commit()  # before the next _install_of: its expire_all() would drop a change not yet saved
    assert all(_install_of(world, workspace, "install").approval_status == "quarantined"
               for workspace in (world.on_install, world.first))

    refused, reason = check_model_for_agent(world.db, world.on_install, NAME, orchestrator_seat=False, provider=OWN)
    assert refused is False and "quarantined" in reason
    for workspace in (world.first, world.second):  # judged by their own rows' installs, never the install's
        assert check_model_for_agent(world.db, workspace, NAME, orchestrator_seat=False, provider=OWN) == (
            True, "allowed")


def test_an_agents_retired_route_check_reads_no_own_server_row(world):
    from core.llm.model_refusals import unavailable_reason

    agent = add_agent(world.db, world.first, "Analyst", NAME)
    assert unavailable_reason(world.db, agent) is None  # three rows of one name: never read by name


# ── two adds racing in one workspace ───────────────────────────────────────


def test_two_adds_of_one_name_racing_in_one_workspace_give_one_row_and_a_409(world, monkeypatch):
    checks = []
    real = own.name_taken_sentence

    def _first_check_misses(db, model_id, workspace_id):  # the other add lands between check and insert
        checks.append(model_id)
        return None if len(checks) == 1 else real(db, model_id, workspace_id)

    monkeypatch.setattr(own, "name_taken_sentence", _first_check_misses)
    answer = _client(world, world.first).post(MODELS, json={"model_id": NAME, "context_window": 32_768})

    assert (answer.status_code, answer.json()["detail"]) == (409, own.ALREADY_ADDED.format(model_id=NAME))
    world.db.expire_all()
    assert world.db.query(LLMModel).filter_by(model_id=NAME, workspace_id=world.first).count() == 1


# ── under a lock on the install's own model server ─────────────────────────


def _own_server_lock(monkeypatch) -> None:
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", NAME)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", NAME)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", NAME)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://models.internal.example:8000/v1")
    monkeypatch.setattr(config, "OWN_MODEL_MODELS", json.dumps([{"model_id": NAME, "context_window": WINDOWS["install"]}]))
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)


def test_under_the_lock_only_the_installs_row_of_the_name_is_active_listed_and_called(world, monkeypatch):
    from core.llm.model_policy_install import current_install_policy
    from core.llm.own_server_lock import sync_locked_own_server_catalog

    _own_server_lock(monkeypatch)
    sync_own_server_catalog(world.db, config.OWN_MODEL_MODELS)
    sync_locked_own_server_catalog(world.db, current_install_policy())

    world.db.expire_all()
    active = world.db.query(LLMModel).filter(LLMModel.model_id == NAME, LLMModel.status == own.ACTIVE).all()
    assert [(row.id, row.workspace_id) for row in active] == [(world.rows["install"].id, None)]
    for workspace, _window in _everyone(world):
        assert _windows_of_the_name(_client(world, workspace).get(f"{MARKETPLACE}/installed").json()) == [
            WINDOWS["install"]]
        assert own.own_server_row(world.db, NAME, workspace).id == world.rows["install"].id
