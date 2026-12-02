"""PRD-288 Wave 1 (§9.2, §9.3, §9.4): what the menu, the module list, the switches and a module's key read.

* No read on those paths loads a package's file texts: presence reads ``all_files_stored``, set when the
  package is stored. ``GET /api/modules``, ``GET /api/modules/{id}``, ``on``, ``off``, the menu's
  ``visible_modules`` and a module key's request send no statement that selects ``module_packages.files``.
* The workspace's plan is read once for a list of modules, not once for each (hosted edition).
* Each stored manifest is parsed once per process until it changes; a replaced package is seen at once by
  the process that replaced it, and one module's manifest is never served for another's.

Real Postgres, in a transaction rolled back at the end; the request context stands in for the caller.
"""
from __future__ import annotations

import contextvars
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event, text
from starlette.requests import Request

import config as config_module
from api import modules as modules_api
from config import config
from core.auth import hybrid
from core.auth.hybrid import get_request_context_hybrid
from core.auth.scopes import TASKS_WRITE
from core.database.database import get_db
from services.module_host import entitlement, manifest_cache
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, PackageRequest, add_package, package_of
from services.module_host.states import state_of, states_for_workspace
from services.module_host.visible import visible_modules
from tests import helpers_prd288_w1_modules as h

MODULES = "/api/modules"


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _client(db, ctx) -> TestClient:
    app = FastAPI()
    app.include_router(modules_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def _seed(db, ws, raw=None):
    raw = raw or h.manifest(h.module_id())
    return add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw,
                                          files=h.files_of(raw, h.ALL_TEXTS)), Actor(workspace_id=ws, user_id=None))


def _statements(test_engine, run):
    """``run()``'s answer and the SQL text of every statement it sent."""
    sent = []

    def record(conn, cursor, statement, parameters, context, executemany):
        sent.append(statement)

    event.listen(test_engine, "before_cursor_execute", record)
    try:
        return run(), sent
    finally:
        event.remove(test_engine, "before_cursor_execute", record)


def _resolve(db, token):
    request = Request({"type": "http", "method": "GET", "path": "/api/v1/tasks", "query_string": b"",
                       "path_params": {}, "headers": [(b"authorization", f"Bearer {token}".encode())],
                       "route": SimpleNamespace(path="/api/v1/tasks")})
    return contextvars.copy_context().run(hybrid._resolve_sdk_key_context, request, db,
                                          required_scope=TASKS_WRITE)


def test_no_read_on_the_hot_paths_loads_the_file_texts(db, ws, test_engine):
    mid = _seed(db, ws).module_id
    owner = _client(db, h.member(db, ws, "owner")[0])
    operator = h.operator(db, ws)
    db.expunge_all()  # every package is read again below, as a new request reads it

    def run():
        assert owner.get(MODULES).status_code == 200
        assert owner.get(f"{MODULES}/{mid}").json()["present"]["value"] is True
        key = owner.post(f"{MODULES}/{mid}/on", json={"scopes": list(h.SCOPES)}).json()["key"]
        assert [module.id for module in visible_modules(db, operator)] == [mid]
        assert _resolve(db, key["secret"]).module_id == mid
        assert owner.post(f"{MODULES}/{mid}/off").status_code == 200

    _, sent = _statements(test_engine, run)

    assert any("FROM module_packages" in statement for statement in sent)
    assert [statement for statement in sent if "module_packages.files" in statement] == []


def test_the_plan_is_read_once_for_a_list_of_modules(db, ws, test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    mids = [_seed(db, ws).module_id for _ in range(3)]
    monkeypatch.setattr(config_module, "PLAN_TIERS", {"basic": {"display_name": "Basic", "modules": mids[:2]}})
    db.execute(text("UPDATE workspaces SET plan = 'basic' WHERE id = CAST(:ws AS uuid)"), {"ws": str(ws)})
    db.commit()
    db.expire_all()

    allowed, sent = _statements(test_engine, lambda: {state.module_id: state.allowed.value
                                                       for state in states_for_workspace(db, ws)})

    assert [allowed[mid] for mid in mids] == [True, True, False]
    assert len([statement for statement in sent if "FROM workspaces" in statement]) == 1


def test_each_manifest_is_parsed_once_until_its_package_is_replaced(db, ws, monkeypatch):
    first, second = _seed(db, ws).module_id, _seed(db, ws).module_id
    parsed = []
    real = manifest_cache.parse_manifest
    monkeypatch.setattr(manifest_cache, "parse_manifest", lambda document: parsed.append(document["module"]["id"])
                        or real(document))
    manifest_cache.clear_cache()

    def ours():
        return sorted(mid for mid in parsed if mid in (first, second))

    for _ in range(3):
        for state in states_for_workspace(db, ws):
            assert state.manifest.id == state.module_id  # never another module's manifest
    assert ours() == sorted([first, second])

    newer = h.manifest(first, version="0.2.0", name="Renamed")
    _seed(db, ws, newer)  # the same transaction: its row's updated_at has not moved
    state = state_of(db, ws, package_of(db, first))
    assert (state.manifest.name, state.manifest.version) == ("Renamed", "0.2.0")
    assert ours() == sorted([first, second, first])
