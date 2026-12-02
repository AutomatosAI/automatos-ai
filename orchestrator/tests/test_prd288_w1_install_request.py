"""PRD-288 Wave 1 (§4.4, §9.3; US-105): asking for a module the install does not have.

* ``POST /api/modules/{module_id}/install-request`` is plain ``def``, for ``workspace:manage``; an editor
  and a server key are 403, an unknown module 404.
* For a module the workspace may use and the install does not have, it files one board ticket: in the
  Inbox, ``review_mode`` human, tagged ``module-install`` and ``module:<id>``, its title naming the
  module and version, its description saying what is missing and the change that adds each piece
  (files, a service part's chart and images then the operator's confirmation, a built-in part's
  release of core), ``source_type`` ``module_install``. The workspace's row names the ticket and an
  audit row is written, in the same commit.
* Asking again while the ticket is open answers the same ticket; once it has ended, a new one is filed.
* A module the install has, or one the workspace may not use, is 409 with the reason; nothing is filed.
* Each workspace files and sees its own.

Real Postgres, in a transaction rolled back at the end; the request context stands in for the caller.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import module_packages as packages_api
from api import modules as modules_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from core.models.core import BoardTask
from core.models.module_host import WorkspaceModule
from core.workspaces.audit import AuditLog
from services.module_host import entitlement, install_request
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.packages import Actor, PackageRequest, add_package
from services.module_host.presence import FILES_MISSING, SERVICES_UNCONFIRMED
from tests import helpers_prd288_w1_modules as h

ORCH = Path(__file__).resolve().parents[1]
MODULES = "/api/modules"
PATH = "/api/modules/{module_id}/install-request"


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


@pytest.fixture
def client_for(db):
    def make(ctx) -> TestClient:
        app = FastAPI()
        app.include_router(modules_api.router)
        app.include_router(packages_api.router)
        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        return TestClient(app)

    return make


@pytest.fixture
def owner(db, ws, client_for):
    return client_for(h.member(db, ws, "owner")[0])


def _known(db, ws, raw, files=None):
    """The install knows the module: its manifest, with ``files`` (none by default)."""
    return add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=files or {}),
                       Actor(workspace_id=ws, user_id=None))


def _ask(client, mid):
    return client.post(f"{MODULES}/{mid}/install-request")


def _tickets(db, ws, mid):
    db.expire_all()
    return (db.query(BoardTask).filter(BoardTask.workspace_id == ws, BoardTask.source_id == mid,
                                       BoardTask.source_type == install_request.SOURCE_TYPE).all())


def _allow_every_module():
    entitlement.REGISTRY.register_provider("contract", lambda session, workspace_id, manifest: Answer(allowed=True))


# --------------------------------------------------------------------------- the route's shape


def test_the_route_is_plain_def_for_a_manager_and_in_the_manifest():
    assert not inspect.iscoroutinefunction(modules_api.request_module_install)
    route = next(r for r in modules_api.router.routes if r.path == PATH and "POST" in r.methods)
    gates = [d.dependency for d in route.dependencies]
    assert [getattr(g, PERMISSION_MARKER_ATTR, None) for g in gates] == ["workspace:manage"]
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text())
    assert {"method": "POST", "path": PATH} in manifest["routes"]


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_a_caller_who_does_not_manage_the_workspace_cannot_ask(db, ws, client_for, role):
    mid = _known(db, ws, h.manifest(h.module_id())).module_id
    assert _ask(client_for(h.member(db, ws, role)[0]), mid).status_code == 403
    assert _tickets(db, ws, mid) == []


def test_a_server_key_cannot_ask(db, ws, client_for):
    mid = _known(db, ws, h.manifest(h.module_id())).module_id
    assert _ask(client_for(h.server_key(ws)), mid).status_code == 403
    assert _tickets(db, ws, mid) == []


def test_an_unknown_module_is_404(owner):
    assert _ask(owner, "acme.unknown").status_code == 404


# --------------------------------------------------------------------------- the ticket


def test_a_manager_asks_for_a_module_and_one_ticket_is_filed_with_the_row(db, ws, owner):
    mid = h.module_id()
    _known(db, ws, h.manifest(mid, name="Stock", version="0.3.0"))

    answer = _ask(owner, mid)
    assert answer.status_code == 200
    body = answer.json()
    assert set(body) == {"task_id", "number", "already_filed"} and body["already_filed"] is False
    (task,) = _tickets(db, ws, mid)
    assert body["task_id"] == task.id and body["number"]
    assert (task.status, task.review_mode, task.assigned_agent_id) == ("inbox", "human", None)
    assert task.tags == [install_request.INSTALL_TAG, f"module:{mid}"]
    assert task.title == install_request.TITLE.format(name="Stock", version="0.3.0", module=mid)
    assert FILES_MISSING in task.description
    assert install_request.FILES_STEP.format(module=mid) in task.description
    assert task.created_by_type == "user"

    db.expire_all()
    assert db.get(WorkspaceModule, (ws, mid)).install_request_task_id == task.id
    audit = db.query(AuditLog).filter(AuditLog.workspace_id == ws, AuditLog.resource_id == mid,
                                      AuditLog.action == install_request.INSTALL_REQUESTED).one()
    assert audit.details["task_id"] == task.id
    row = owner.get(f"{MODULES}/{mid}").json()
    assert row["install_request"] == {"task_id": task.id, "number": body["number"]}


def test_asking_again_while_it_is_open_answers_the_same_ticket(db, ws, owner):
    mid = _known(db, ws, h.manifest(h.module_id())).module_id
    first = _ask(owner, mid).json()
    again = _ask(owner, mid)
    assert again.status_code == 200
    assert again.json() == {**first, "already_filed": True}
    assert len(_tickets(db, ws, mid)) == 1


def test_once_the_ticket_has_ended_asking_files_a_new_one(db, ws, owner):
    mid = _known(db, ws, h.manifest(h.module_id())).module_id
    first = _ask(owner, mid).json()
    db.query(BoardTask).filter(BoardTask.id == first["task_id"]).update({"status": "done"})
    db.commit()
    second = _ask(owner, mid).json()
    assert second["already_filed"] is False and second["task_id"] != first["task_id"]
    assert len(_tickets(db, ws, mid)) == 2


def test_a_service_part_names_its_chart_and_images_then_the_operator_s_confirmation(db, ws, owner):
    _allow_every_module()
    mid = h.module_id()
    part = h.service_part("worker")
    _known(db, ws, h.manifest(mid, parts=[part]))
    _ask(owner, mid)
    (task,) = _tickets(db, ws, mid)
    assert SERVICES_UNCONFIRMED in task.description
    assert part["chart"] in task.description and part["images"][0] in task.description
    assert "confirms its services run" in task.description
    assert install_request.FILES_STEP.format(module=mid) not in task.description


def test_a_built_in_part_arrives_with_a_release_of_core(db, ws, owner):
    _allow_every_module()
    mid = h.module_id()
    _known(db, ws, h.manifest(mid, parts=[h.built_in_part()], version="0.4.0"))
    _ask(owner, mid)
    (task,) = _tickets(db, ws, mid)
    assert install_request.BUILT_IN_STEP.format(module=mid, version="0.4.0") in task.description


# --------------------------------------------------------------------------- refused


def test_a_module_the_install_has_is_409_and_files_nothing(db, ws, owner):
    raw = h.manifest(h.module_id())
    mid = _known(db, ws, raw, h.files_of(raw, h.ALL_TEXTS)).module_id
    answer = _ask(owner, mid)
    assert (answer.status_code, answer.json()["detail"]) == (409, install_request.ALREADY_HERE.format(module=mid))
    assert _tickets(db, ws, mid) == []


def test_a_module_the_workspace_may_not_use_is_409_with_the_reason(db, ws, owner):
    entitlement.REGISTRY.register_provider(
        "contract", lambda session, workspace_id, manifest: Answer(allowed=False, reason="Not in the contract."))
    mid = _known(db, ws, h.manifest(h.module_id())).module_id
    answer = _ask(owner, mid)
    assert answer.status_code == 409 and "Not in the contract." in answer.json()["detail"]
    assert _tickets(db, ws, mid) == []


def test_each_workspace_asks_for_its_own(db, ws, owner, client_for):
    mid = _known(db, ws, h.manifest(h.module_id())).module_id
    other = h.workspace(db)
    mine = _ask(owner, mid).json()
    theirs = _ask(client_for(h.member(db, other, "owner")[0]), mid).json()
    assert theirs["already_filed"] is False and theirs["task_id"] != mine["task_id"]
    assert [t.id for t in _tickets(db, ws, mid)] == [mine["task_id"]]
    assert [t.id for t in _tickets(db, other, mid)] == [theirs["task_id"]]
