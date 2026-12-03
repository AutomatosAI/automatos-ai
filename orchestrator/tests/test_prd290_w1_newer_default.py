"""PRD-290 Wave 1 (US-103, second box) — a newer package never overwrites a copy; it offers a newer default.

* A newer package leaves the workspace's copy as it is, also through switching off and on again; the module's row
  lists the copy under ``newer_defaults`` with the two versions and the fields that differ (the copy's value and
  the default's). An unchanged document is not listed.
* ``POST /api/modules/{id}/defaults/{kind}/{key}/replace`` (``workspace:manage``, a plain ``def``) replaces the copy's
  fields and version with the default's, keeps its status, writes an audit row naming the copy, the versions and
  the fields, and the row lists it no more. Again is 409; an editor is 403. A Playbook's replaced steps stay on the
  workspace's copy of the module's agent.

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

import inspect

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import modules as modules_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from core.models.core import Agent, WorkflowTemplate
from core.workspaces.audit import AuditLog
from services.module_host import entitlement, module_defaults, switching
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor
from services.module_host.replacing import DEFAULT_REPLACED
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b

NEWER_DESCRIPTION = "Keeps the watch and hands it over."
NEWER_PROMPT = "Gather the night's notes about {{ topic }}."
REPLACE = "/api/modules/{mid}/defaults/{kind}/{key}/replace"


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def world(db):
    ws = h.workspace(db)
    b.auto(db, ws)
    db.commit()
    crew = b.crew()
    crew.package = b.add(db, ws, crew)
    crew.actor = Actor(workspace_id=ws, user_id=None)
    switching.switch_on(db, crew.actor, crew.package, [])
    crew.ws = ws
    crew.watch = b.copies(db, ws, crew.id)["Watchkeeper"].id
    crew.playbook = next(iter(b.playbook_copies(db, ws, crew.id).values())).id
    return crew


def _client(db, ws, role="owner"):
    app = FastAPI()
    app.include_router(modules_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: h.member(db, ws, role)[0]
    return TestClient(app)


def _newer_files(world, *, playbook_prompt=None):
    files = b.crew_files(world.ids.watch, world.ids.mate, world.ids.playbook, agent_version="1.1.0",
                         watch_description=NEWER_DESCRIPTION)
    if playbook_prompt is not None:
        doc = b.playbook_doc("Morning watch", world.ids.watch, ext=world.ids.playbook, version="1.1.0")
        doc["playbook"]["steps"][0]["prompt_template"] = playbook_prompt
        files["parts/crew/morning-watch.json"] = b.as_text(doc)
    return files


def _add_newer(db, world, **changes):
    files = _newer_files(world, **changes)
    world.package = b.add(db, world.ws, world, files=files, manifest=b.item_manifest(world.id, files, version="0.2.0"))
    return files


def _row(db, world):
    return _client(db, world.ws).get(f"/api/modules/{world.id}").json()


def test_the_replace_route_is_plain_def_for_a_manager():
    assert not inspect.iscoroutinefunction(modules_api.replace_module_default)
    route = next(r for r in modules_api.router.routes if r.path == "/api/modules/{module_id}/defaults/{kind}/{key}/replace")
    gates = [getattr(d.dependency, PERMISSION_MARKER_ATTR, None) for d in route.dependencies]
    assert gates == ["workspace:manage"]


def test_a_newer_package_leaves_the_copy_and_lists_its_newer_default(db, world):
    before = db.get(Agent, world.watch).version
    _add_newer(db, world)
    switching.switch_off(db, world.actor, world.package)
    switching.switch_on(db, world.actor, world.package, [])
    db.expire_all()

    copy = db.get(Agent, world.watch)
    assert (copy.description, copy.version, copy.status) == ("Keeps the watch.", before, "active")
    (newer,) = _row(db, world)["newer_defaults"]
    assert (newer["kind"], newer["key"], newer["name"], newer["copy_id"]) == (
        "agent", world.ids.watch, "Watchkeeper", world.watch)
    assert newer["copy_version"] == before and newer["new_version"].startswith("1.1.0+")
    assert newer["fields"] == [{"field": "description", "current": "Keeps the watch.", "default": NEWER_DESCRIPTION}]


def test_replacing_takes_the_default_keeps_the_status_and_writes_an_audit_row(db, world):
    _add_newer(db, world)
    switching.switch_off(db, world.actor, world.package)
    answer = _client(db, world.ws).post(REPLACE.format(mid=world.id, kind="agent", key=world.ids.watch))

    assert answer.status_code == 200
    replaced = answer.json()["replaced"]
    assert replaced["fields"] == ["description"] and replaced["to_version"].startswith("1.1.0+")
    db.expire_all()
    copy = db.get(Agent, world.watch)
    assert (copy.description, copy.version, copy.status) == (NEWER_DESCRIPTION, replaced["to_version"], "paused")
    (audit,) = db.query(AuditLog).filter(AuditLog.resource_id == world.id, AuditLog.action == DEFAULT_REPLACED).all()
    assert audit.workspace_id == world.ws
    assert audit.details == {"kind": "agent", "key": world.ids.watch, "copy_id": world.watch,
                             "from_version": replaced["from_version"], "to_version": replaced["to_version"],
                             "fields": ["description"]}
    assert answer.json()["module"]["newer_defaults"] == []

    again = _client(db, world.ws).post(REPLACE.format(mid=world.id, kind="agent", key=world.ids.watch))
    assert again.status_code == 409
    assert again.json()["detail"] == module_defaults.NOTHING_NEWER.format(kind="agent")


def test_a_replaced_playbook_takes_the_new_steps_on_the_workspace_s_copy_of_its_agent(db, world):
    _add_newer(db, world, playbook_prompt=NEWER_PROMPT)
    newer = {item["key"]: item for item in _row(db, world)["newer_defaults"]}
    assert [field["field"] for field in newer[world.ids.playbook]["fields"]] == ["steps"]

    answer = _client(db, world.ws).post(REPLACE.format(mid=world.id, kind="playbook", key=world.ids.playbook))

    assert answer.status_code == 200
    db.expire_all()
    playbook = db.get(WorkflowTemplate, world.playbook)
    assert playbook.steps[0]["prompt_template"] == NEWER_PROMPT
    assert playbook.steps[0]["agent_id"] == world.watch


def test_an_editor_cannot_replace_and_nothing_changes(db, world):
    _add_newer(db, world)
    answer = _client(db, world.ws, role="editor").post(REPLACE.format(mid=world.id, kind="agent", key=world.ids.watch))
    assert answer.status_code == 403
    db.expire_all()
    assert db.get(Agent, world.watch).description == "Keeps the watch."


def test_an_unknown_kind_is_refused_by_the_route(db, world):
    answer = _client(db, world.ws).post(REPLACE.format(mid=world.id, kind="skill", key="watch-handover"))
    assert answer.status_code == 422
