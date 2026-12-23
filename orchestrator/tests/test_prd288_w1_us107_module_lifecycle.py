"""PRD-288 Wave 1, US-107: a throwaway module, from its package to its removal, over HTTP.

The routes are mounted as the app mounts them (modules, packages, menu and the board) and called
through a test client. A person's request context stands in for their sign-in, as the neighbouring
route tests do; the module's key is the real thing: its bearer goes through the board's own key lanes
(``core/auth/server_key_gate.py`` and ``hybrid.require_task_context``), which open sessions of their
own, so this file commits what it writes and sweeps it away at the end.

The walk: an operator adds a data-only package in a namespace that is not reserved; a member sees
it off and not visible, and an editor cannot switch it on; a manager is refused with scopes other
than the manifest's (nothing minted), then switches it on and its key is minted once with exactly
those scopes; it is visible by the permission-key rule and has its menu section after core's; the
key files a ticket tagged ``module:<id>`` and an audit row names the module; a read-only provider
lets the key read and refuses its write; a provider that does not allow it refuses the key and hides
the module; switching off revokes the key and removes the section and keeps the row, the ticket and
the audit rows; switching on again mints a new key on the same row; the operator removes the
package and the workspace's row stays; an ``automatos`` package without a signature is refused; a
second workspace sees none of it; and a manifest-only module is asked for with one ticket.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import board_tasks as board_api
from api import menu as menu_api
from api import module_packages as packages_api
from api import modules as modules_api
from config import config
from core.auth import module_key_gate
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import BoardTask
from core.models.module_host import ModulePackage, WorkspaceModule
from core.models.sdk_api_keys import SdkApiKey
from core.workspaces.audit import AuditLog
from services.module_host import entitlement, install_request, states, switching
from services.module_host.entitlement import Answer, ProviderRegistry
from tests import helpers_prd288_w1_modules as h
from tests.helpers_audit_rows import remove_audit_rows

MODULES = "/api/modules"
TASKS = "/api/v1/tasks"
SCOPES = ("tasks:read", "tasks:write")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def world(new_session, monkeypatch):
    """Two workspaces, the local operator, a member of each role in the first and an owner in the
    second, all committed; swept at the end with every module package this test added."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    s = new_session()
    ws, other = h.workspace(s), h.workspace(s)
    people = {role: h.member(s, ws, role) for role in ("owner", "admin", "editor", "viewer")}
    other_owner = h.member(s, other, "owner")
    operator = h.operator(s, ws)
    s.close()
    world = SimpleNamespace(ws=ws, other=other, operator=operator, ctx={r: p[0] for r, p in people.items()},
                            other_owner=other_owner[0], modules=[],
                            users=[p[1] for p in people.values()] + [other_owner[1],
                                                                     operator.user.raw_claims["user_id"]])
    yield world
    _sweep(new_session.sweep(), world)


def _sweep(s, world) -> None:
    spaces = [str(world.ws), str(world.other)]
    remove_audit_rows(s, "CAST(workspace_id AS text) = ANY(:w)", w=spaces)
    for table in ("workspace_modules", "board_tasks", "sdk_api_keys", "workspace_members"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id = ANY(CAST(:ws AS uuid[]))"),  # noqa: S608
                  {"ws": spaces})
    s.execute(text("DELETE FROM module_packages WHERE module_id = ANY(:ids)"), {"ids": world.modules})
    s.execute(text("DELETE FROM workspaces WHERE id = ANY(CAST(:ws AS uuid[]))"), {"ws": spaces})
    s.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": world.users})
    s.commit()
    s.close()


@pytest.fixture
def app_for(new_session):
    """A client on the modules, packages, menu and board routers; ``ctx`` stands in for a person's
    sign-in, and None leaves the real lanes in place for a key's bearer."""

    def committed():
        s = new_session()
        try:
            yield s
        finally:
            s.close()

    def make(ctx=None, bearer=None) -> TestClient:
        app = FastAPI()
        for router in (modules_api.router, packages_api.router, menu_api.router, board_api.router):
            app.include_router(router)
        app.dependency_overrides[get_db] = committed
        if ctx is not None:
            app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
        return TestClient(app, headers=headers)

    return make


def _read(new_session, query):
    s = new_session()
    try:
        return query(s)
    finally:
        s.close()


def _keys(new_session, ws, mid, active=None):
    def query(s):
        q = s.query(SdkApiKey).filter(SdkApiKey.workspace_id == ws, SdkApiKey.module_id == mid)
        return q.filter(SdkApiKey.is_active.is_(active)).all() if active is not None else q.all()

    return _read(new_session, query)


def _audit(new_session, ws, mid, action):
    return _read(new_session, lambda s: s.query(AuditLog).filter(
        AuditLog.workspace_id == ws, AuditLog.resource_id == mid, AuditLog.action == action).all())


def _module_sections(client):
    sections = client.get("/api/menu").json()["sections"]
    first_module = next((i for i, section in enumerate(sections) if section["module"]), len(sections))
    assert all(section["module"] is None for section in sections[:first_module])
    assert all(section["module"] for section in sections[first_module:])
    return [section["module"]["id"] for section in sections[first_module:]]


def _registry(monkeypatch, answer):
    registry = ProviderRegistry()
    registry.register_provider("us-107", lambda session, workspace_id, manifest: answer)
    monkeypatch.setattr(entitlement, "REGISTRY", registry)


# --------------------------------------------------------------------------- the walk


def test_a_throwaway_module_from_its_package_to_its_removal(world, app_for, new_session, monkeypatch):
    mid = h.module_id()
    world.modules.append(mid)
    raw = h.manifest(mid, name="Stock", scopes=SCOPES, permissions=[f"{mid}:write"])
    operator, owner = app_for(world.operator), app_for(world.ctx["owner"])

    # The operator adds a data-only package in a namespace that is not reserved.
    added = operator.put(f"{MODULES}/{mid}/package", json={"manifest": raw, "files": h.files_of(raw, h.ALL_TEXTS)})
    assert added.status_code == 200 and added.json()["state"] == states.OFF

    # A member sees it off and not visible; an editor cannot switch it on.
    seen = app_for(world.ctx["viewer"]).get(f"{MODULES}/{mid}").json()
    assert (seen["state"], seen["visible"], seen["key"]) == (states.OFF, False, None)
    assert app_for(world.ctx["editor"]).post(f"{MODULES}/{mid}/on", json={"scopes": list(SCOPES)}).status_code == 403

    # A manager sees its scopes; scopes other than those are a 409 and mint nothing.
    shown = owner.get(f"{MODULES}/{mid}").json()["scopes"]
    assert shown == list(SCOPES)
    wrong = owner.post(f"{MODULES}/{mid}/on", json={"scopes": ["tasks:write"]})
    assert (wrong.status_code, wrong.json()["detail"]) == (409, switching.SCOPES_CHANGED.format(module=mid))
    assert _keys(new_session, world.ws, mid) == []

    # Switched on with the scopes it showed: one key, exactly those scopes, its secret this once.
    on = owner.post(f"{MODULES}/{mid}/on", json={"scopes": shown})
    assert on.status_code == 200 and on.json()["module"]["state"] == states.ON
    key = on.json()["key"]
    (stored,) = _keys(new_session, world.ws, mid)
    assert (str(stored.id), list(stored.permissions), stored.is_active) == (key["id"], list(SCOPES), True)
    row = owner.get(f"{MODULES}/{mid}").json()
    assert row["key"] == {"id": key["id"], "prefix": key["prefix"], "scopes_match": True}
    assert key["secret"] not in str(row)

    # Visible by the permission-key rule (``write``: editor up), with its menu section after core's.
    for role, visible in (("owner", True), ("admin", True), ("editor", True), ("viewer", False)):
        assert app_for(world.ctx[role]).get(f"{MODULES}/{mid}").json()["visible"] is visible, role
        assert (mid in _module_sections(app_for(world.ctx[role]))) is visible, role

    # A second workspace sees none of it.
    theirs = app_for(world.other_owner).get(f"{MODULES}/{mid}").json()
    assert (theirs["state"], theirs["key"], theirs["install_request"]) == (states.OFF, None, None)
    assert _keys(new_session, world.other, mid) == [] and mid not in _module_sections(app_for(world.other_owner))

    # A server key reaches none of the modules routes.
    the_key = app_for(bearer=key["secret"])
    assert the_key.get(f"{MODULES}/{mid}").status_code in (401, 403)
    assert the_key.post(f"{MODULES}/{mid}/off").status_code in (401, 403)

    # The key files a board ticket: it carries ``module:<id>``, and an audit row names the module.
    filed = the_key.post(TASKS, json={"title": "Count the stock"})
    assert filed.status_code == 200
    ticket = _read(new_session, lambda s: s.get(BoardTask, filed.json()["id"]))
    assert f"module:{mid}" in ticket.tags and ticket.created_by_type == "api_key"
    (write,) = _audit(new_session, world.ws, mid, module_key_gate.KEY_WRITE)
    assert (write.actor_type, write.details["key_id"], write.details["method"], write.details["route"]) == (
        module_key_gate.MODULE_ACTOR, key["id"], "POST", TASKS)

    # A read-only provider lets the key read and refuses its write, with the reason; then it is restored.
    with monkeypatch.context() as patched:
        _registry(patched, Answer(allowed=True, read_only=True, reason="The contract ended."))
        assert the_key.get(TASKS).status_code == 200
        refused = the_key.post(TASKS, json={"title": "One more"})
        assert refused.status_code == 403 and "The contract ended." in refused.json()["detail"]
    assert len(_audit(new_session, world.ws, mid, module_key_gate.KEY_WRITE)) == 1

    # A provider that does not allow it refuses the key outright and hides the module.
    with monkeypatch.context() as patched:
        _registry(patched, Answer(allowed=False, reason="Not in the contract."))
        assert the_key.get(TASKS).status_code == 403
        hidden = owner.get(f"{MODULES}/{mid}").json()
        assert (hidden["state"], hidden["visible"]) == (states.NOT_ALLOWED, False)
        assert mid not in _module_sections(owner)

    # Switching off revokes the key and removes the section; the row, the ticket and the audit rows stay.
    off = owner.post(f"{MODULES}/{mid}/off")
    assert off.status_code == 200 and off.json()["module"]["state"] == states.OFF
    assert the_key.get(TASKS).status_code == 401
    assert mid not in _module_sections(owner)
    choice = _read(new_session, lambda s: s.get(WorkspaceModule, (world.ws, mid)))
    assert choice is not None and not choice.is_on
    assert _read(new_session, lambda s: s.get(BoardTask, ticket.id)) is not None
    for action in (module_key_gate.KEY_WRITE, switching.SWITCHED_ON, switching.SWITCHED_OFF):
        assert len(_audit(new_session, world.ws, mid, action)) == 1, action

    # Switching on again mints a new key and shows the same row.
    again = owner.post(f"{MODULES}/{mid}/on", json={"scopes": shown})
    assert again.status_code == 200 and again.json()["key"]["id"] != key["id"]
    assert [str(k.id) for k in _keys(new_session, world.ws, mid, active=True)] == [again.json()["key"]["id"]]
    rows = _read(new_session, lambda s: s.query(WorkspaceModule).filter(WorkspaceModule.module_id == mid).all())
    assert [(r.workspace_id, r.is_on) for r in rows] == [(world.ws, True)]

    # The operator removes the package; the workspace's row is still there.
    assert operator.delete(f"{MODULES}/{mid}/package").status_code == 200
    assert _read(new_session, lambda s: s.get(ModulePackage, mid)) is None
    assert _read(new_session, lambda s: s.get(WorkspaceModule, (world.ws, mid))) is not None
    assert owner.get(f"{MODULES}/{mid}").status_code == 404


def test_an_automatos_package_without_a_signature_is_refused(world, app_for, new_session):
    mid = h.module_id(namespace="automatos")
    world.modules.append(mid)
    raw = h.manifest(mid)
    refused = app_for(world.operator).put(f"{MODULES}/{mid}/package",
                                          json={"manifest": raw, "files": h.files_of(raw, h.ALL_TEXTS)})
    assert refused.status_code == 422 and isinstance(refused.json()["detail"], str)
    assert _read(new_session, lambda s: s.get(ModulePackage, mid)) is None


def test_a_manifest_only_module_is_asked_for_with_one_ticket(world, app_for, new_session):
    mid = h.module_id()
    world.modules.append(mid)
    operator, owner = app_for(world.operator), app_for(world.ctx["owner"])
    assert operator.put(f"{MODULES}/{mid}/package", json={"manifest": h.manifest(mid)}).json()["state"] == (
        states.NOT_PRESENT)

    first = owner.post(f"{MODULES}/{mid}/install-request")
    assert first.status_code == 200 and first.json()["already_filed"] is False
    second = owner.post(f"{MODULES}/{mid}/install-request")
    assert second.json() == {**first.json(), "already_filed": True}

    tickets = _read(new_session, lambda s: s.query(BoardTask).filter(
        BoardTask.workspace_id == world.ws, BoardTask.source_type == install_request.SOURCE_TYPE,
        BoardTask.source_id == mid).all())
    assert [t.id for t in tickets] == [first.json()["task_id"]]
    assert tickets[0].tags == [install_request.INSTALL_TAG, f"module:{mid}"]
    assert owner.get(f"{MODULES}/{mid}").json()["install_request"]["task_id"] == first.json()["task_id"]
    assert uuid.UUID(str(world.ws)) == tickets[0].workspace_id
