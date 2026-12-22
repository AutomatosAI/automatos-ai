"""PRD-288 Wave 1 (§4.4, §4.5, §9.3; US-103, US-104): switching a module on and off.

* ``POST /api/modules/{module_id}/on`` and ``/off`` are plain ``def``, for ``workspace:manage``; ``on``
  also carries the fresh sign-in check because it mints a key. An editor, a viewer and a server key are 403.
* On, with the scopes the manager was shown: the row is on, one server key is minted with exactly the
  manifest's scopes and the module's id, its secret answered this once, and an audit row is written.
  Scopes that differ are 409 and mint nothing. Not allowed, not present and read-only are 409 with the
  reason, as is a hard need that is not on (naming both). Already on answers the row and no key. A
  manifest that lists no scopes gets no key.
* Off: the row is off, every active key of the module in the workspace is revoked, an audit row is
  written, and nothing else is deleted. Refused, naming both, while a module that needs it is on.
  Already off answers the row. Switching on again mints a new key.
* A failure after the key is added leaves no key and no module on: they commit together.
* Switching on works from the package as it is under its lock, read again, not from the one handed in:
  a package replaced since is switched on by its new scopes, and one removed since is refused (404 on
  the route) with no key and the row not on. The package row is locked before the workspace's row, by
  switching on (``FOR SHARE``), replacing and removing (``FOR UPDATE``).
* Each workspace sees only its own switch and keys.
* Removing a package switches the module off and revokes its keys in every workspace, in the same
  transaction; adding it again finds it off with no key. ``off`` with no package still switches the
  workspace's row off and revokes its keys (``{"module": null}``); with no row either it is 404.

Real Postgres, in a transaction rolled back at the end; the request context stands in for the caller.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
from sqlalchemy import event
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import module_packages as packages_api
from api import modules as modules_api
from config import config
from core.auth import step_up
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from core.models.module_host import ModulePackage, WorkspaceModule
from core.models.sdk_api_keys import SdkApiKey
from core.services.api_key_service import ApiKeyService
from core.workspaces.audit import AuditLog
from services.module_host import entitlement, states, switching
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.module_keys import MODULE_KEY_TYPE
from services.module_host import packages
from services.module_host.packages import Actor, PackageRequest, add_package, remove_package
from tests import helpers_prd288_w1_modules as h

MODULES = "/api/modules"
ON_PATH, OFF_PATH = "/api/modules/{module_id}/on", "/api/modules/{module_id}/off"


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
    """A client on both routers, with ``ctx`` standing in for the request context."""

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


def _seed(db, ws, raw=None, *, with_files=True):
    raw = raw or h.manifest(h.module_id())
    files = h.files_of(raw, h.ALL_TEXTS) if with_files else {}
    return add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=files),
                       Actor(workspace_id=ws, user_id=None))


def _on(client, mid, scopes=h.SCOPES):
    return client.post(f"{MODULES}/{mid}/on", json={"scopes": list(scopes)})


def _off(client, mid):
    return client.post(f"{MODULES}/{mid}/off")


def _keys(db, ws, mid, active=None):
    db.expire_all()
    query = db.query(SdkApiKey).filter(SdkApiKey.workspace_id == ws, SdkApiKey.module_id == mid)
    if active is not None:
        query = query.filter(SdkApiKey.is_active.is_(active))
    return query.all()


def _choice(db, ws, mid):
    db.expire_all()
    return db.get(WorkspaceModule, (ws, mid))


def _audit(db, ws, mid, action):
    return (db.query(AuditLog).filter(AuditLog.workspace_id == ws, AuditLog.resource_id == mid,
                                      AuditLog.action == action).all())


def _route(method, path):
    return next(r for r in modules_api.router.routes if r.path == path and method in r.methods)


# --------------------------------------------------------------------------- the routes' shape


def test_on_and_off_are_plain_def_for_a_manager_and_on_takes_the_fresh_sign_in_check():
    assert not inspect.iscoroutinefunction(modules_api.switch_module_on)
    assert not inspect.iscoroutinefunction(modules_api.switch_module_off)
    on_gates = [d.dependency for d in _route("POST", ON_PATH).dependencies]
    off_gates = [d.dependency for d in _route("POST", OFF_PATH).dependencies]
    assert getattr(on_gates[0], PERMISSION_MARKER_ATTR) == "workspace:manage"
    assert getattr(on_gates[1], step_up.STEP_UP_MARKER_ATTR) == config.STEP_UP_MAX_AGE_MINUTES
    assert [getattr(g, PERMISSION_MARKER_ATTR, None) for g in off_gates] == ["workspace:manage"]
    assert not any(hasattr(g, step_up.STEP_UP_MARKER_ATTR) for g in off_gates)


@pytest.mark.parametrize("role", ["editor", "viewer", None])
def test_a_caller_who_does_not_manage_the_workspace_cannot_switch(db, ws, client_for, role):
    package = _seed(db, ws)
    client = client_for(h.member(db, ws, role)[0])
    assert _on(client, package.module_id).status_code == 403
    assert _off(client, package.module_id).status_code == 403
    assert _keys(db, ws, package.module_id) == [] and _choice(db, ws, package.module_id) is None


def test_a_server_key_cannot_switch(db, ws, client_for):
    package = _seed(db, ws)
    client = client_for(h.server_key(ws))
    assert _on(client, package.module_id).status_code == 403
    assert _off(client, package.module_id).status_code == 403
    assert _keys(db, ws, package.module_id) == []


def test_an_unknown_module_is_404(owner):
    assert _on(owner, "acme.unknown").status_code == 404
    assert _off(owner, "acme.unknown").status_code == 404


# --------------------------------------------------------------------------- on


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_a_manager_switches_it_on_and_one_key_is_minted_with_exactly_its_scopes(db, ws, client_for, role):
    package = _seed(db, ws)
    mid = package.module_id
    answer = _on(client_for(h.member(db, ws, role)[0]), mid)

    assert answer.status_code == 200
    body = answer.json()
    assert set(body) == {"module", "key"}
    assert (body["module"]["state"], body["module"]["on"]["value"]) == (states.ON, True)
    key = body["key"]
    assert set(key) == {"id", "prefix", "secret"} and key["secret"].startswith(key["prefix"])
    assert key["prefix"].startswith("ak_srv_")
    (stored,) = _keys(db, ws, mid)
    assert (str(stored.id), stored.key_type, stored.module_id, stored.is_active) == (key["id"], MODULE_KEY_TYPE, mid, True)
    assert list(stored.permissions) == list(h.SCOPES) and stored.key_hash != key["secret"]
    assert body["module"]["key"] == {"id": key["id"], "prefix": key["prefix"], "scopes_match": True}
    assert ApiKeyService.validate_api_key(db, key["secret"]).id == stored.id
    (row,) = _audit(db, ws, mid, switching.SWITCHED_ON)
    assert row.details["key_id"] == key["id"] and row.details["scopes"] == list(h.SCOPES)
    assert key["secret"] not in str(row.details)


def test_scopes_other_than_the_manifest_s_are_409_and_mint_nothing(db, ws, owner):
    mid = _seed(db, ws).module_id
    for shown in ([], ["tasks:write", "memory:write"], ["memory:write"]):
        answer = _on(owner, mid, scopes=shown)
        assert answer.status_code == 409
        assert answer.json()["detail"] == switching.SCOPES_CHANGED.format(module=mid)
    assert _keys(db, ws, mid) == [] and _choice(db, ws, mid) is None
    assert _audit(db, ws, mid, switching.SWITCHED_ON) == []


def test_a_body_without_scopes_is_422(db, ws, owner):
    mid = _seed(db, ws).module_id
    assert owner.post(f"{MODULES}/{mid}/on", json={}).status_code == 422
    assert _keys(db, ws, mid) == []


def test_a_module_not_present_is_409_with_the_reason(db, ws, owner):
    package = _seed(db, ws, with_files=False)
    answer = _on(owner, package.module_id)
    assert answer.status_code == 409 and package.module_id in answer.json()["detail"]
    assert _keys(db, ws, package.module_id) == [] and _choice(db, ws, package.module_id) is None


def test_a_module_not_allowed_is_409_with_the_reason(db, ws, owner):
    package = _seed(db, ws)
    entitlement.REGISTRY.register_provider("contract", lambda s, w, m: Answer(allowed=False, reason="No contract."))
    answer = _on(owner, package.module_id)
    assert answer.status_code == 409 and "No contract." in answer.json()["detail"]
    assert _keys(db, ws, package.module_id) == []


def test_a_read_only_module_is_409_with_the_reason(db, ws, owner):
    package = _seed(db, ws)
    entitlement.REGISTRY.register_provider(
        "contract", lambda s, w, m: Answer(allowed=True, read_only=True, reason="The contract ended."))
    answer = _on(owner, package.module_id)
    assert answer.status_code == 409 and "The contract ended." in answer.json()["detail"]
    assert _keys(db, ws, package.module_id) == []


def test_already_on_answers_the_row_and_mints_no_second_key(db, ws, owner):
    mid = _seed(db, ws).module_id
    first = _on(owner, mid).json()
    again = _on(owner, mid)
    assert again.status_code == 200
    assert again.json()["key"] is None and again.json()["module"]["state"] == states.ON
    assert [str(k.id) for k in _keys(db, ws, mid)] == [first["key"]["id"]]
    assert len(_audit(db, ws, mid, switching.SWITCHED_ON)) == 1


def test_a_manifest_with_no_scopes_is_switched_on_without_a_key(db, ws, owner):
    mid = h.module_id()
    _seed(db, ws, h.manifest(mid, scopes=()))
    answer = _on(owner, mid, scopes=())
    assert answer.status_code == 200
    assert answer.json()["key"] is None and answer.json()["module"]["state"] == states.ON
    assert _keys(db, ws, mid) == []


def test_a_hard_need_that_is_not_on_is_409_naming_both(db, ws, owner):
    base, needing = h.module_id(), h.module_id()
    _seed(db, ws, h.manifest(base))
    _seed(db, ws, h.manifest(needing, needs=[base]))

    refused = _on(owner, needing)
    assert refused.status_code == 409
    assert refused.json()["detail"] == switching.NEED_NOT_ON.format(module=needing, need=base)
    assert _keys(db, ws, needing) == []

    assert _on(owner, base).status_code == 200
    assert _on(owner, needing).status_code == 200


# --------------------------------------------------------------------------- off


def test_off_revokes_the_key_and_deletes_nothing_else(db, ws, owner):
    mid = _seed(db, ws).module_id
    secret = _on(owner, mid).json()["key"]["secret"]

    answer = _off(owner, mid)
    assert answer.status_code == 200 and set(answer.json()) == {"module"}
    row = answer.json()["module"]
    assert (row["state"], row["on"]["reason"], row["key"]) == (states.OFF, states.SWITCHED_OFF, None)
    assert _keys(db, ws, mid, active=True) == [] and len(_keys(db, ws, mid, active=False)) == 1
    assert ApiKeyService.validate_api_key(db, secret) is None
    choice = _choice(db, ws, mid)
    assert choice is not None and not choice.is_on and choice.switched_off_at is not None
    (audit,) = _audit(db, ws, mid, switching.SWITCHED_OFF)
    assert audit.details["keys_revoked"] == 1
    assert len(_audit(db, ws, mid, switching.SWITCHED_ON)) == 1


def test_off_when_already_off_answers_the_row_and_makes_no_row(db, ws, owner):
    mid = _seed(db, ws).module_id
    answer = _off(owner, mid)
    assert answer.status_code == 200 and answer.json()["module"]["state"] == states.OFF
    assert _choice(db, ws, mid) is None and _audit(db, ws, mid, switching.SWITCHED_OFF) == []


def test_off_is_refused_naming_both_while_a_module_that_needs_it_is_on(db, ws, owner):
    base, needing = h.module_id(), h.module_id()
    _seed(db, ws, h.manifest(base))
    _seed(db, ws, h.manifest(needing, needs=[base]))
    _on(owner, base)
    _on(owner, needing)

    refused = _off(owner, base)
    assert refused.status_code == 409
    assert refused.json()["detail"] == switching.NEEDED_BY.format(needed_by=needing, module=base)
    assert _choice(db, ws, base).is_on and len(_keys(db, ws, base, active=True)) == 1

    assert _off(owner, needing).status_code == 200
    assert _off(owner, base).status_code == 200


def test_switching_on_again_mints_a_new_key_on_the_same_row(db, ws, owner):
    mid = _seed(db, ws).module_id
    first = _on(owner, mid).json()["key"]
    _off(owner, mid)
    second = _on(owner, mid).json()
    assert second["module"]["state"] == states.ON and second["key"]["id"] != first["id"]
    assert [str(k.id) for k in _keys(db, ws, mid, active=True)] == [second["key"]["id"]]
    assert db.query(WorkspaceModule).filter(WorkspaceModule.workspace_id == ws,
                                            WorkspaceModule.module_id == mid).count() == 1


# --------------------------------------------------------------------------- one transaction, one workspace


def test_a_failure_after_the_key_is_added_leaves_no_key_and_the_module_off(db, ws, monkeypatch):
    package = _seed(db, ws)

    def broken(*args, **kwargs):
        raise RuntimeError("audit store down")

    monkeypatch.setattr(switching, "audit_row", broken)
    with pytest.raises(RuntimeError):
        switching.switch_on(db, Actor(workspace_id=ws, user_id=None), package, h.SCOPES)
    db.rollback()
    assert _keys(db, ws, package.module_id) == []
    choice = _choice(db, ws, package.module_id)
    assert choice is None or not choice.is_on


def test_a_failure_while_switching_off_leaves_the_key_active_and_the_module_on(db, ws, owner, monkeypatch):
    package = _seed(db, ws)
    _on(owner, package.module_id)

    def broken(*args, **kwargs):
        raise RuntimeError("audit store down")

    monkeypatch.setattr(switching, "audit_row", broken)
    with pytest.raises(RuntimeError):
        switching.switch_off(db, Actor(workspace_id=ws, user_id=None), package)
    db.rollback()
    assert len(_keys(db, ws, package.module_id, active=True)) == 1
    assert _choice(db, ws, package.module_id).is_on


def test_each_workspace_switches_only_its_own(db, ws, owner, client_for):
    mid = _seed(db, ws).module_id
    other = h.workspace(db)
    _on(owner, mid)

    theirs = client_for(h.member(db, other, "owner")[0])
    assert theirs.get(f"{MODULES}/{mid}").json()["state"] == states.OFF
    assert _keys(db, other, mid) == [] and _choice(db, other, mid) is None
    assert _off(theirs, mid).status_code == 200
    assert _choice(db, ws, mid).is_on and len(_keys(db, ws, mid, active=True)) == 1


# --------------------------------------------------------------------------- the package removed


def test_removing_the_package_switches_it_off_and_revokes_its_keys_in_every_workspace(db, ws, owner, client_for):
    raw = h.manifest(h.module_id())
    mid = _seed(db, ws, raw).module_id
    other = h.workspace(db)
    secrets = [_on(owner, mid).json()["key"]["secret"],
               _on(client_for(h.member(db, other, "owner")[0]), mid).json()["key"]["secret"]]

    assert remove_package(db, mid, Actor(workspace_id=ws, user_id=None)) is True

    for workspace in (ws, other):
        choice = _choice(db, workspace, mid)
        assert choice is not None and not choice.is_on and choice.switched_off_at is not None
        assert _keys(db, workspace, mid, active=True) == [] and len(_keys(db, workspace, mid)) == 1
    assert [ApiKeyService.validate_api_key(db, secret) for secret in secrets] == [None, None]
    (audit,) = _audit(db, ws, mid, packages.PACKAGE_REMOVED)
    assert (audit.details["workspaces_switched_off"], audit.details["keys_revoked"]) == (2, 2)

    _seed(db, ws, raw)  # the same package, added again
    assert owner.get(f"{MODULES}/{mid}").json()["state"] == states.OFF
    assert [ApiKeyService.validate_api_key(db, secret) for secret in secrets] == [None, None]


def test_off_with_no_package_switches_the_row_off_and_revokes_its_keys(db, ws, owner):
    package = _seed(db, ws)
    mid = package.module_id
    secret = _on(owner, mid).json()["key"]["secret"]
    db.delete(package)  # the package row gone while the module is on and its key active
    db.commit()

    answer = _off(owner, mid)

    assert (answer.status_code, answer.json()) == (200, {"module": None})
    choice = _choice(db, ws, mid)
    assert not choice.is_on and choice.switched_off_at is not None
    assert _keys(db, ws, mid, active=True) == [] and ApiKeyService.validate_api_key(db, secret) is None
    (audit,) = _audit(db, ws, mid, switching.SWITCHED_OFF)
    assert audit.details["keys_revoked"] == 1
    assert _off(owner, mid).status_code == 200  # the row is still there, already off
    assert _off(owner, h.module_id()).status_code == 404  # no row and no package


# --------------------------------------------------------------------------- the locks a switch takes


def _sent(test_engine, run):
    """``run()``'s answer and the SQL text of every statement it sent."""
    statements = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(test_engine, "before_cursor_execute", record)
    try:
        return run(), statements
    finally:
        event.remove(test_engine, "before_cursor_execute", record)


def test_switching_on_locks_the_rows_of_the_modules_it_needs_in_id_order(db, ws, owner, test_engine):
    first, second = sorted([h.module_id(), h.module_id()])
    needing = h.module_id()
    for base in (second, first):
        _seed(db, ws, h.manifest(base))
        assert _on(owner, base).status_code == 200
    _seed(db, ws, h.manifest(needing, needs=[second, first]))

    answer, sent = _sent(test_engine, lambda: _on(owner, needing))

    assert answer.status_code == 200
    locked = [s for s in sent if "FROM workspace_modules" in s and "FOR UPDATE" in s]
    assert len(locked) == 2  # the module's own row, then the rows of the modules it needs
    assert "IN (" in locked[1] and "ORDER BY workspace_modules.module_id" in locked[1]


# --------------------------------------------------------------------------- the package as it is under the lock


def _as_read_earlier(package):
    """A copy of ``package`` as a request read it before a change: never in the session, so never refreshed."""
    return ModulePackage(module_id=package.module_id, version=package.version, manifest=dict(package.manifest),
                         all_files_stored=package.all_files_stored, signed_key_id=package.signed_key_id,
                         services_confirmed=package.services_confirmed)


def test_switching_on_uses_the_package_as_it_is_under_the_lock(db, ws):
    mid = h.module_id()
    earlier = _as_read_earlier(_seed(db, ws, h.manifest(mid)))
    _seed(db, ws, h.manifest(mid, version="0.2.0", scopes=("tasks:read",)))  # replaced since it was read
    actor = Actor(workspace_id=ws, user_id=None)

    with pytest.raises(switching.SwitchRefused) as refused:
        switching.switch_on(db, actor, earlier, h.SCOPES)
    assert refused.value.message == switching.SCOPES_CHANGED.format(module=mid)
    assert _keys(db, ws, mid) == []

    switched = switching.switch_on(db, actor, earlier, ("tasks:read",))
    (stored,) = _keys(db, ws, mid)
    assert list(stored.permissions) == ["tasks:read"] and switched.state.package.version == "0.2.0"
    (audit,) = _audit(db, ws, mid, switching.SWITCHED_ON)
    assert audit.details["version"] == "0.2.0"


def test_a_switch_on_that_read_the_package_before_its_removal_is_refused(db, ws, owner, monkeypatch):
    package = _seed(db, ws)
    mid = package.module_id
    earlier = _as_read_earlier(package)
    assert remove_package(db, mid, Actor(workspace_id=ws, user_id=None)) is True

    with pytest.raises(switching.PackageGone):
        switching.switch_on(db, Actor(workspace_id=ws, user_id=None), earlier, h.SCOPES)
    assert _keys(db, ws, mid) == []
    choice = _choice(db, ws, mid)
    assert choice is None or not choice.is_on

    monkeypatch.setattr(modules_api, "module_state_or_404", lambda session, ctx, module_id: SimpleNamespace(
        package=earlier))
    answer = _on(owner, mid)
    assert (answer.status_code, answer.json()["detail"]) == (404, modules_api.UNKNOWN_MODULE)
    assert _keys(db, ws, mid, active=True) == []


def _first_index(sent, *parts):
    """The index of the first statement holding every one of ``parts``; it must be there."""
    found = [index for index, statement in enumerate(sent) if all(part in statement for part in parts)]
    assert found, parts
    return found[0]


def test_the_package_row_is_locked_before_any_workspace_row(db, ws, owner, test_engine):
    raw = h.manifest(h.module_id())
    mid = _seed(db, ws, raw).module_id

    answer, on_sent = _sent(test_engine, lambda: _on(owner, mid))
    assert answer.status_code == 200
    assert (_first_index(on_sent, "FROM module_packages", "FOR SHARE")
            < _first_index(on_sent, "FROM workspace_modules", "FOR UPDATE"))

    _, replace_sent = _sent(test_engine, lambda: _seed(db, ws, raw))
    _first_index(replace_sent, "FROM module_packages", "FOR UPDATE")

    _, remove_sent = _sent(test_engine, lambda: remove_package(db, mid, Actor(workspace_id=ws, user_id=None)))
    assert (_first_index(remove_sent, "FROM module_packages", "FOR UPDATE")
            < _first_index(remove_sent, "UPDATE workspace_modules"))
