"""PRD-288 Wave 1 (§4.4, §9.3, D17; US-104): the gate a module's key meets, ``core/auth/module_key_gate.py``.

Every server key is resolved in ``core.auth.hybrid._resolve_sdk_key_context`` (the board's lane and
``core/auth/server_key_gate.py``'s two lanes). There, for a key whose ``module_id`` is set:

* refused (403, with the reason) unless the module is known, allowed, present and on in its workspace;
* refused (403) when the key holds a scope a replaced package's manifest no longer lists; a key holding
  fewer than the manifest now lists keeps working;
* while the module is read-only, GET passes and a write is refused (403, with the reason);
* a write that passes leaves one ``audit_logs`` row: ``actor_type`` ``module``, the module, the key,
  the method and the route's template, never the raw path; when that row cannot be written the write
  is refused (503) with a sentence that leaks nothing, and the failure is logged;
* the context carries ``module_id``, and a ticket it files is tagged ``module:<id>``; any ``module:...``
  or ``module-install`` tag the key sent is dropped, so it never carries another module's tag.

A key with no ``module_id`` behaves exactly as before: the same answer, and not one more query.
The widget plane refuses a module's key outright.

Real Postgres, in a transaction rolled back at the end; keys are minted through the real services.
"""
from __future__ import annotations

import contextvars
import logging
import secrets
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import event
from starlette.requests import Request

from api import board_task_create
from api.widgets import auth as widget_auth
from api.widgets import session as widget_session
from config import config
from core.auth import hybrid, module_key_gate
from core.auth.scopes import TASKS_WRITE
from core.models.module_host import WorkspaceModule
from core.services.api_key_service import ApiKeyService
from core.workspaces.audit import AuditLog
from services.module_host import entitlement, switching
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.module_keys import module_tag
from services.module_host.packages import Actor, PackageRequest, add_package, remove_package
from tests import helpers_prd288_w1_modules as h

TEMPLATE = "/api/v1/tasks/{task_id}/comments"
RAW_PATH = "/api/v1/tasks/4242/comments"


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
def module(db, ws):
    """A data-only module switched on in ``ws``: ``SimpleNamespace(id, secret, key_id, package, raw)``."""
    raw = h.manifest(h.module_id())
    actor = Actor(workspace_id=ws, user_id=None)
    package = add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw,
                                             files=h.files_of(raw, h.ALL_TEXTS)), actor)
    key = switching.switch_on(db, actor, package, h.SCOPES).key
    return SimpleNamespace(id=package.module_id, secret=key.secret, key_id=key.id, package=package, raw=raw)


def _request(token, method="POST"):
    return Request({"type": "http", "method": method, "path": RAW_PATH, "query_string": b"", "path_params": {},
                    "headers": [(b"authorization", f"Bearer {token}".encode())],
                    "route": SimpleNamespace(path=TEMPLATE)})


def _resolve(db, token, method="POST"):
    return contextvars.copy_context().run(hybrid._resolve_sdk_key_context, _request(token, method), db,
                                          required_scope=TASKS_WRITE)


def _refused(db, token, method="POST"):
    with pytest.raises(HTTPException) as refused:
        _resolve(db, token, method)
    return refused.value


def _writes(db, ws, mid):
    db.expire_all()
    return (db.query(AuditLog).filter(AuditLog.workspace_id == ws, AuditLog.resource_id == mid,
                                      AuditLog.action == module_key_gate.KEY_WRITE).all())


def _new_registry(monkeypatch, answer):
    """A fresh registry with one provider answering ``answer`` (the first one closed when it was asked)."""
    registry = ProviderRegistry()
    registry.register_provider("contract", lambda session, workspace_id, manifest: answer)
    monkeypatch.setattr(entitlement, "REGISTRY", registry)


# --------------------------------------------------------------------------- a module that is on


def test_a_write_by_a_module_s_key_passes_and_leaves_one_audit_row(db, ws, module):
    ctx = _resolve(db, module.secret)
    assert (ctx.workspace_id, ctx.auth_type, ctx.api_key_id, ctx.module_id) == (ws, "sdk_key", module.key_id, module.id)

    (row,) = _writes(db, ws, module.id)
    assert (row.actor_type, row.user_id, row.resource_type) == (module_key_gate.MODULE_ACTOR, None, "module")
    assert row.details["key_id"] == module.key_id and row.details["method"] == "POST"
    assert row.details["route"] == TEMPLATE
    assert RAW_PATH not in str(row.details) and module.secret not in str(row.details)
    assert row.details["key_prefix"] == module.secret[: len(row.details["key_prefix"])]


def test_a_read_by_a_module_s_key_passes_and_leaves_no_audit_row(db, ws, module):
    for method in ("GET", "HEAD"):
        assert _resolve(db, module.secret, method).module_id == module.id
    assert _writes(db, ws, module.id) == []


# --------------------------------------------------------------------------- refused, with the reason


def test_a_module_switched_off_without_its_key_revoked_is_still_refused(db, ws, module):
    db.query(WorkspaceModule).filter(WorkspaceModule.workspace_id == ws,
                                     WorkspaceModule.module_id == module.id).update({"is_on": False})
    db.commit()
    refused = _refused(db, module.secret, "GET")
    assert (refused.status_code, refused.detail) == (403, module_key_gate.NOT_ON.format(module=module.id))


def test_switching_off_revokes_the_key_so_its_next_request_is_refused(db, ws, module):
    switching.switch_off(db, Actor(workspace_id=ws, user_id=None), module.package)
    assert _refused(db, module.secret, "GET").status_code == 401


def test_a_module_not_allowed_refuses_its_key_outright(db, ws, module, monkeypatch):
    _new_registry(monkeypatch, Answer(allowed=False, reason="The contract does not cover it."))
    for method in ("GET", "POST"):
        refused = _refused(db, module.secret, method)
        assert refused.status_code == 403 and "The contract does not cover it." in refused.detail
        assert module.id in refused.detail
    assert _writes(db, ws, module.id) == []


def test_a_read_only_module_lets_its_key_read_and_refuses_its_write(db, ws, module, monkeypatch):
    _new_registry(monkeypatch, Answer(allowed=True, read_only=True, reason="The contract ended."))
    assert _resolve(db, module.secret, "GET").module_id == module.id
    refused = _refused(db, module.secret, "POST")
    assert refused.status_code == 403 and "The contract ended." in refused.detail and module.id in refused.detail
    assert _writes(db, ws, module.id) == []


def test_a_module_no_longer_present_refuses_its_key(db, ws, module):
    add_package(db, PackageRequest(module_id=module.id, manifest=module.raw), Actor(workspace_id=ws, user_id=None))
    refused = _refused(db, module.secret, "GET")
    assert refused.status_code == 403 and refused.detail.startswith(
        module_key_gate.NOT_PRESENT.format(module=module.id, reason="").strip())


def test_removing_the_package_revokes_the_key_so_its_next_request_is_refused(db, ws, module):
    remove_package(db, module.id, Actor(workspace_id=ws, user_id=None))
    assert _refused(db, module.secret, "GET").status_code == 401


def test_a_key_whose_module_the_install_no_longer_holds_is_refused(db, ws, module):
    db.delete(module.package)  # the package row gone, the key still active
    db.commit()
    refused = _refused(db, module.secret, "GET")
    assert (refused.status_code, refused.detail) == (403, module_key_gate.UNKNOWN.format(module=module.id))


def _replaced(db, ws, module, scopes):
    """The module's package replaced by one whose manifest lists ``scopes``, every file given."""
    raw = h.manifest(module.id, scopes=scopes)
    add_package(db, PackageRequest(module_id=module.id, manifest=raw, files=h.files_of(raw, h.ALL_TEXTS)),
                Actor(workspace_id=ws, user_id=None))


def test_a_key_holding_a_scope_its_manifest_no_longer_lists_is_refused(db, ws, module):
    _replaced(db, ws, module, ("tasks:read",))
    for method in ("GET", "POST"):
        refused = _refused(db, module.secret, method)
        assert (refused.status_code, refused.detail) == (403, module_key_gate.SCOPES_CHANGED.format(module=module.id))
    assert _writes(db, ws, module.id) == []


def test_a_key_holding_fewer_scopes_than_its_manifest_now_lists_keeps_working(db, ws, module):
    _replaced(db, ws, module, ("tasks:write", "tasks:read"))
    assert _resolve(db, module.secret).module_id == module.id
    assert len(_writes(db, ws, module.id)) == 1


def test_a_write_that_cannot_be_recorded_is_refused_without_leaking_and_logged(db, ws, module, monkeypatch, caplog):
    def broken(**columns):
        raise RuntimeError("audit store down at 10.0.0.7")

    monkeypatch.setattr("core.workspaces.audit.AuditLog", broken)
    with caplog.at_level(logging.ERROR, logger=module_key_gate.logger.name):
        refused = _refused(db, module.secret, "POST")
    assert (refused.status_code, refused.detail) == (503, module_key_gate.NOT_RECORDED)
    assert "10.0.0.7" not in refused.detail
    assert any(record.exc_info for record in caplog.records if module.id in record.getMessage())


# --------------------------------------------------------------------------- any other key, exactly as before


def _counted(test_engine, run):
    statements = []

    def count(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(test_engine, "before_cursor_execute", count)
    try:
        return run(), statements
    finally:
        event.remove(test_engine, "before_cursor_execute", count)


def test_a_key_of_no_module_gets_the_same_answer_with_not_one_more_query(db, ws, test_engine, monkeypatch):
    made = ApiKeyService.create_api_key(db, ws, "acme backend", key_type="server", permissions=[TASKS_WRITE])

    gated, gated_statements = _counted(test_engine, lambda: _resolve(db, made["key"]))
    monkeypatch.setattr(hybrid, "module_key_gate", lambda session, request, record: None)
    plain, plain_statements = _counted(test_engine, lambda: _resolve(db, made["key"]))

    assert gated == plain and gated.module_id is None
    assert len(gated_statements) == len(plain_statements) > 0
    assert db.query(AuditLog).filter(AuditLog.workspace_id == ws, AuditLog.action == module_key_gate.KEY_WRITE).count() == 0


def test_the_gate_reads_nothing_for_a_key_of_no_module(db, ws, test_engine):
    record = SimpleNamespace(id=uuid.uuid4(), workspace_id=ws, key_prefix="ak_srv_none", module_id=None)
    answer, statements = _counted(test_engine,
                                  lambda: module_key_gate.module_key_gate(db, _request("unused"), record))
    assert (answer, statements) == (None, [])


# --------------------------------------------------------------------------- the ticket it files


def test_a_ticket_filed_by_a_module_s_key_carries_its_tag_and_no_one_else_s_does(db, ws, module):
    ctx = _resolve(db, module.secret)
    columns = board_task_create.new_ticket_columns(db, ws, {"title": "Count the stock", "tags": ["stock"]})
    task = board_task_create.file_ticket(db, ctx, columns)
    assert task.tags == ["stock", module_tag(module.id)]
    assert columns["tags"] == ["stock"]

    member = h.member(db, ws, "owner")[0]
    plain = board_task_create.file_ticket(db, member, board_task_create.new_ticket_columns(db, ws, {"title": "Mine"}))
    assert not any(str(tag).startswith("module:") for tag in plain.tags or [])


@pytest.mark.parametrize("tags,expected", [(None, []), ([], []), ("one", ["one"]), (["a", "b"], ["a", "b"])])
def test_the_module_tag_is_added_once_to_whatever_tags_were_given(tags, expected):
    ctx = SimpleNamespace(module_id="acme.stock")
    once = board_task_create.with_module_tag(ctx, {"tags": tags})
    assert once["tags"] == [*expected, "module:acme.stock"]
    assert board_task_create.with_module_tag(ctx, once) == once
    columns = {"tags": tags}
    assert board_task_create.with_module_tag(SimpleNamespace(module_id=None), columns) is columns


def test_a_module_s_key_cannot_send_another_module_s_tag_or_the_install_tag():
    ctx = SimpleNamespace(module_id="acme.stock")
    sent = {"tags": ["stock", "module:acme.other", "module-install", "module:acme.stock", "modules", 7]}
    assert board_task_create.with_module_tag(ctx, sent)["tags"] == ["stock", "modules", 7, "module:acme.stock"]
    assert board_task_create.with_module_tag(ctx, {"tags": "module:acme.other"})["tags"] == ["module:acme.stock"]


def test_a_ticket_a_module_s_key_files_carries_only_its_own_module_tag(db, ws, module):
    ctx = _resolve(db, module.secret)
    columns = board_task_create.new_ticket_columns(db, ws, {"title": "Count", "tags": ["module:acme.other"]})
    task = board_task_create.file_ticket(db, ctx, columns)
    assert task.tags == [module_tag(module.id)]


# --------------------------------------------------------------------------- the widget plane


def test_the_widget_plane_refuses_a_module_s_key(db, ws, module, monkeypatch):
    request = Request({"type": "http", "method": "POST", "path": "/api/widgets/chat", "query_string": b"",
                       "headers": [], "path_params": {}})
    with pytest.raises(HTTPException) as on_widgets:
        widget_auth._api_key_context(request, db, module.secret, ("ak_srv_…", "-"), None)
    monkeypatch.setattr(widget_session, "WIDGET_TOKEN_SECRET", secrets.token_hex(32))  # throwaway, per run
    with pytest.raises(HTTPException) as for_a_session:
        widget_session.exchange_session_token(widget_session.SessionTokenRequest(api_key=module.secret), db=db)
    expected = module_key_gate.WIDGET_PLANE.format(module=module.id)
    assert (on_widgets.value.status_code, on_widgets.value.detail) == (403, expected)
    assert (for_a_session.value.status_code, for_a_session.value.detail) == (403, expected)


def test_the_widget_plane_takes_any_other_key_as_before(db, ws):
    made = ApiKeyService.create_api_key(db, ws, "acme backend", key_type="server", permissions=["chat"])
    request = Request({"type": "http", "method": "POST", "path": "/api/widgets/chat", "query_string": b"",
                       "headers": [], "path_params": {}})
    ctx, _ = widget_auth._api_key_context(request, db, made["key"], ("ak_srv_…", "-"), None)
    assert ctx.workspace_id == ws
    module_key_gate.refuse_module_key_on_widget_plane(SimpleNamespace(module_id=None))
