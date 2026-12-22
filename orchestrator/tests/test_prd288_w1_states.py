"""PRD-288 Wave 1 (§4.4, §9.3, US-101, US-103): the three states, the state word, the row, and who sees it.

* Every state word: ``not_allowed``, ``not_present``, ``read_only``, ``off`` and ``on``, in that order
  of precedence; each false state carries its sentence.
* The row is exactly the shape §9.3 shows, in its order: the card, the states, ``visible``,
  ``core_version``, ``needs``, ``parts`` with ``left_out_for``, ``permissions``, ``scopes``, ``key``
  (only to a manager, only while on; ``scopes_match`` false once the manifest's scopes changed),
  ``install_request`` (while its ticket is open) and ``contact``.
* ``visible`` and ``visible_modules`` for each role: by the key's name (D16); the operator and a super
  admin are the owner; a caller with no role and a server key see nothing.
* Tenancy: one workspace never sees another's ``workspace_modules`` row.

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import text

from config import config
from core.models.core import BoardTask
from core.models.module_host import WorkspaceModule
from core.services.api_key_service import ApiKeyService
from services.module_host import entitlement, states
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.packages import Actor, PackageRequest, add_package
from services.module_host.rows import module_row
from services.module_host.states import state_of, state_word, states_for_workspace
from services.module_host.visible import VisibleModule, visible_modules
from tests import helpers_prd288_w1_modules as h

ROW_KEYS = ["id", "name", "description", "icon", "version", "publisher", "reviewed", "href", "state", "present",
            "allowed", "on", "read_only", "visible", "core_version", "needs", "parts", "permissions", "scopes",
            "key", "install_request", "contact", "brings", "newer_defaults", "packs_waiting_credential"]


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


def _package(db, ws, raw, files=None, **extra):
    request = PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=files or {}, **extra)
    return add_package(db, request, Actor(workspace_id=ws, user_id=None))


def _present(db, ws, mid=None, **manifest):
    raw = h.manifest(mid or h.module_id(), **manifest)
    return _package(db, ws, raw, h.files_of(raw, h.ALL_TEXTS))


def _switch(db, ws, mid, on=True, off_at=None, task_id=None):
    db.merge(WorkspaceModule(workspace_id=ws, module_id=mid, is_on=on, switched_off_at=off_at,
                             switched_on_at=datetime.now(timezone.utc) if on else None,
                             install_request_task_id=task_id))
    db.commit()


def _state(db, ws, package):
    db.expire_all()
    return state_of(db, ws, package)


# --------------------------------------------------------------------------- the state word


def test_the_order_is_not_allowed_not_present_read_only_then_off_or_on():
    assert state_word(present=False, allowed=False, on=True, read_only=True) == states.NOT_ALLOWED
    assert state_word(present=False, allowed=True, on=True, read_only=True) == states.NOT_PRESENT
    assert state_word(present=True, allowed=True, on=False, read_only=True) == states.READ_ONLY
    assert state_word(present=True, allowed=True, on=False, read_only=False) == states.OFF
    assert state_word(present=True, allowed=True, on=True, read_only=False) == states.ON
    assert states.STATE_WORDS == ("not_allowed", "not_present", "read_only", "off", "on")


def test_not_allowed_a_module_with_a_service_under_the_default(db, ws):
    raw = h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.service_part()])
    state = _state(db, ws, _package(db, ws, raw, h.files_of(raw, h.ALL_TEXTS), services_confirmed=True))
    assert state.state == states.NOT_ALLOWED
    assert state.allowed.as_dict() == {"value": False, "reason": entitlement.DEFAULT_REFUSED, "basis": None}
    assert state.present.value is True


def test_not_present_a_manifest_alone(db, ws):
    state = _state(db, ws, _package(db, ws, h.manifest(h.module_id())))
    assert state.state == states.NOT_PRESENT and state.present.reason
    assert state.allowed.as_dict() == {"value": True, "reason": None, "basis": entitlement.BASIS_DATA_ONLY}


def test_off_until_switched_on_then_on_then_off_again(db, ws):
    package = _present(db, ws)
    first = _state(db, ws, package)
    assert (first.state, first.on.as_dict()) == (states.OFF, {"value": False, "reason": states.NEVER_SWITCHED_ON})

    _switch(db, ws, package.module_id)
    assert _state(db, ws, package).state == states.ON and _state(db, ws, package).on.reason is None

    _switch(db, ws, package.module_id, on=False, off_at=datetime.now(timezone.utc))
    again = _state(db, ws, package)
    assert (again.state, again.on.reason) == (states.OFF, states.SWITCHED_OFF)


def test_read_only_when_the_answer_says_so_even_while_on(db, ws):
    entitlement.REGISTRY.register_provider(
        "contract", lambda session, workspace_id, manifest: Answer(allowed=True, read_only=True, reason="Ended."))
    package = _present(db, ws)
    _switch(db, ws, package.module_id)
    state = _state(db, ws, package)
    assert (state.state, state.read_only, state.on.value) == (states.READ_ONLY, True, True)


def test_one_workspace_never_sees_anothers_choice(db, ws):
    other = h.workspace(db)
    package = _present(db, ws)
    _switch(db, other, package.module_id)

    mine = {state.module_id: state for state in states_for_workspace(db, ws)}
    theirs = {state.module_id: state for state in states_for_workspace(db, other)}

    assert mine[package.module_id].state == states.OFF and mine[package.module_id].choice is None
    assert theirs[package.module_id].state == states.ON
    assert _state(db, ws, package).state == states.OFF


# --------------------------------------------------------------------------- the row


def test_the_row_is_the_shape_section_9_3_shows(db, ws):
    absent, mid = h.module_id(), h.module_id()
    raw = h.manifest(mid, optional=[absent], parts=[h.data_part("records", h.RECORDS),
                                                    h.data_part("screens", h.SCREENS, needs=[absent])])
    package = _package(db, ws, raw, h.files_of(raw, h.ALL_TEXTS))
    ctx = h.operator(db, ws)

    row = module_row(db, ctx, _state(db, ws, package))

    assert list(row) == ROW_KEYS
    assert row == {
        "id": mid, "name": "Example", "description": raw["description"], "icon": "box", "version": "0.1.0",
        "publisher": "Acme", "reviewed": False, "href": f"/m/acme/{mid.split('.', 1)[1]}", "state": "off",
        "present": {"value": True, "reason": None}, "allowed": {"value": True, "reason": None, "basis": "data_only"},
        "on": {"value": False, "reason": states.NEVER_SWITCHED_ON}, "read_only": False, "visible": False,
        "core_version": {"needs": h.CORE_RANGE, "known": False},
        "needs": {"modules": [], "optional": [absent]},
        "parts": [{"socket": "records", "form": "data", "files": ["records.json"], "pages": [], "left_out_for": None},
                  {"socket": "screens", "form": "data", "files": ["screens.json"], "pages": [],
                   "left_out_for": absent}],
        "permissions": [f"{mid}:read", f"{mid}:manage"], "scopes": ["tasks:write"],
        "key": None, "install_request": None, "contact": None,
        "brings": [], "newer_defaults": [],  # PRD-290 §5.2: a module made of records and screens brings nothing
        "packs_waiting_credential": [],  # PRD-297 US-202: module packs waiting for a credential
    }


def test_an_optional_module_that_is_present_leaves_nothing_out(db, ws):
    needed = _present(db, ws)
    raw = h.manifest(h.module_id(), optional=[needed.module_id],
                     parts=[h.data_part("records", h.RECORDS), h.data_part("screens", h.SCREENS, needs=[needed.module_id])])
    package = _package(db, ws, raw, h.files_of(raw, h.ALL_TEXTS))
    row = module_row(db, h.operator(db, ws), _state(db, ws, package))
    assert [part["left_out_for"] for part in row["parts"]] == [None, None]


def test_the_contact_is_the_installs_setting(db, ws, monkeypatch):
    monkeypatch.setattr(config, "MODULES_CONTACT", "modules@acme.example")
    package = _present(db, ws)
    assert module_row(db, h.operator(db, ws), _state(db, ws, package))["contact"] == "modules@acme.example"


def _module_key(db, ws, mid, scopes):
    minted = ApiKeyService.create_api_key(db, ws, f"Module {mid}", key_type="server", permissions=list(scopes))
    db.execute(text("UPDATE sdk_api_keys SET module_id = :m WHERE id = CAST(:id AS uuid)"),
               {"m": mid, "id": minted["id"]})
    db.commit()
    return minted


def test_the_key_is_told_only_to_a_manager_and_only_while_on(db, ws):
    package = _present(db, ws)
    minted = _module_key(db, ws, package.module_id, h.SCOPES)
    manager, _ = h.member(db, ws, "admin")
    editor, _ = h.member(db, ws, "editor")

    assert module_row(db, manager, _state(db, ws, package))["key"] is None  # off
    _switch(db, ws, package.module_id)
    state = _state(db, ws, package)

    assert module_row(db, manager, state)["key"] == {"id": minted["id"], "prefix": minted["key_prefix"],
                                                     "scopes_match": True}
    assert module_row(db, editor, state)["key"] is None


def test_a_key_minted_for_other_scopes_does_not_match(db, ws):
    package = _present(db, ws)
    _module_key(db, ws, package.module_id, ["tasks:read"])
    _switch(db, ws, package.module_id)
    assert module_row(db, h.operator(db, ws), _state(db, ws, package))["key"]["scopes_match"] is False


def test_another_workspaces_key_is_never_told(db, ws):
    other = h.workspace(db)
    package = _present(db, ws)
    _module_key(db, other, package.module_id, h.SCOPES)
    _switch(db, ws, package.module_id)
    assert module_row(db, h.operator(db, ws), _state(db, ws, package))["key"] is None


def test_the_install_request_is_shown_while_its_ticket_is_open(db, ws):
    package = _present(db, ws)
    task = BoardTask(workspace_id=ws, title=f"Install {package.module_id}", status="inbox")
    db.add(task)
    db.commit()
    _switch(db, ws, package.module_id, on=False, task_id=task.id)
    ctx = h.operator(db, ws)

    row = module_row(db, ctx, _state(db, ws, package))
    assert row["install_request"]["task_id"] == task.id and row["install_request"]["number"].startswith("#")

    task.status = "done"
    db.commit()
    assert module_row(db, ctx, _state(db, ws, package))["install_request"] is None


# --------------------------------------------------------------------------- visible, by role


@pytest.mark.parametrize("role, names, seen", [
    ("viewer", ("read",), True), ("viewer", ("manage",), False), ("viewer", ("write",), False),
    ("editor", ("write",), True), ("editor", ("manage",), False),
    ("admin", ("manage",), True), ("owner", ("approve",), True), ("viewer", (), False),
    (None, ("read",), False),
])
def test_visible_by_the_role_and_the_keys_names(db, ws, role, names, seen):
    mid = h.module_id()
    package = _present(db, ws, mid, permissions=[f"{mid}:{name}" for name in names])
    _switch(db, ws, mid)
    ctx, _ = h.member(db, ws, role)

    assert module_row(db, ctx, _state(db, ws, package))["visible"] is seen
    assert [module.id for module in visible_modules(db, ctx)] == ([mid] if seen else [])


def test_the_operator_and_a_super_admin_are_the_owner_and_a_server_key_sees_nothing(db, ws):
    mid = h.module_id()
    _present(db, ws, mid, permissions=[f"{mid}:manage"])
    _switch(db, ws, mid)
    super_admin, _ = h.member(db, ws, None, system_role="super_admin")

    assert [m.id for m in visible_modules(db, h.operator(db, ws))] == [mid]
    assert [m.id for m in visible_modules(db, super_admin)] == [mid]
    assert visible_modules(db, h.server_key(ws)) == ()


def test_visible_modules_lists_only_what_is_present_allowed_and_on_by_name(db, ws):
    zed = _present(db, ws, name="Zed")
    alpha = _present(db, ws, name="alpha")
    off = _present(db, ws, name="Off")
    missing = _package(db, ws, h.manifest(h.module_id(), name="Missing"))
    for package in (zed, alpha, missing):
        _switch(db, ws, package.module_id)

    shown = visible_modules(db, h.operator(db, ws))

    assert [module.id for module in shown] == [alpha.module_id, zed.module_id]
    assert off.module_id not in [module.id for module in shown]
    assert shown[0] == VisibleModule(id=alpha.module_id, name="alpha",
                                     description="One sentence a person reads on the Modules screen.", icon="box",
                                     version="0.1.0", href=f"/m/acme/{alpha.module_id.split('.', 1)[1]}",
                                     read_only=False)
