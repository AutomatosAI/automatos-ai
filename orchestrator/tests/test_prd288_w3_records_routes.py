"""PRD-288 Wave 3 (§11.3; D35 to D39): the records routes, ``api/module_records.py``, over HTTP.

A module whose one part holds §11.1's two types (``tests/helpers_prd288_w3_records_http.py``), stored with
its files and switched on through the real services. People stand in through their request context:

* the ten routes are plain ``def``, mounted, ``…/count`` is declared before ``…/{record_id}``, and each
  carries the gate it should: reads a key's ``records:read``, writes ``members:read`` or a key's
  ``records:write``, the export (a POST: it stamps what deleting everything checks) ``workspace:manage``,
  deleting the module's data ``workspace:delete`` and the fresh sign-in check;
* each route's happy path and answer shape; a viewer reads and cannot change; an editor changes a type
  whose change key is ``write`` and not one whose key is ``manage``; a sensitive value is withheld and
  named; nobody, a manager included, filters, counts or sorts on a sensitive field (the store's 422);
* a caller who may change a type and not read it gets the record back with no data, every field withheld;
* a change while the module is off or read-only is 409 with the reason; a manager reads and exports while
  it is off and after its package is removed, and nobody else does; a manager's write after the package is
  removed is 409 saying so;
* the routes that change one record read it ``FOR UPDATE``; reading one does not;
* a second workspace sees nothing and cannot reach a record by its id;
* the export pages to the end and stamps ``exported_at``; deleting the module's data is refused for an
  admin and before an export, and works for the owner after one, keeping what a type still keeps.

What the module's own key may do is tested in ``test_prd288_w3_records_keys.py``. Real Postgres, rolled back at the end.
"""
from __future__ import annotations

import inspect
import uuid

import pytest
from sqlalchemy import event

from api import module_records
from config import config
from core.auth import step_up
from core.auth.scopes import RECORDS_READ, RECORDS_WRITE
from core.auth.server_key_gate import KEY_SCOPE_MARKER_ATTR
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from router_manifest import MANIFEST_ROUTERS, RouterSpec
from services.module_host import entitlement, states
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.packages import Actor, remove_package
from services.module_host.records import access
from services.module_host.records import export as records_export
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r

BASE = "/api/modules/{module_id}"
RECORDS = BASE + "/records"
ONE = RECORDS + "/{type}/{record_id}"
READS = {("GET", RECORDS), ("GET", RECORDS + "/{type}"), ("GET", RECORDS + "/{type}/count"), ("GET", ONE)}
# The export stamps what deleting everything checks, so it is a POST, and a manager's (workspace:manage).
EXPORT = ("POST", BASE + "/records-export")
WRITES = {("POST", RECORDS + "/{type}"), ("PATCH", ONE), ("DELETE", ONE), ("POST", ONE + "/actions/{action}")}
# Deleting a module's data asks for a fresh sign-in; test_prd261_c1_wire.py pins the app-wide set.
RECORDS_STEP_UP_ROUTES = {("DELETE", RECORDS)}
TEN_ROUTES = READS | WRITES | RECORDS_STEP_UP_ROUTES | {EXPORT}
ANSWER_KEYS = ["module", "types", "actions", "writable", "reason", "exported_at"]
TYPE_KEYS = {"name", "label", "title", "evidence", "fields", "can_read", "can_change", "count"}
RECORD_KEYS = {"id", "type", "data", "withheld", "created_at", "updated_at"}
ENDED = "The contract ended."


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
def mod(db, ws):
    return r.module_on(db, ws)


def _as(db, ws, role):
    return r.client(db, h.member(db, ws, role)[0])


def _incident(client, mid, **changes):
    made = client.post(r.url(mid, "/incident"), json={"data": {**r.INCIDENT, **changes}})
    assert made.status_code == 201, made.text
    return made.json()


def _note(client, mid, incident_id):
    made = client.post(r.url(mid, "/note"), json={"data": r.note_of(incident_id)})
    assert made.status_code == 201, made.text
    return made.json()


def _read_only(monkeypatch):
    registry = ProviderRegistry()
    registry.register_provider("contract", lambda session, workspace_id, manifest: Answer(
        allowed=True, read_only=True, reason=ENDED))
    monkeypatch.setattr(entitlement, "REGISTRY", registry)


def _export_all(client, mid):
    """Every page of the export, in order, until one has no ``next_cursor``."""
    pages, cursor = [], None
    for _ in range(100):
        page = client.post(r.url(mid, "-export"), json={"cursor": cursor})
        assert page.status_code == 200, page.text
        pages.append(page.json())
        cursor = page.json()["next_cursor"]
        if cursor is None:
            return pages
    raise AssertionError("the export never reached its last page")


def _exported(pages):
    return [record for page in pages for records in page["records"].values() for record in records]


# --------------------------------------------------------------------------- the routes' shape


def _routes():
    return {(method, route.path): route for route in module_records.router.routes for method in route.methods}


def _markers(route, attr):
    return [getattr(dep.call, attr) for dep in route.dependant.dependencies if getattr(dep.call, attr, None)]


def test_the_ten_routes_are_plain_def_mounted_and_count_comes_before_one_record():
    routes = _routes()
    assert set(routes) == TEN_ROUTES
    for route in routes.values():
        assert not inspect.iscoroutinefunction(route.endpoint), route.endpoint.__name__
    assert {RouterSpec("api.module_records"), RouterSpec("api.module_pages")} <= set(MANIFEST_ROUTERS)
    paths = [route.path for route in module_records.router.routes]
    assert paths.index(RECORDS + "/{type}/count") < paths.index(ONE)


def test_each_route_carries_its_gate():
    routes = _routes()
    for key in READS:
        assert _markers(routes[key], KEY_SCOPE_MARKER_ATTR) == [RECORDS_READ], key
        assert _markers(routes[key], PERMISSION_MARKER_ATTR) == [], key
    for key in WRITES:
        assert _markers(routes[key], KEY_SCOPE_MARKER_ATTR) == [RECORDS_WRITE], key
        assert _markers(routes[key], PERMISSION_MARKER_ATTR) == [module_records.MEMBER], key
    for key in TEN_ROUTES:
        expected = [config.STEP_UP_MAX_AGE_MINUTES] if key in RECORDS_STEP_UP_ROUTES else []
        assert _markers(routes[key], step_up.STEP_UP_MARKER_ATTR) == expected, key
    assert _markers(routes[EXPORT], PERMISSION_MARKER_ATTR) == [module_records.MANAGE]
    assert _markers(routes[EXPORT], KEY_SCOPE_MARKER_ATTR) == []
    (delete_all,) = RECORDS_STEP_UP_ROUTES
    assert _markers(routes[delete_all], PERMISSION_MARKER_ATTR) == [module_records.OWNER_ONLY]
    assert _markers(routes[delete_all], KEY_SCOPE_MARKER_ATTR) == []


# --------------------------------------------------------------------------- the happy paths


def test_the_types_answer_says_what_this_caller_may_do(db, ws, mod):
    owner = _as(db, ws, "owner")
    _incident(owner, mod.id)
    answer = owner.get(r.url(mod.id))
    assert answer.status_code == 200
    body = answer.json()
    assert list(body) == ANSWER_KEYS
    assert (body["module"], body["writable"], body["reason"], body["exported_at"]) == (mod.id, True, None, None)
    types = {entry["name"]: entry for entry in body["types"]}
    assert set(types) == {"incident", "note"} and set(types["incident"]) == TYPE_KEYS
    assert [field["name"] for field in types["incident"]["fields"]] == [f["name"] for f in r.INCIDENT_FIELDS]
    assert [(t["can_read"], t["can_change"], t["count"]) for t in (types["incident"], types["note"])] == [
        (True, True, 1), (True, True, 0)]
    assert body["actions"] == [{"name": "close", "label": "Close", "type": "incident",
                                "set": {"status": "closed"}, "confirm": "Close this incident?", "can_run": True}]


def test_the_owner_makes_reads_lists_counts_changes_acts_on_and_removes_records(db, ws, mod):
    owner = _as(db, ws, "owner")
    made = _incident(owner, mod.id)
    assert set(made) == RECORD_KEYS and made["type"] == "incident"
    assert made["data"] == r.INCIDENT and made["withheld"] == []
    one = r.url(mod.id, f"/incident/{made['id']}")
    assert owner.get(one).json()["id"] == made["id"]

    listed = owner.get(r.url(mod.id, "/incident")).json()
    assert [record["id"] for record in listed["records"]] == [made["id"]] and listed["next_cursor"] is None
    assert owner.get(r.url(mod.id, "/incident/count"), params={"where.status": "open"}).json() == {"count": 1}
    assert owner.get(r.url(mod.id, "/incident/count"), params={"where.status": "closed"}).json() == {"count": 0}

    changed = owner.patch(one, json={"data": {"severity": "low", "opened_on": None}})
    assert changed.status_code == 200 and changed.json()["data"]["severity"] == "low"
    assert changed.json()["data"].get("opened_on") is None
    closed = owner.post(one + "/actions/close")
    assert closed.status_code == 200 and closed.json()["data"]["status"] == "closed"

    note = _note(owner, mod.id, made["id"])
    assert owner.delete(r.url(mod.id, f"/note/{note['id']}")).status_code == 204
    assert owner.get(r.url(mod.id, f"/note/{note['id']}")).status_code == 404
    kept = owner.delete(one)  # an incident is kept 30 days (keep_days)
    assert kept.status_code == 409 and isinstance(kept.json()["detail"], str)
    assert owner.get(one).status_code == 200


def test_data_that_breaks_the_type_is_422_and_stores_nothing(db, ws, mod):
    owner = _as(db, ws, "owner")
    for data in ({**r.INCIDENT, "severity": "huge"}, {**r.INCIDENT, "colour": "red"}, {"summary": "Only this"}):
        answer = owner.post(r.url(mod.id, "/incident"), json={"data": data})
        assert answer.status_code == 422 and isinstance(answer.json()["detail"], str), data
    assert owner.post(r.url(mod.id, "/incident"), json={"summary": "No data key"}).status_code == 422
    assert owner.get(r.url(mod.id, "/incident/count")).json() == {"count": 0}


def test_what_is_not_there_is_404(db, ws, mod):
    owner = _as(db, ws, "owner")
    incident = _incident(owner, mod.id)
    assert owner.get(r.url(h.module_id())).status_code == 404
    assert owner.get(r.url("not a module")).status_code == 404
    unknown = owner.get(r.url(mod.id, "/ticket"))
    assert (unknown.status_code, unknown.json()["detail"]) == (
        404, module_records.UNKNOWN_TYPE.format(module=mod.id, type="ticket"))
    for record_id in ("not-a-uuid", str(uuid.uuid4())):
        assert owner.get(r.url(mod.id, f"/incident/{record_id}")).status_code == 404
    assert owner.post(r.url(mod.id, f"/incident/{incident['id']}/actions/reopen")).status_code == 404
    note = _note(owner, mod.id, incident["id"])
    assert owner.post(r.url(mod.id, f"/note/{note['id']}/actions/close")).status_code == 404


# --------------------------------------------------------------------------- who may


def test_a_viewer_reads_and_cannot_change(db, ws, mod):
    owner, viewer = _as(db, ws, "owner"), _as(db, ws, "viewer")
    incident = _incident(owner, mod.id)
    one = r.url(mod.id, f"/incident/{incident['id']}")

    assert viewer.get(r.url(mod.id, "/incident")).status_code == 200 and viewer.get(one).status_code == 200
    body = viewer.get(r.url(mod.id)).json()
    assert [(t["can_read"], t["can_change"]) for t in body["types"]] == [(True, False), (True, False)]
    assert body["actions"][0]["can_run"] is False

    refused = viewer.post(r.url(mod.id, "/note"), json={"data": r.note_of(incident["id"])})
    assert (refused.status_code, refused.json()["detail"]) == (
        403, access.CANT_CHANGE.format(label="Note", module=mod.id))
    for answer in (viewer.patch(one, json={"data": {"severity": "low"}}), viewer.post(one + "/actions/close"),
                   viewer.delete(one)):
        assert answer.status_code == 403
    assert owner.get(one).json()["data"] == r.INCIDENT


def test_an_editor_changes_a_write_type_and_not_a_manage_type(db, ws, mod):
    owner, editor = _as(db, ws, "owner"), _as(db, ws, "editor")
    incident = _incident(owner, mod.id)
    refused = editor.post(r.url(mod.id, "/incident"), json={"data": r.INCIDENT})
    assert (refused.status_code, refused.json()["detail"]) == (
        403, access.CANT_CHANGE.format(label="Incident", module=mod.id))
    _note(editor, mod.id, incident["id"])
    types = {t["name"]: t["can_change"] for t in editor.get(r.url(mod.id)).json()["types"]}
    assert types == {"incident": False, "note": True}


def test_a_sensitive_value_is_withheld_and_named_for_who_may_not_change_the_type(db, ws, mod):
    owner = _as(db, ws, "owner")
    incident = _incident(owner, mod.id)
    one = r.url(mod.id, f"/incident/{incident['id']}")
    for role in ("viewer", "editor"):
        seen = _as(db, ws, role).get(one).json()
        assert "reporter" not in seen["data"] and seen["withheld"] == ["reporter"], role
        listed = _as(db, ws, role).get(r.url(mod.id, "/incident")).json()["records"][0]
        assert "reporter" not in listed["data"] and listed["withheld"] == ["reporter"], role
    seen = _as(db, ws, "admin").get(one).json()
    assert seen["data"]["reporter"] == "Dana" and seen["withheld"] == []


@pytest.mark.parametrize("role", ["viewer", "editor", "admin", "owner"])
def test_nobody_filters_counts_or_sorts_on_a_sensitive_field(db, ws, mod, role):
    """The store refuses it for everyone (422 naming the field), a manager included; a plain field works."""
    _incident(_as(db, ws, "owner"), mod.id)
    r.assert_no_sensitive_filter(_as(db, ws, role), mod.id)


def test_a_caller_who_may_change_a_type_and_not_read_it_gets_no_data_back(db, ws):
    mod = r.module_on(db, ws, doc=r.with_note_keys(read="manage", change="write"))
    owner, editor = _as(db, ws, "owner"), _as(db, ws, "editor")
    incident = _incident(owner, mod.id)
    every_field = [field["name"] for field in r.NOTE_FIELDS]

    made = editor.post(r.url(mod.id, "/note"), json={"data": r.note_of(incident["id"])})
    assert made.status_code == 201, made.text
    assert (made.json()["data"], made.json()["withheld"]) == ({}, every_field)
    one = r.url(mod.id, f"/note/{made.json()['id']}")
    changed = editor.patch(one, json={"data": {"subject": "Second look"}})
    assert changed.status_code == 200, changed.text
    assert (changed.json()["data"], changed.json()["withheld"]) == ({}, every_field)

    assert editor.get(one).status_code == 403
    assert owner.get(one).json()["data"]["subject"] == "Second look"


# --------------------------------------------------------------------------- the module's state


def test_a_change_while_off_is_409_with_the_reason_and_only_a_manager_still_reads(db, ws, mod):
    owner, editor = _as(db, ws, "owner"), _as(db, ws, "editor")
    incident = _incident(owner, mod.id)
    r.switch_off(db, ws, mod.package)
    stopped = access.STATE_STOPS.format(module=mod.id, reason=states.SWITCHED_OFF)

    refused = owner.post(r.url(mod.id, "/incident"), json={"data": r.INCIDENT})
    assert (refused.status_code, refused.json()["detail"]) == (409, stopped)
    body = owner.get(r.url(mod.id)).json()
    assert (body["writable"], body["reason"]) == (False, stopped)
    assert [t["can_change"] for t in body["types"]] == [False, False]
    assert owner.get(r.url(mod.id, f"/incident/{incident['id']}")).status_code == 200
    assert _as(db, ws, "admin").get(r.url(mod.id, "/incident")).status_code == 200

    for answer in (editor.get(r.url(mod.id)), editor.get(r.url(mod.id, "/incident")),
                   editor.post(r.url(mod.id, "/note"), json={"data": r.note_of(incident["id"])})):
        assert (answer.status_code, answer.json()["detail"]) == (404, access.NOT_ON_HERE.format(module=mod.id))


def test_a_change_while_read_only_is_409_with_the_reason_and_reads_still_work(db, ws, mod, monkeypatch):
    owner, editor = _as(db, ws, "owner"), _as(db, ws, "editor")
    incident = _incident(owner, mod.id)
    _read_only(monkeypatch)
    refused = editor.post(r.url(mod.id, "/note"), json={"data": r.note_of(incident["id"])})
    assert (refused.status_code, refused.json()["detail"]) == (
        409, access.STATE_STOPS.format(module=mod.id, reason=ENDED))
    assert owner.post(r.url(mod.id, f"/incident/{incident['id']}/actions/close")).status_code == 409
    assert _as(db, ws, "viewer").get(r.url(mod.id, "/incident")).status_code == 200
    assert editor.get(r.url(mod.id)).json()["writable"] is False


def test_after_the_package_is_removed_a_manager_reads_and_exports_and_nobody_else_does(db, ws, mod):
    owner = _as(db, ws, "owner")
    _note(owner, mod.id, _incident(owner, mod.id)["id"])
    remove_package(db, mod.id, Actor(workspace_id=ws, user_id=None))

    for role in ("owner", "admin"):
        manager = _as(db, ws, role)
        body = manager.get(r.url(mod.id)).json()
        assert (body["types"], body["actions"], body["writable"]) == ([], [], False), role
        assert body["reason"] == access.PACKAGE_GONE.format(module=mod.id)
        assert len(_exported(_export_all(manager, mod.id))) == 2, role
    for role in ("editor", "viewer"):
        member = _as(db, ws, role)
        assert member.get(r.url(mod.id)).status_code == 404 and member.post(r.url(mod.id, "-export")).status_code == 403
    assert owner.get(r.url(mod.id, "/incident")).status_code == 404  # no type is declared any more


def test_a_managers_write_after_the_package_is_removed_is_409_saying_so(db, ws, mod):
    owner = _as(db, ws, "owner")
    one = r.url(mod.id, f"/incident/{_incident(owner, mod.id)['id']}")
    remove_package(db, mod.id, Actor(workspace_id=ws, user_id=None))
    gone = access.PACKAGE_GONE.format(module=mod.id)

    for answer in (owner.post(r.url(mod.id, "/incident"), json={"data": r.INCIDENT}),
                   owner.patch(one, json={"data": {"severity": "low"}}), owner.delete(one),
                   owner.post(one + "/actions/close")):
        assert (answer.status_code, answer.json()["detail"]) == (409, gone)
    assert _as(db, ws, "editor").post(r.url(mod.id, "/incident"), json={"data": r.INCIDENT}).status_code == 404


# --------------------------------------------------------------------------- locking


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


def _locked(statements) -> list:
    return [s for s in statements if "FROM module_records" in s and "FOR UPDATE" in s]


def test_the_routes_that_change_one_record_read_it_for_update(db, ws, mod, test_engine):
    owner = _as(db, ws, "owner")
    one = r.url(mod.id, f"/incident/{_incident(owner, mod.id)['id']}")
    note = r.url(mod.id, f"/note/{_note(owner, mod.id, _incident(owner, mod.id)['id'])['id']}")

    read, sent = _sent(test_engine, lambda: owner.get(one))
    assert read.status_code == 200 and _locked(sent) == []
    for run in (lambda: owner.patch(one, json={"data": {"severity": "low"}}),
                lambda: owner.post(one + "/actions/close"), lambda: owner.delete(note)):
        answer, sent = _sent(test_engine, run)
        assert answer.status_code in (200, 204), answer.text
        assert len(_locked(sent)) == 1, sent


# --------------------------------------------------------------------------- tenancy


def test_a_second_workspace_sees_nothing_and_cannot_reach_a_record_by_its_id(db, ws, mod):
    incident = _incident(_as(db, ws, "owner"), mod.id)
    other = h.workspace(db)
    r.switch_on(db, other, mod.package)
    theirs = _as(db, other, "owner")
    one = r.url(mod.id, f"/incident/{incident['id']}")

    assert theirs.get(r.url(mod.id, "/incident")).json()["records"] == []
    assert theirs.get(r.url(mod.id, "/incident/count")).json() == {"count": 0}
    assert [t["count"] for t in theirs.get(r.url(mod.id)).json()["types"]] == [0, 0]
    for answer in (theirs.get(one), theirs.patch(one, json={"data": {"severity": "low"}}),
                   theirs.post(one + "/actions/close"), theirs.delete(one)):
        assert answer.status_code == 404
    assert _exported(_export_all(theirs, mod.id)) == []


# --------------------------------------------------------------------------- export and delete everything


def test_the_export_pages_to_the_end_and_stamps_exported_at(db, ws, mod, monkeypatch):
    monkeypatch.setattr(records_export, "EXPORT_PAGE_SIZE", 2)
    owner = _as(db, ws, "owner")
    made = {_incident(owner, mod.id, summary=f"Incident {n}")["id"] for n in range(3)}

    pages, cursor = [], None
    while True:
        assert owner.get(r.url(mod.id)).json()["exported_at"] is None  # not taken until the last page
        # The first page with no body at all, as a first page may be asked; then by the cursor.
        page = (owner.post(r.url(mod.id, "-export"), json={"cursor": cursor}) if cursor
                else owner.post(r.url(mod.id, "-export")))
        assert page.status_code == 200
        assert {"module", "version", "exported_at", "types", "records", "next_cursor"} <= set(page.json())
        pages.append(page.json())
        cursor = page.json()["next_cursor"]
        if cursor is None or len(pages) > 5:
            break
    assert cursor is None
    assert (pages[0]["module"], pages[0]["version"]) == (mod.id, h.VERSION)
    records = _exported(pages)
    assert {record["id"] for record in records} == made
    assert all(record["data"]["reporter"] == "Dana" for record in records)  # a manager's export holds them
    assert owner.get(r.url(mod.id)).json()["exported_at"] is not None


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_only_a_manager_exports(db, ws, mod, role):
    answer = _as(db, ws, role).post(r.url(mod.id, "-export"), json={})
    assert answer.status_code == 403 and isinstance(answer.json()["detail"], str)
    assert _as(db, ws, "owner").get(r.url(mod.id)).json()["exported_at"] is None


def test_deleting_the_module_s_data_is_the_owner_s_after_an_export(db, ws, mod):
    owner = _as(db, ws, "owner")
    incident = _incident(owner, mod.id)
    _note(owner, mod.id, incident["id"])

    admin = _as(db, ws, "admin").delete(r.url(mod.id))
    assert admin.status_code == 403
    before = owner.delete(r.url(mod.id))
    assert before.status_code == 409 and isinstance(before.json()["detail"], str)

    _export_all(owner, mod.id)
    deleted = owner.delete(r.url(mod.id))
    assert deleted.status_code == 200 and deleted.json() == {"deleted": 1, "kept": 1}  # the incident is kept 30 days
    assert owner.get(r.url(mod.id, "/note/count")).json() == {"count": 0}
    assert owner.get(r.url(mod.id, f"/incident/{incident['id']}")).status_code == 200


def test_the_owner_deletes_the_module_s_data_while_it_is_off(db, ws, mod):
    owner = _as(db, ws, "owner")
    _note(owner, mod.id, _incident(owner, mod.id)["id"])
    r.switch_off(db, ws, mod.package)
    _export_all(owner, mod.id)
    deleted = owner.delete(r.url(mod.id))
    assert deleted.status_code == 200 and deleted.json() == {"deleted": 1, "kept": 1}
