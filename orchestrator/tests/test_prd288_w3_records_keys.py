"""PRD-288 Wave 3 (§11.3, D36, D44): a module's own key on the records routes, ``api/module_records.py``.

The key is minted by switching the module on (``services/module_host/switching.py``) and goes through the
real key resolution (``core.auth.hybrid._resolve_sdk_key_context``): its scope, its workspace and the module
key gate (``core/auth/module_key_gate.py``), with the scope the route names.

* with ``records:read`` it reads its own module's records, sensitive values included, and filters and
  sorts on them; with ``records:write`` it makes, changes, runs an action on and removes them, whatever key
  the type names, and each write it makes leaves the gate's audit row;
* without ``records:write`` it is refused a write by the gate, and ``GET /records`` says it may change nothing;
* another module's key and a server key of no module are refused (403, a sentence), whatever their scopes;
* in another workspace it sees nothing of this one's records;
* it never exports and never deletes the module's data;
* while the module is read-only the gate lets it read and refuses its writes.

Real Postgres, rolled back at the end.
"""
from __future__ import annotations

import pytest

from config import config
from core.auth import module_key_gate
from core.auth.scopes import RECORDS_READ, RECORDS_WRITE
from core.services.api_key_service import ApiKeyService
from core.workspaces.audit import AuditLog
from services.module_host import entitlement
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.records import access
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r

ENDED = "The contract ended."
LACKS_WRITE = f"API key lacks required scope: {RECORDS_WRITE}"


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


@pytest.fixture
def owner(db, ws):
    return r.client(db, h.member(db, ws, "owner")[0])


def _incident(client, mid):
    made = client.post(r.url(mid, "/incident"), json={"data": r.INCIDENT})
    assert made.status_code == 201, made.text
    return made.json()


def _key_writes(db, ws, mid):
    db.expire_all()
    return (db.query(AuditLog).filter(AuditLog.workspace_id == ws, AuditLog.resource_id == mid,
                                      AuditLog.action == module_key_gate.KEY_WRITE).count())


def test_the_module_s_key_reads_its_records_with_their_sensitive_values(db, ws, mod, owner):
    incident = _incident(owner, mod.id)
    key = r.client(db, secret=mod.key.secret)

    body = key.get(r.url(mod.id)).json()
    assert body["writable"] is True
    assert [(t["can_read"], t["can_change"], t["count"]) for t in body["types"]] == [(True, True, 1), (True, True, 0)]
    assert body["actions"][0]["can_run"] is True

    seen = key.get(r.url(mod.id, f"/incident/{incident['id']}")).json()
    assert seen["data"]["reporter"] == "Dana" and seen["withheld"] == []
    listed = key.get(r.url(mod.id, "/incident"), params={"where.reporter": "Dana", "sort": "reporter"})
    assert listed.status_code == 200 and [rec["id"] for rec in listed.json()["records"]] == [incident["id"]]
    assert key.get(r.url(mod.id, "/incident/count"), params={"where.reporter": "Dana"}).json() == {"count": 1}
    assert _key_writes(db, ws, mod.id) == 0


def test_the_module_s_key_writes_its_records_whatever_key_the_type_names(db, ws, mod):
    key = r.client(db, secret=mod.key.secret)
    incident = _incident(key, mod.id)  # the incident type's change key is manage: the key still writes
    one = r.url(mod.id, f"/incident/{incident['id']}")
    assert key.patch(one, json={"data": {"severity": "low"}}).json()["data"]["severity"] == "low"
    assert key.post(one + "/actions/close").json()["data"]["status"] == "closed"
    note = key.post(r.url(mod.id, "/note"), json={"data": r.note_of(incident["id"])})
    assert note.status_code == 201
    assert key.delete(r.url(mod.id, f"/note/{note.json()['id']}")).status_code == 204
    assert _key_writes(db, ws, mod.id) == 5


def test_a_key_without_records_write_reads_and_is_refused_a_write(db, ws, owner):
    reader = r.module_on(db, ws, scopes=(RECORDS_READ,))
    incident = _incident(owner, reader.id)
    key = r.client(db, secret=reader.key.secret)

    assert key.get(r.url(reader.id, "/incident")).status_code == 200
    body = key.get(r.url(reader.id)).json()
    assert [t["can_change"] for t in body["types"]] == [False, False] and body["actions"][0]["can_run"] is False
    refused = key.post(r.url(reader.id, "/incident"), json={"data": r.INCIDENT})
    assert (refused.status_code, refused.json()["detail"]) == (403, LACKS_WRITE)
    assert key.post(r.url(reader.id, f"/incident/{incident['id']}/actions/close")).status_code == 403


def test_another_module_s_key_is_refused_whatever_its_scopes(db, ws, mod, owner):
    incident = _incident(owner, mod.id)
    other = r.module_on(db, ws)
    key = r.client(db, secret=other.key.secret)
    sentence = access.OTHER_MODULES_KEY.format(module=mod.id)
    for answer in (key.get(r.url(mod.id)), key.get(r.url(mod.id, f"/incident/{incident['id']}")),
                   key.post(r.url(mod.id, "/incident"), json={"data": r.INCIDENT})):
        assert (answer.status_code, answer.json()["detail"]) == (403, sentence)


def test_a_server_key_of_no_module_is_refused_whatever_its_scopes(db, ws, mod, owner):
    _incident(owner, mod.id)
    secret = ApiKeyService.create_api_key(db, ws, "a product's backend", key_type="server",
                                          permissions=[RECORDS_READ, RECORDS_WRITE])["key"]
    key = r.client(db, secret=secret)
    sentence = access.PLAIN_KEY.format(module=mod.id)
    for answer in (key.get(r.url(mod.id)), key.get(r.url(mod.id, "/incident")),
                   key.post(r.url(mod.id, "/incident"), json={"data": r.INCIDENT})):
        assert (answer.status_code, answer.json()["detail"]) == (403, sentence)


def test_the_key_in_another_workspace_sees_nothing_of_this_one(db, ws, mod, owner):
    incident = _incident(owner, mod.id)
    other = h.workspace(db)
    theirs = r.client(db, secret=r.switch_on(db, other, mod.package).secret)
    assert theirs.get(r.url(mod.id, "/incident")).json()["records"] == []
    assert theirs.get(r.url(mod.id, f"/incident/{incident['id']}")).status_code == 404
    assert theirs.patch(r.url(mod.id, f"/incident/{incident['id']}"), json={"data": {"severity": "low"}}).status_code == 404


def test_the_key_never_exports_and_never_deletes_the_module_s_data(db, ws, mod, owner):
    _incident(owner, mod.id)
    key = r.client(db, secret=mod.key.secret)
    exported = key.get(r.url(mod.id, "-export"))
    assert (exported.status_code, exported.json()["detail"]) == (403, access.KEY_NEVER_EXPORTS)
    assert key.delete(r.url(mod.id)).status_code == 403
    assert owner.get(r.url(mod.id, "/incident/count")).json() == {"count": 1}


def test_while_read_only_the_gate_lets_the_key_read_and_refuses_its_writes(db, ws, mod, monkeypatch):
    key = r.client(db, secret=mod.key.secret)
    _incident(key, mod.id)
    registry = ProviderRegistry()
    registry.register_provider("contract", lambda session, workspace_id, manifest: Answer(
        allowed=True, read_only=True, reason=ENDED))
    monkeypatch.setattr(entitlement, "REGISTRY", registry)

    assert key.get(r.url(mod.id, "/incident")).status_code == 200
    refused = key.post(r.url(mod.id, "/incident"), json={"data": r.INCIDENT})
    assert refused.status_code == 403 and ENDED in refused.json()["detail"]
