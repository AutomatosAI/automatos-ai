"""PRD-290 US-204: who writes a field the module owns, the defaults core writes, and who made a record.

A module whose records file declares ``ask`` (``tests/helpers_prd290_w2_makers.py``), stored and switched on through
the real services, written through the records routes (a person), the record tools (an agent for a person) and the
module's own key:

* a person whose role holds the type's change key is refused (422, naming the field) a create or a change whose data
  names a field ``written_by`` the module, and so is an agent through ``platform_create_module_record`` and
  ``platform_change_module_record`` (the same sentence); nothing is written; the module's key writes it; a declared
  action that sets it runs for the person;
* a create that leaves out a field with a default gets the default, for a person, an agent and the module's key;
* the ``maker`` field holds the caller: a person, an agent with the person it acted for, or the module; a read serves
  it as stored with the names it points at in this workspace; nobody, the module's key included, sets it.

Real Postgres, rolled back at the end. Not run locally: CI is the first run.
"""
from __future__ import annotations

import pytest

from config import config
from core.models.module_host import ModuleRecord
from modules.tools.discovery import handlers_module_records as tools
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.module_host.records.written import CORE_FILLS, MODULE_WRITES
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r
from tests import helpers_prd290_w2_makers as m

UNPROCESSABLE = 422
ANSWER = {"answer": "Yes: every node is ready."}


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
    return r.module_on(db, ws, doc=m.ASKS_DOC)


@pytest.fixture
def owner(db, ws, mod):
    """The workspace's owner, whose agent is one of the module's own (the agents that write its records)."""
    return m.person_in(db, ws, "owner", name=m.PERSON_NAME, module_id=mod.id)


def _asks(mid, tail=""):
    return r.url(mid, "/ask" + tail)


def _made(client, mid, **data):
    made = client.post(_asks(mid), json={"data": {**m.QUESTION, **data}})
    assert made.status_code == 201, made.text
    return made.json()


def _refused_http(answer, sentence):
    assert (answer.status_code, answer.json()["detail"]) == (UNPROCESSABLE, sentence), answer.text


def _refused_tool(answer, sentence):
    assert answer == {"success": False, "error": sentence}, answer


def _stored(db, record_id) -> dict:
    db.expire_all()
    return dict(db.query(ModuleRecord).filter(ModuleRecord.id == record_id).one().data)


# --------------------------------------------------------------------------- written_by: module


@pytest.mark.parametrize("field, value", [("answer", "Yes"), ("state", "answered"), ("answer", None)])
def test_a_person_with_the_change_key_cannot_write_a_field_the_module_writes(db, ws, mod, owner, field, value):
    sentence = MODULE_WRITES.format(name=f'"{field}"')
    _refused_http(owner.client.post(_asks(mod.id), json={"data": {**m.QUESTION, field: value}}), sentence)
    assert db.query(ModuleRecord).filter(ModuleRecord.module_id == mod.id).count() == 0

    made = _made(owner.client, mod.id)
    before = _stored(db, made["id"])
    _refused_http(owner.client.patch(_asks(mod.id, f"/{made['id']}"), json={"data": {field: value}}), sentence)
    assert _stored(db, made["id"]) == before


def test_an_agent_cannot_write_a_field_the_module_writes_through_its_tools(db, ws, mod, owner):
    sentence = MODULE_WRITES.format(name='"answer"')
    _refused_tool(m.call(tools.create_module_record, db, ws, owner, module_id=mod.id, type="ask",
                         data={**m.QUESTION, **ANSWER}), sentence)
    made = _made(owner.client, mod.id)
    before = _stored(db, made["id"])
    _refused_tool(m.call(tools.change_module_record, db, ws, owner, module_id=mod.id, type="ask",
                         record_id=made["id"], data=ANSWER), sentence)
    assert _stored(db, made["id"]) == before


def test_the_modules_key_writes_a_field_the_module_writes(db, ws, mod, owner):
    key = r.client(db, secret=mod.key.secret)
    made = _made(key, mod.id, answer="Not yet", state="answered")
    assert (made["data"]["answer"], made["data"]["state"]) == ("Not yet", "answered")
    asked = _made(owner.client, mod.id)
    changed = key.patch(_asks(mod.id, f"/{asked['id']}"), json={"data": {**ANSWER, "state": "answered"}})
    assert changed.status_code == 200, changed.text
    assert _stored(db, asked["id"])["answer"] == ANSWER["answer"]


def test_a_declared_action_sets_a_field_the_module_writes_for_a_person(db, ws, mod, owner):
    asked = _made(owner.client, mod.id)
    ran = owner.client.post(_asks(mod.id, f"/{asked['id']}/actions/answered"))
    assert ran.status_code == 200, ran.text
    assert ran.json()["data"]["state"] == "answered"


# --------------------------------------------------------------------------- defaults


def test_a_create_that_leaves_out_a_field_with_a_default_gets_it(db, ws, mod, owner):
    key = r.client(db, secret=mod.key.secret)
    by_tool = m.call(tools.create_module_record, db, ws, owner, module_id=mod.id, type="ask", data=m.QUESTION)
    assert by_tool["success"] is True, by_tool
    for record in (_made(owner.client, mod.id), by_tool[tools.RECORD_DATA_KEY], _made(key, mod.id)):
        stored = _stored(db, record["id"])
        assert (stored["state"], stored["priority"]) == ("new", "normal")
        assert "answer" not in stored
    chosen = _made(owner.client, mod.id, priority="high")
    assert _stored(db, chosen["id"])["priority"] == "high"


# --------------------------------------------------------------------------- the maker


def test_the_maker_field_holds_a_person_who_makes_a_record(db, ws, mod, owner):
    made = _made(owner.client, mod.id)
    assert _stored(db, made["id"])["made_by"] == m.by_person(owner.pk)
    assert made["data"]["made_by"] == m.named(m.by_person(owner.pk), person=m.PERSON_NAME)
    read = owner.client.get(_asks(mod.id, f"/{made['id']}")).json()
    assert read["data"]["made_by"] == m.named(m.by_person(owner.pk), person=m.PERSON_NAME)
    listed = owner.client.get(_asks(mod.id)).json()["records"]
    assert listed[0]["data"]["made_by"] == m.named(m.by_person(owner.pk), person=m.PERSON_NAME)


def test_the_maker_field_holds_an_agent_and_the_person_it_acted_for(db, ws, mod, owner):
    made = m.call(tools.create_module_record, db, ws, owner, module_id=mod.id, type="ask", data=m.QUESTION)
    record = made[tools.RECORD_DATA_KEY]
    assert _stored(db, record["id"])["made_by"] == m.by_agent(owner.pk, owner.agent_id)
    expected = m.named(m.by_agent(owner.pk, owner.agent_id), person=m.PERSON_NAME, agent=m.AGENT_NAME)
    assert record["data"]["made_by"] == expected
    assert owner.client.get(_asks(mod.id, f"/{record['id']}")).json()["data"]["made_by"] == expected


def test_the_maker_field_holds_the_module_for_its_key(db, ws, mod, owner):
    made = _made(r.client(db, secret=mod.key.secret), mod.id)
    assert _stored(db, made["id"])["made_by"] == m.by_module(mod.id)
    assert owner.client.get(_asks(mod.id, f"/{made['id']}")).json()["data"]["made_by"] == m.named(m.by_module(mod.id))


def test_a_person_with_no_display_name_is_served_by_id_alone(db, ws, mod):
    unnamed = m.person_in(db, ws, "admin")
    made = _made(unnamed.client, mod.id)
    assert made["data"]["made_by"] == m.named(m.by_person(unnamed.pk))


def test_nobody_sets_the_maker_field(db, ws, mod, owner):
    sentence = CORE_FILLS.format(name='"made_by"')
    key = r.client(db, secret=mod.key.secret)
    claimed = {**m.QUESTION, "made_by": m.by_person(owner.pk)}
    for client in (owner.client, key):
        _refused_http(client.post(_asks(mod.id), json={"data": claimed}), sentence)
    _refused_tool(m.call(tools.create_module_record, db, ws, owner, module_id=mod.id, type="ask", data=claimed),
                  sentence)
    made = _made(owner.client, mod.id)
    for client in (owner.client, key):
        _refused_http(client.patch(_asks(mod.id, f"/{made['id']}"), json={"data": {"made_by": None}}), sentence)
    _refused_tool(m.call(tools.change_module_record, db, ws, owner, module_id=mod.id, type="ask",
                         record_id=made["id"], data={"made_by": m.by_module(mod.id)}), sentence)
    assert _stored(db, made["id"])["made_by"] == m.by_person(owner.pk)


def test_the_maker_field_is_neither_a_filter_nor_a_sort(db, ws, mod, owner):
    _made(owner.client, mod.id)
    assert owner.client.get(_asks(mod.id), params={"sort": "made_by"}).status_code == UNPROCESSABLE
    assert owner.client.get(_asks(mod.id), params={"where.made_by": "x"}).status_code == UNPROCESSABLE
