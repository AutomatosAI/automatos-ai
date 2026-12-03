"""PRD-290 US-204, on the record store: an upgrade that adds ``written_by``, defaults and a ``maker`` field, the
export and the audit row.

* Records stored before the upgrade read under the new type as they did, with no ``maker`` value and nothing
  rewritten; a person still changes one, and a change that meets one without a required field the module writes
  writes that field's default.
* The export carries the maker value as it is stored (ids only); a record made before the field has none.
* The audit row of a create carries the maker value as stored: a person, an agent with its person, the module.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import pytest

from core.models.module_host import ModuleRecord
from core.workspaces.audit import AuditLog
from services.module_host.records.export import export_page
from services.module_host.records.store import (
    Writer, change_record, create_record, get_record, served,
)
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records as r
from tests import helpers_prd290_w2_makers as m

MID = "acme.asks"
VERSION = "1.1.0"


def _before_upgrade() -> dict:
    """``ASKS_DOC`` as its first version declared it: no ``written_by``, no default, no ``maker`` field, and
    ``state`` optional."""
    document = m.asks_doc()
    fields = [dict(field) for field in document["types"][0]["fields"] if field["type"] != "maker"]
    for field in fields:
        field.pop("written_by", None)
        field.pop("default", None)
        if field["name"] == "state":
            field["required"] = False
    document["types"][0]["fields"] = fields
    return document


BEFORE = r.declared({r.RECORDS_FILE: _before_upgrade()})
AFTER = r.declared({r.RECORDS_FILE: m.ASKS_DOC})
ASK_BEFORE, ASK_AFTER = BEFORE.type("ask"), AFTER.type("ask")


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def person(db):
    return r.writer(db)


def _old_record(db, writer) -> ModuleRecord:
    return create_record(db, MID, BEFORE, ASK_BEFORE, {**m.QUESTION, "answer": "Maybe", "priority": "high"}, writer)


def _created_row(db, record_id) -> AuditLog:
    return (db.query(AuditLog).filter(AuditLog.resource_type == "module_record",
                                      AuditLog.resource_id == str(record_id),
                                      AuditLog.action == "module_record:created").one())


def test_an_upgrade_adding_the_attributes_leaves_stored_records_readable_and_unchanged(db, person):
    writer, ws = person
    record = _old_record(db, writer)
    stored = dict(record.data)

    db.expire_all()
    found = get_record(db, ws, MID, ASK_AFTER, record.id)
    answer = served(found, ASK_AFTER, with_sensitive=True)
    assert answer["data"] == stored and "made_by" not in answer["data"] and "state" not in answer["data"]
    db.expire_all()
    assert get_record(db, ws, MID, ASK_AFTER, record.id).data == stored


def test_a_person_changes_a_record_stored_before_the_upgrade(db, person):
    writer, ws = person
    record = _old_record(db, writer)
    change_record(db, MID, AFTER, ASK_AFTER, record, {"priority": "normal"}, writer)

    db.expire_all()
    data = get_record(db, ws, MID, ASK_AFTER, record.id).data
    assert data == {**m.QUESTION, "answer": "Maybe", "priority": "normal", "state": "new"}
    assert "made_by" not in data


def test_the_export_carries_the_maker_value_as_stored(db, person):
    writer, ws = person
    old = _old_record(db, writer)
    made = create_record(db, MID, AFTER, ASK_AFTER, m.QUESTION, writer)

    page = export_page(db, ws, MID, VERSION, AFTER, None, writer)
    exported = {item["id"]: item["data"] for item in page["records"]["ask"]}
    assert exported[str(made.id)]["made_by"] == m.by_person(writer.user_id)
    assert "made_by" not in exported[str(old.id)]
    assert [field["type"] for field in page["types"][0]["fields"]][-1] == "maker"


def test_the_audit_row_of_a_create_carries_the_maker_value(db, person):
    writer, ws = person
    agent_id = m.agent_in(db, ws)
    by_agent = Writer(workspace_id=ws, user_id=writer.user_id, agent_id=agent_id, agent_name=m.AGENT_NAME)
    by_key = Writer(workspace_id=ws, key_id="module-key-row")
    expected = (m.by_person(writer.user_id), m.by_agent(writer.user_id, agent_id), m.by_module(MID))
    for who, maker in zip((writer, by_agent, by_key), expected):
        record = create_record(db, MID, AFTER, ASK_AFTER, m.QUESTION, who)
        assert record.data["made_by"] == maker
        assert _created_row(db, record.id).details["maker"] == maker

    changed = change_record(db, MID, AFTER, ASK_AFTER, record, {"priority": "high"}, by_key)
    row = (db.query(AuditLog).filter(AuditLog.resource_id == str(changed.id),
                                     AuditLog.action == "module_record:changed").one())
    assert "maker" not in row.details
