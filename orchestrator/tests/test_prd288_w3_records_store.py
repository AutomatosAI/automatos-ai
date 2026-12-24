"""PRD-288 Wave 3 (§11.2, §11.3): a module's records in a workspace, on the database.

* Make, read, change, run an action, delete; each write leaves one audit row in the same transaction, naming the
  fields and never a value, by a person or by the module's key.
* A ``record`` field must name an existing record of the right type, in the same module and workspace.
* A list filters on each kind of field (choice, boolean, record, text), sorts on each kind (text, number, date,
  datetime, created_at) both ways, and pages to the end with no record twice or missed; a record with no value in
  the sorted field comes last. A count takes the same filters. Nobody filters, counts or sorts on a sensitive
  field. A cursor that is not the list's is refused.
* Another workspace sees nothing. A sensitive field is withheld from a reader who may not change the type. An
  upgrade that drops a field leaves the stored value and stops serving it.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import base64
import json
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import event

from core.models.module_host import ModuleRecord
from core.workspaces.audit import AuditLog
from services.module_host.records import store
from services.module_host.records.store import (
    RecordRefused, Writer, change_record, count_records, create_record, delete_record, get_record, list_records,
    parse_query, parse_where, run_action, served, type_view,
)
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records as r

DECLARED = r.declared({r.RECORDS_FILE: r.RICH})
INCIDENT, NOTE, READING = (DECLARED.type(name) for name in ("incident", "note", "reading"))
MID = "acme.records"


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def person(db):
    return r.writer(db)


def _audits(db, record_id) -> list:
    return db.query(AuditLog).filter(AuditLog.resource_type == "module_record",
                                     AuditLog.resource_id == str(record_id)).order_by(AuditLog.id).all()


def _incident(db, writer, **changes) -> ModuleRecord:
    return create_record(db, MID, DECLARED, INCIDENT, r.incident(**changes), writer)


# --------------------------------------------------------------------------- writes


def test_a_record_is_made_read_and_served_with_its_audit_row(db, person):
    writer, ws = person
    record = _incident(db, writer)

    db.expire_all()
    found = get_record(db, ws, MID, INCIDENT, record.id)
    answer = served(found, INCIDENT, with_sensitive=True)
    assert answer["data"] == r.incident() and answer["withheld"] == [] and answer["type"] == "incident"
    assert answer["id"] == str(record.id) and answer["created_at"] == answer["updated_at"]
    assert (found.created_by, found.created_by_key, found.updated_by) == (writer.user_id, None, writer.user_id)
    (audit,) = _audits(db, record.id)
    assert (audit.action, audit.actor_type, audit.user_id, audit.workspace_id) == (
        "module_record:created", "user", writer.user_id, ws)
    assert audit.details == {"module": MID, "type": "incident", "done": "created",
                             "fields": ["opened_on", "reporter", "severity", "status", "summary"]}
    assert "Ana Example" not in json.dumps(audit.details) and "Disk full" not in json.dumps(audit.details)


def test_a_reader_who_may_not_change_the_type_has_the_sensitive_field_withheld(db, person):
    record = _incident(db, person[0])
    answer = served(record, INCIDENT, with_sensitive=False)
    assert "reporter" not in answer["data"] and answer["withheld"] == ["reporter"]
    assert answer["data"]["summary"] == "Disk full on the build host"


def test_the_modules_key_writes_as_the_module(db, person):
    _, ws = person
    key = Writer(workspace_id=ws, key_id="key-123")
    record = _incident(db, key)
    assert (record.created_by, record.created_by_key) == (None, "key-123")
    (audit,) = _audits(db, record.id)
    assert (audit.actor_type, audit.user_id, audit.details["key_id"]) == ("module", None, "key-123")


def test_a_writer_is_a_person_or_a_key_never_both_or_neither():
    for kwargs in ({}, {"user_id": 1, "key_id": "k"}):
        with pytest.raises(ValueError):
            Writer(workspace_id=uuid.uuid4(), **kwargs)


def test_a_change_sets_fields_and_names_them_in_its_audit_row(db, person):
    writer, ws = person
    record = _incident(db, writer)
    made = record.updated_at

    change_record(db, MID, DECLARED, INCIDENT, record, {"status": "closed", "reporter": None}, writer)

    db.expire_all()
    found = get_record(db, ws, MID, INCIDENT, record.id)
    assert found.data["status"] == "closed" and "reporter" not in found.data and found.updated_at > made
    changed = _audits(db, record.id)[-1]
    assert (changed.action, changed.details["fields"]) == ("module_record:changed", ["reporter", "status"])
    assert "Ana Example" not in json.dumps(changed.details)


def test_a_change_that_breaks_the_type_is_refused_and_writes_nothing(db, person):
    writer, ws = person
    record = _incident(db, writer)
    with pytest.raises(RecordRefused) as refused:
        change_record(db, MID, DECLARED, INCIDENT, record, {"summary": None}, writer)
    assert refused.value.code == "data" and '"summary"' in refused.value.message
    assert len(_audits(db, record.id)) == 1


def test_an_action_sets_what_it_declares(db, person):
    writer, _ = person
    record = _incident(db, writer)
    run_action(db, MID, DECLARED, DECLARED.action("close"), record, writer)
    assert record.data["status"] == "closed"
    audit = _audits(db, record.id)[-1]
    assert (audit.action, audit.details["action"], audit.details["fields"]) == (
        "module_record:action_run", "close", ["status"])


def test_an_action_of_another_type_is_refused(db, person):
    writer, _ = person
    note = create_record(db, MID, DECLARED, NOTE, {"incident": str(_incident(db, writer).id), "text": "Seen.",
                                                   "at": "2026-12-03T09:00:00Z"}, writer)
    with pytest.raises(RecordRefused) as refused:
        run_action(db, MID, DECLARED, DECLARED.action("close"), note, writer)
    assert refused.value.code == "missing"


def test_a_record_of_another_workspace_or_module_cannot_be_written_through(db, person):
    writer, _ = person
    record = _incident(db, writer)
    elsewhere, _ = r.writer(db)
    for who, module in ((elsewhere, MID), (writer, "acme.other")):
        with pytest.raises(RecordRefused) as refused:
            change_record(db, module, DECLARED, INCIDENT, record, {"status": "closed"}, who)
        assert refused.value.code == "missing"


def test_a_delete_leaves_an_audit_row(db, person):
    writer, ws = person
    record = _incident(db, writer)
    note = create_record(db, MID, DECLARED, NOTE, {"incident": str(record.id), "text": "Seen.",
                                                   "at": "2026-12-03T09:00:00Z"}, writer)
    delete_record(db, MID, NOTE, note, writer)
    assert get_record(db, ws, MID, NOTE, note.id) is None
    assert [audit.action for audit in _audits(db, note.id)] == ["module_record:created", "module_record:deleted"]


def test_a_record_younger_than_keep_days_cannot_be_deleted(db, person):
    writer, ws = person
    record = _incident(db, writer)
    ends = (record.created_at + timedelta(days=30)).date().isoformat()

    with pytest.raises(RecordRefused) as refused:
        delete_record(db, MID, INCIDENT, record, writer)
    assert refused.value.code == "kept" and "30 days" in refused.value.message and ends in refused.value.message

    record.created_at = record.created_at - timedelta(days=31)
    db.flush()
    delete_record(db, MID, INCIDENT, record, writer)
    assert get_record(db, ws, MID, INCIDENT, record.id) is None


# --------------------------------------------------------------------------- record fields


def test_a_record_field_names_an_existing_record_of_its_type_here(db, person):
    writer, _ = person
    incident = _incident(db, writer)
    other_note = create_record(db, MID, DECLARED, NOTE, {"incident": str(incident.id), "text": "First.",
                                                         "at": "2026-12-03T09:00:00Z"}, writer)
    elsewhere, _ = r.writer(db)
    theirs = _incident(db, elsewhere)
    other_module = create_record(db, "acme.other", DECLARED, INCIDENT, r.incident(), writer)
    for target in (uuid.uuid4(), other_note.id, theirs.id, other_module.id):
        with pytest.raises(RecordRefused) as refused:
            create_record(db, MID, DECLARED, NOTE, {"incident": str(target), "text": "x", "at": "2026-12-03T09:00Z"},
                          writer)
        assert refused.value.code == "data" and 'The field "incident" names no Incident record' in refused.value.message


def test_a_record_whose_linked_record_was_deleted_can_still_be_changed_but_not_relinked_to_nothing(db, person):
    writer, ws = person
    incident = _incident(db, writer)
    note = create_record(db, MID, DECLARED, NOTE, {"incident": str(incident.id), "text": "Seen.",
                                                   "at": "2026-12-03T09:00:00Z"}, writer)
    incident_id = str(incident.id)
    incident.created_at = incident.created_at - timedelta(days=31)
    db.flush()
    delete_record(db, MID, INCIDENT, incident, writer)

    change_record(db, MID, DECLARED, NOTE, note, {"text": "Checked again."}, writer)
    assert note.data["text"] == "Checked again." and note.data["incident"] == incident_id

    with pytest.raises(RecordRefused) as refused:
        change_record(db, MID, DECLARED, NOTE, note, {"incident": str(uuid.uuid4())}, writer)
    assert refused.value.code == "data" and 'The field "incident" names no Incident record' in refused.value.message


# --------------------------------------------------------------------------- lists


@pytest.fixture
def readings(db, person):
    """Seven readings in one workspace: values chosen so text order and number order differ, a tie, and gaps."""
    writer, ws = person
    about = _incident(db, writer)
    rows = [
        {"label": "delta", "amount": 10, "ok": True, "on": "2026-01-05", "at": "2026-12-03T10:00:00+02:00",
         "kind": "a", "about": str(about.id)},
        {"label": "alpha", "amount": 9, "ok": False, "on": "2026-03-01", "at": "2026-12-03T09:00:00+00:00",
         "kind": "b"},
        {"label": "charlie", "amount": 100, "ok": True, "on": "2025-12-31", "at": "2026-12-03T07:30:00Z", "kind": "a",
         "about": str(about.id)},
        {"label": "bravo", "amount": 2.5, "on": "2026-03-01", "kind": "c"},
        {"label": "echo", "amount": -1, "ok": False, "at": "2026-12-02T23:59:59-05:00", "kind": "b"},
        {"label": "alpha", "amount": 10, "ok": True, "on": "2026-07-04", "kind": "a"},
        {"label": "foxtrot"},
    ]
    made = [create_record(db, MID, DECLARED, READING, row, writer) for row in rows]
    return ws, made, about


def _all(db, ws, params) -> list:
    """Every page of the list, ``limit`` 2 at a time, to the end."""
    seen, cursor = [], None
    while True:
        query = parse_query(READING, {**params, "limit": "2", **({"cursor": cursor} if cursor else {})})
        page = list_records(db, ws, MID, READING, query)
        assert len(page.records) <= 2
        seen.extend(page.records)
        cursor = page.next_cursor
        if cursor is None:
            return seen


def _expected(made, field, descending) -> list:
    def value(record):
        if field == "created_at":
            return record.created_at
        return record.data.get(field)

    present = sorted((rec for rec in made if value(rec) is not None), key=lambda rec: (value(rec), rec.id),
                     reverse=descending)
    missing = sorted((rec for rec in made if value(rec) is None), key=lambda rec: rec.id, reverse=descending)
    return [rec.id for rec in present + missing]


@pytest.mark.parametrize("sort", ["label", "amount", "on", "at", "created_at"])
@pytest.mark.parametrize("order", ["asc", "desc"])
def test_each_sort_pages_to_the_end_in_order_with_no_record_twice_or_missed(db, readings, sort, order):
    ws, made, _ = readings
    found = [record.id for record in _all(db, ws, {"sort": sort, "order": order})]
    assert len(found) == len(set(found)) == len(made)
    assert found == _expected(made, sort, order == "desc")


def test_a_datetime_sorts_by_its_moment_and_a_number_as_a_number(db, readings):
    ws, made, _ = readings
    by_time = [record.data["label"] for record in _all(db, ws, {"sort": "at", "order": "asc"})][:4]
    assert by_time == ["echo", "charlie", "delta", "alpha"]  # 04:59Z, 07:30Z, 08:00Z, 09:00Z
    by_amount = [record.data.get("amount") for record in _all(db, ws, {"sort": "amount", "order": "asc"})]
    assert by_amount == [-1, 2.5, 9, 10, 10, 100, None]


@pytest.mark.parametrize("order, bound", [("desc", "created_at <="), ("asc", "created_at >=")])
def test_a_later_page_by_time_starts_at_the_cursor_on_the_index(db, readings, order, bound):
    """The records before the cursor are never read again: the order is the index's own, and the page has a range
    on it."""
    ws, _, _ = readings
    params = {"order": order, "limit": "2"}
    first = list_records(db, ws, MID, READING, parse_query(READING, params))
    connection, ran = db.connection(), []

    def note(_conn, _cursor, statement, *_rest):
        ran.append(" ".join(statement.split()))

    event.listen(connection, "before_cursor_execute", note)
    try:
        list_records(db, ws, MID, READING, parse_query(READING, {**params, "cursor": first.next_cursor}))
    finally:
        event.remove(connection, "before_cursor_execute", note)
    (page,) = [statement for statement in ran if "FROM module_records" in statement]
    assert "CASE" not in page and "IS NULL" not in page
    assert f"module_records.{bound}" in page


def test_the_default_is_newest_first_twenty_five_at_a_time(db, readings):
    ws, made, _ = readings
    query = parse_query(READING, {})
    assert (query.sort, query.descending, query.limit, query.cursor, dict(query.where)) == (
        "created_at", True, 25, None, {})
    page = list_records(db, ws, MID, READING, query)
    assert [record.id for record in page.records] == _expected(made, "created_at", True)
    assert page.next_cursor is None


@pytest.mark.parametrize("where, labels", [
    ({"where.kind": "a"}, {"delta", "charlie", "alpha"}),
    ({"where.ok": "false"}, {"alpha", "echo"}),
    ({"where.ok": "true", "where.kind": "a"}, {"delta", "charlie", "alpha"}),
    ({"where.label": "alpha"}, {"alpha"}),
    ({"where.kind": "c", "where.ok": "true"}, set()),
])
def test_each_filter_kind_narrows_the_list_and_the_count(db, readings, where, labels):
    ws, made, _ = readings
    found = _all(db, ws, where)
    assert {record.data["label"] for record in found} == labels
    expected = sum(1 for record in made if all(_matches(record, name[6:], value) for name, value in where.items()))
    assert len(found) == expected
    assert count_records(db, ws, MID, READING, parse_where(READING, {k[6:]: v for k, v in where.items()})) == expected


def _matches(record, field, value) -> bool:
    stored = record.data.get(field)
    return stored == {"true": True, "false": False}.get(value, value)


def test_a_record_filter_finds_the_records_that_point_at_one(db, readings):
    ws, _, about = readings
    found = _all(db, ws, {"where.about": str(about.id).upper()})
    assert {record.data["label"] for record in found} == {"delta", "charlie"}
    assert count_records(db, ws, MID, READING, parse_where(READING, {"about": str(about.id)})) == 2


def test_another_workspace_sees_nothing(db, readings):
    ws, made, _ = readings
    _, other = r.writer(db)
    assert list_records(db, other, MID, READING, parse_query(READING, {})).records == ()
    assert count_records(db, other, MID, READING, {}) == 0
    assert get_record(db, other, MID, READING, made[0].id) is None
    assert get_record(db, ws, MID, INCIDENT, made[0].id) is None  # not of that type
    assert get_record(db, ws, "acme.other", READING, made[0].id) is None
    assert get_record(db, ws, MID, READING, "not-an-id") is None
    assert count_records(db, ws, MID, READING, {}) == len(made)


@pytest.mark.parametrize("params, says", [
    ({"limit": "0"}, "limit is a whole number from 1 to 100"),
    ({"limit": "101"}, "limit is a whole number from 1 to 100"),
    ({"limit": "ten"}, "limit is a whole number from 1 to 100"),
    ({"sort": "kind"}, 'sort "kind" is not a field'),
    ({"sort": "nothing"}, 'sort "nothing" is not a field'),
    ({"order": "up"}, 'order "up" is not an order'),
    ({"where.body": "x"}, "where.\"body\" is not a filter"),
    ({"where.amount": "10"}, "where.\"amount\" is not a filter"),
    ({"where.kind": "d"}, 'The filter on "kind" must be one of: a, b, c'),
    ({"where.ok": "yes"}, 'The filter on "ok" must be true or false'),
    ({"where.about": "nobody"}, 'The filter on "about" must be the id of a record'),
])
def test_a_query_off_its_rules_is_refused_naming_what_is_wrong(params, says):
    with pytest.raises(RecordRefused) as refused:
        parse_query(READING, params)
    assert refused.value.code == "data" and says in refused.value.message, refused.value.message


def test_nobody_filters_counts_or_sorts_on_a_sensitive_field():
    says = 'You cannot filter or sort on "Reporter": it is a sensitive field.'
    for call in (lambda: parse_query(INCIDENT, {"where.reporter": "Ana"}),
                 lambda: parse_where(INCIDENT, {"reporter": "Ana"}),
                 lambda: parse_query(INCIDENT, {"sort": "reporter"})):
        with pytest.raises(RecordRefused) as refused:
            call()
        assert (refused.value.code, refused.value.message) == ("data", says)
    assert dict(parse_where(INCIDENT, {"summary": "Disk full"})) == {"summary": "Disk full"}
    assert parse_query(INCIDENT, {"sort": "summary"}).sort == "summary"


@pytest.mark.parametrize("cursor", ["garbage", "e30=", "eyJzIjoiYW1vdW50In0="])
def test_a_cursor_this_list_did_not_give_is_refused(db, readings, cursor):
    ws, _, _ = readings
    with pytest.raises(RecordRefused) as refused:
        list_records(db, ws, MID, READING, parse_query(READING, {"cursor": cursor}))
    assert refused.value.code == "data" and "cursor" in refused.value.message


@pytest.mark.parametrize("key", ["1E+999999", "-1E+999999", "1E-999999", "1" * 200_000])
def test_a_number_cursor_postgres_could_not_hold_is_refused_before_the_query(db, readings, key):
    ws, _, _ = readings
    body = {"s": "amount", "o": "desc", "k": key, "i": str(uuid.uuid4())}
    cursor = base64.urlsafe_b64encode(json.dumps(body).encode("ascii")).decode("ascii")
    with pytest.raises(RecordRefused) as refused:
        list_records(db, ws, MID, READING, parse_query(READING, {"sort": "amount", "cursor": cursor}))
    assert refused.value.code == "data" and "cursor" in refused.value.message


def test_a_cursor_of_another_sort_is_refused(db, readings):
    ws, _, _ = readings
    page = list_records(db, ws, MID, READING, parse_query(READING, {"limit": "1", "sort": "label"}))
    with pytest.raises(RecordRefused):
        list_records(db, ws, MID, READING, parse_query(READING, {"cursor": page.next_cursor, "sort": "amount"}))


# --------------------------------------------------------------------------- upgrades


def test_an_upgrade_that_drops_a_field_keeps_the_value_and_stops_serving_it(db, person):
    writer, ws = person
    record = _incident(db, writer)
    upgraded = r.declared({r.RECORDS_FILE: _without_opened_on()}).type("incident")

    answer = served(record, upgraded, with_sensitive=True)
    assert "opened_on" not in answer["data"] and answer["data"]["summary"] == "Disk full on the build host"
    change_record(db, MID, DECLARED, upgraded, record, {"status": "closed"}, writer)
    db.expire_all()
    assert get_record(db, ws, MID, upgraded, record.id).data["opened_on"] == "2026-12-01"  # kept, never rewritten


def test_a_value_that_no_longer_fits_is_not_served(db, person):
    record = _incident(db, person[0])
    record.data = {**record.data, "severity": "urgent"}
    assert "severity" not in served(record, INCIDENT, with_sensitive=True)["data"]


def _without_opened_on() -> dict:
    document = json.loads(json.dumps(r.EXAMPLE))
    document["types"][0]["fields"] = [f for f in document["types"][0]["fields"] if f["name"] != "opened_on"]
    return document


def test_a_type_is_viewed_with_its_fields():
    view = type_view(INCIDENT)
    assert {key: view[key] for key in ("name", "label", "title", "evidence")} == {
        "name": "incident", "label": "Incident", "title": "summary", "evidence": False}
    assert view["fields"][1] == {"name": "severity", "label": "Severity", "type": "choice", "required": True,
                                 "sensitive": False, "choices": ["low", "medium", "high"], "of": None,
                                 "written_by": None}
    assert store.served is served
