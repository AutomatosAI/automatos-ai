"""PRD-288 Wave 3 (§11.3, D37, D39): exporting a module's records, deleting them after, and the daily removal.

* An export serves every record of the module in the workspace, sensitive values included, grouped by type, in a
  fixed order, a page at a time to the end with no record twice or missed. The last page stamps
  ``workspace_modules.records_exported_at`` (making the row, switched off, when the workspace has none). A type the
  package no longer declares is served with its data as stored.
* Deleting everything is refused before an export and when a record changed after it; after one it deletes the
  records and keeps those a type's ``keep_days`` still holds, with one audit row of counts. With no declarations
  (a removed package) it works from the records alone.
* The daily job removes, in each workspace, the records older than their type's ``remove_after_days``, and leaves
  one audit row per workspace, module and type with how many; it is registered and scheduled with the platform's
  daily jobs.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from core.models.module_host import ModuleRecord, WorkspaceModule
from core.workspaces.audit import AuditLog
from services import memory_jobs
from services.module_host.records import clock, export
from services.module_host.records import declared as declared_module
from services.module_host.records.declared import EMPTY
from services.module_host.records.export import delete_all, export_page, exported_at
from services.module_host.records.retention import remove_expired_records
from services.module_host.records.store import RecordRefused, change_record, create_record
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records as r

DECLARED = r.declared({r.RECORDS_FILE: r.EXAMPLE})
INCIDENT, NOTE = DECLARED.type("incident"), DECLARED.type("note")
MID = "acme.records"


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def person(db):
    return r.writer(db)


def _made(db, writer, days_ago=0, module_id=MID):
    """An incident and a note on it, both made ``days_ago``."""
    incident = create_record(db, module_id, DECLARED, INCIDENT, r.incident(), writer)
    note = create_record(db, module_id, DECLARED, NOTE, {"incident": str(incident.id), "text": "Seen.",
                                                         "at": "2026-12-03T09:00:00Z"}, writer)
    for record in (incident, note):
        record.created_at = record.created_at - timedelta(days=days_ago)
        record.updated_at = record.created_at
    db.flush()
    return incident, note


def _summaries(db, ws, done) -> list:
    return db.query(AuditLog).filter(AuditLog.workspace_id == ws, AuditLog.action == f"module_record:{done}").all()


# --------------------------------------------------------------------------- export


def test_one_page_holds_every_record_sensitive_values_included_and_stamps_the_export(db, person):
    writer, ws = person
    incident, note = _made(db, writer)
    assert exported_at(db, ws, MID) is None

    answer = export_page(db, ws, MID, "0.1.0", DECLARED, None, writer)

    assert (answer["module"], answer["version"], answer["next_cursor"]) == (MID, "0.1.0", None)
    assert [t["name"] for t in answer["types"]] == ["incident", "note"]
    assert [rec["id"] for rec in answer["records"]["incident"]] == [str(incident.id)]
    assert answer["records"]["incident"][0]["data"]["reporter"] == "Ana Example"
    assert [rec["id"] for rec in answer["records"]["note"]] == [str(note.id)]
    row = db.query(WorkspaceModule).filter_by(workspace_id=ws, module_id=MID).one()
    assert row.is_on is False and row.records_exported_at == datetime.fromisoformat(answer["exported_at"])
    assert exported_at(db, ws, MID) == row.records_exported_at
    (audit,) = _summaries(db, ws, "exported")
    assert audit.resource_id == MID and "Ana Example" not in json.dumps(audit.details)
    json.dumps(answer)  # the answer is plain JSON


def test_the_export_pages_to_the_end_in_a_fixed_order_and_stamps_only_at_the_end(db, person, monkeypatch):
    writer, ws = person
    made = [record for _ in range(3) for record in _made(db, writer)]
    monkeypatch.setattr(export, "EXPORT_PAGE_SIZE", 2)
    seen, cursor, pages = [], None, 0
    while True:
        answer = export_page(db, ws, MID, "0.1.0", DECLARED, cursor, writer)
        pages += 1
        seen.extend(rec["id"] for records in answer["records"].values() for rec in records)
        cursor = answer["next_cursor"]
        if cursor is None:
            break
        assert exported_at(db, ws, MID) is None
    expected = sorted(made, key=lambda rec: (rec.type, rec.created_at, rec.id))
    assert pages == 3 and seen == [str(rec.id) for rec in expected]
    assert exported_at(db, ws, MID) is not None


def test_a_cursor_the_export_did_not_give_is_refused(db, person):
    writer, ws = person
    with pytest.raises(RecordRefused) as refused:
        export_page(db, ws, MID, "0.1.0", DECLARED, "garbage", writer)
    assert refused.value.code == "data"


def test_a_type_the_package_no_longer_declares_is_exported_as_stored(db, person):
    writer, ws = person
    incident, _ = _made(db, writer)
    answer = export_page(db, ws, MID, "0.1.0", EMPTY, None, writer)
    assert {t["name"] for t in answer["types"]} == {"incident", "note"}
    assert answer["records"]["incident"][0]["data"] == incident.data


def test_another_workspaces_records_are_not_exported(db, person):
    writer, ws = person
    other, _ = r.writer(db)
    _made(db, other)
    assert export_page(db, ws, MID, "0.1.0", DECLARED, None, writer)["records"] == {}


# --------------------------------------------------------------------------- deleting everything


def test_deleting_everything_is_refused_before_an_export(db, person):
    writer, ws = person
    _made(db, writer)
    with pytest.raises(RecordRefused) as refused:
        delete_all(db, ws, MID, DECLARED, writer)
    assert refused.value.code == "export" and "Export" in refused.value.message


def test_deleting_everything_is_refused_when_a_record_changed_after_the_export(db, person):
    writer, ws = person
    incident, _ = _made(db, writer, days_ago=40)
    export_page(db, ws, MID, "0.1.0", DECLARED, None, writer)
    change_record(db, MID, DECLARED, INCIDENT, incident, {"status": "closed"}, writer)
    with pytest.raises(RecordRefused) as refused:
        delete_all(db, ws, MID, DECLARED, writer)
    assert refused.value.code == "export" and "changed after" in refused.value.message


def test_after_an_export_everything_goes_but_what_keep_days_still_holds(db, person):
    writer, ws = person
    _made(db, writer, days_ago=40)
    young_incident, _ = _made(db, writer)
    export_page(db, ws, MID, "0.1.0", DECLARED, None, writer)

    assert delete_all(db, ws, MID, DECLARED, writer) == {"deleted": 3, "kept": 1}

    left = db.query(ModuleRecord.id).filter(ModuleRecord.workspace_id == ws, ModuleRecord.module_id == MID).all()
    assert [row.id for row in left] == [young_incident.id]
    (audit,) = _summaries(db, ws, "deleted_all")
    assert (audit.details["deleted"], audit.details["kept"], audit.actor_type) == (3, 1, "user")


def test_with_no_declarations_left_everything_exported_goes(db, person):
    writer, ws = person
    _made(db, writer)
    export_page(db, ws, MID, "0.1.0", EMPTY, None, writer)
    assert delete_all(db, ws, MID, EMPTY, writer) == {"deleted": 2, "kept": 0}


def test_a_module_with_no_records_deletes_nothing(db, person):
    writer, ws = person
    assert delete_all(db, ws, MID, DECLARED, writer) == {"deleted": 0, "kept": 0}


# --------------------------------------------------------------------------- the daily removal


@pytest.fixture
def fresh_cache():
    declared_module.clear_cache()
    yield
    declared_module.clear_cache()


def test_the_daily_job_removes_what_is_past_remove_after_days(db, person, fresh_cache):
    writer, ws = person
    package = r.stored_package(db, {r.RECORDS_FILE: r.EXAMPLE})
    mid = package.module_id
    old, _ = _made(db, writer, days_ago=731, module_id=mid)
    young, _ = _made(db, writer, days_ago=10, module_id=mid)
    other_writer, other = r.writer(db)
    theirs, _ = _made(db, other_writer, days_ago=800, module_id=mid)
    old_id, young_id, theirs_id = old.id, young.id, theirs.id  # read before the job's commits expire them
    db.commit()

    result = remove_expired_records(db, now=clock.now())

    assert result["removed"] >= 2
    remaining = {row.id for row in db.query(ModuleRecord.id).filter(ModuleRecord.module_id == mid).all()}
    assert old_id not in remaining and theirs_id not in remaining and young_id in remaining
    assert len(remaining) == 4  # the young incident and the three notes: a note has no remove_after_days
    for workspace_id in (ws, other):
        (audit,) = [row for row in _summaries(db, workspace_id, "removed_by_age") if row.resource_id == mid]
        assert (audit.actor_type, audit.user_id) == ("system", None)
        assert audit.details == {"module": mid, "done": "removed_by_age", "type": "incident", "removed": 1,
                                 "remove_after_days": 730}


def test_the_daily_job_is_registered_and_scheduled_on_its_setting():
    assert ("module_record_retention", "module_records.retention", "_run_module_record_retention", None) in (
        memory_jobs._JOBS)
    default = memory_jobs._trigger("module_records.retention", SimpleNamespace())
    assert int(default.interval.total_seconds()) == 86400
    set_ = memory_jobs._trigger("module_records.retention",
                                SimpleNamespace(MODULE_RECORD_RETENTION_INTERVAL_SECONDS=3600))
    assert int(set_.interval.total_seconds()) == 3600


def test_the_daily_job_runs_off_the_workers_loop_and_raises_a_failure(monkeypatch):
    ran = []
    monkeypatch.setattr(memory_jobs, "_on_own_session", lambda fn: fn(object()))
    monkeypatch.setattr("services.module_host.records.retention.remove_expired_records",
                        lambda db: ran.append(db) or {"removed": 0, "groups": 0})
    asyncio.run(memory_jobs.MemoryJobScheduler()._run_module_record_retention())
    assert len(ran) == 1

    def broken(db):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr("services.module_host.records.retention.remove_expired_records", broken)
    with pytest.raises(RuntimeError, match="store unavailable"):
        asyncio.run(memory_jobs.MemoryJobScheduler()._run_module_record_retention())
