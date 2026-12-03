"""PRD-288 Wave 3 (§11.2): a record's data, checked against its type on every write. Pure: no database.

* Each field type takes its good values (a ``datetime`` stored in UTC in one fixed form, a ``record`` id in its
  canonical form) and refuses its bad ones with ``RecordRefused("data")`` naming the field.
* A required field must be there (null counts as absent); a field the type lacks is refused; the data is at most
  ``MODULE_RECORD_MAX_BYTES`` as JSON.
* A change is the fields to change, a null removing an optional field, and the whole record is checked again;
  what the stored data holds that the type no longer declares is kept as it is. ``changed_fields`` names the
  fields whose value differs.
* A stored value that no longer fits its field is not one a read serves (``fits``).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest

from config import config
from services.module_host.records.fields import fits, utc_text
from services.module_host.records.refusals import RecordRefused
from services.module_host.records.rules import changed_data, changed_fields, data_size, new_data
from tests import helpers_prd288_w3_records as r

DECLARED = r.declared({r.RECORDS_FILE: r.RICH})
INCIDENT = DECLARED.type("incident")
READING = DECLARED.type("reading")
LINK = str(uuid.uuid4())


def _refused(record_type, data) -> RecordRefused:
    with pytest.raises(RecordRefused) as refused:
        new_data(record_type, data)
    assert refused.value.code == "data" and refused.value.message.endswith(".")
    return refused.value


@pytest.mark.parametrize("field, value, stored", [
    ("body", "x" * 20_000, "x" * 20_000),
    ("amount", 10, 10),
    ("amount", -2.5, -2.5),
    ("amount", 0, 0),
    ("ok", True, True),
    ("ok", False, False),
    ("on", "2024-02-29", "2024-02-29"),
    ("at", "2026-12-03T10:00:00+02:00", "2026-12-03T08:00:00.000000Z"),
    ("at", "2026-12-03T08:00:00.123456Z", "2026-12-03T08:00:00.123456Z"),
    ("at", "2026-12-03T08:00:00-05:30", "2026-12-03T13:30:00.000000Z"),
    ("kind", "b", "b"),
    ("about", LINK.upper(), LINK),
])
def test_each_field_type_takes_its_values_in_their_stored_form(field, value, stored):
    assert new_data(READING, {"label": "x" * 500, field: value}) == {"label": "x" * 500, field: stored}


@pytest.mark.parametrize("field, value, says", [
    ("label", "x" * 501, "text of at most 500 characters"),
    ("label", 5, "text of at most 500 characters"),
    ("label", "a\x00b", "text of at most 500 characters"),
    ("body", "x" * 20_001, "text of at most 20,000 characters"),
    ("amount", True, "must be a number"),
    ("amount", "10", "must be a number"),
    ("amount", float("nan"), "must be a number"),
    ("amount", float("inf"), "must be a number"),
    ("ok", "true", "must be true or false"),
    ("ok", 1, "must be true or false"),
    ("on", "2026-02-30", "YYYY-MM-DD"),
    ("on", "2026-1-01", "YYYY-MM-DD"),
    ("on", "20261201", "YYYY-MM-DD"),
    ("on", "2026-12-01T00:00:00Z", "YYYY-MM-DD"),
    ("at", "2026-12-03T10:00:00", "ISO 8601 with its offset"),
    ("at", "2026-12-03", "ISO 8601 with its offset"),
    ("at", "yesterday", "ISO 8601 with its offset"),
    ("at", "0001-01-01T00:00:00+01:00", "ISO 8601 with its offset"),
    ("kind", "d", "must be one of: a, b, c"),
    ("kind", ["a"], "must be one of: a, b, c"),
    ("about", "incident-1", "must be the id of a record"),
    ("about", 7, "must be the id of a record"),
])
def test_each_field_type_refuses_what_it_does_not_take_naming_the_field(field, value, says):
    refused = _refused(READING, {"label": "a", field: value})
    assert refused.message.startswith(f'The field "{field}" ') and says in refused.message, refused.message


def test_a_required_field_must_be_there_and_null_counts_as_absent():
    assert '"severity" is required' in _refused(INCIDENT, r.incident(severity=None)).message
    data = r.incident()
    del data["status"]
    assert '"status" is required' in _refused(INCIDENT, data).message


def test_an_optional_field_left_out_or_null_is_not_stored():
    assert new_data(INCIDENT, r.incident(reporter=None, opened_on=None)) == {
        "summary": "Disk full on the build host", "severity": "high", "status": "open"}


def test_a_field_the_type_lacks_is_refused():
    assert 'The field "colour" is not a field of "Incident".' == _refused(INCIDENT, r.incident(colour="red")).message


@pytest.mark.parametrize("data", [None, [], "summary"])
def test_data_that_is_not_an_object_is_refused(data):
    assert "JSON object" in _refused(INCIDENT, data).message


def test_the_data_is_at_most_the_settings_bytes(monkeypatch):
    data = new_data(INCIDENT, r.incident())
    monkeypatch.setattr(config, "MODULE_RECORD_MAX_BYTES", data_size(data))
    assert new_data(INCIDENT, r.incident()) == data
    monkeypatch.setattr(config, "MODULE_RECORD_MAX_BYTES", data_size(data) - 1)
    assert "MODULE_RECORD_MAX_BYTES" in _refused(INCIDENT, r.incident()).message


def test_the_size_cap_defaults_to_64_kib():
    assert config.MODULE_RECORD_MAX_BYTES == 64 * 1024


# --------------------------------------------------------------------------- changes


def test_a_change_sets_fields_and_a_null_removes_an_optional_one():
    stored = new_data(INCIDENT, r.incident())
    after = changed_data(INCIDENT, stored, {"status": "closed", "reporter": None})
    assert after == {"summary": "Disk full on the build host", "severity": "high", "status": "closed",
                     "opened_on": "2026-12-01"}
    assert stored["status"] == "open" and "reporter" in stored  # the stored data is not touched
    assert changed_fields(stored, after) == ("reporter", "status")


def test_a_change_is_checked_whole():
    stored = new_data(INCIDENT, r.incident())
    for changes, says in (({"summary": None}, '"summary" is required'), ({"colour": "red"}, '"colour" is not'),
                          ({"severity": "urgent"}, '"severity" must be one of')):
        with pytest.raises(RecordRefused, match=says):
            changed_data(INCIDENT, stored, changes)


def test_a_change_keeps_what_the_type_no_longer_declares_and_checks_what_it_does():
    stored = {**new_data(INCIDENT, r.incident()), "legacy": "kept as it is"}
    assert changed_data(INCIDENT, stored, {"status": "closed"})["legacy"] == "kept as it is"
    stale = {**stored, "severity": "urgent"}  # a choice an upgrade removed
    with pytest.raises(RecordRefused, match='"severity" must be one of'):
        changed_data(INCIDENT, stale, {"status": "closed"})
    assert changed_data(INCIDENT, stale, {"severity": "low"})["severity"] == "low"


def test_a_stored_value_that_no_longer_fits_is_not_served():
    severity, at = INCIDENT.field("severity"), READING.field("at")
    assert fits(severity, "high") and not fits(severity, "urgent") and not fits(severity, None)
    assert fits(at, utc_text(datetime(2026, 12, 3, tzinfo=timezone.utc))) and not fits(at, "2026-12-03T08:00:00")
