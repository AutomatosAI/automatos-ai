"""PRD-288 Wave 3 (§11.1, D34, D35, D37, D38): a module's record types, read from its records files.

* §11.1's example reads whole: both types, every field, the default keys, the days, the action and what it sets.
* Each rule refuses with ``ManifestRefused("records")``, naming the file and the name that broke it: a file that
  is no JSON, the wrong format, a key the format lacks at any depth, a name off its grammar, a type or an action
  named twice across files, a field twice in its type, a title that is no text field, a field type core lacks,
  choices and ``of`` where they do not belong, an ``of`` naming no type, a key the manifest does not list (also
  a default one), days out of range or removing before keeping, too many types, and each action rule.
* A field never takes a name a record keeps for itself (id, type, created_at, updated_at). A file may declare no
  type yet; its format is required.
* A module with no records part declares nothing. ``declared_for`` reads a stored package once per manifest,
  declares nothing until every file is stored, and nothing (logged) for a stored package whose records file
  does not read.
"""
from __future__ import annotations

import copy
import json
import logging

import pytest

from core.models.module_host import ModulePackage
from services.module_host.errors import MANIFEST_REFUSAL_CODES, ManifestRefused
from services.module_host.manifest import parse_manifest
from services.module_host.records import declared as declared_module
from services.module_host.records.declared import EMPTY, RECORDS_FORMAT, declared_for, declared_of
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records as r

FILE = r.RECORDS_FILE


@pytest.fixture(autouse=True)
def fresh_cache():
    declared_module.clear_cache()
    yield
    declared_module.clear_cache()


def _refused(docs, **extra) -> ManifestRefused:
    with pytest.raises(ManifestRefused) as refused:
        r.declared(docs, **extra)
    assert refused.value.code == "records" and "records" in MANIFEST_REFUSAL_CODES
    assert refused.value.message.endswith(".")
    return refused.value


def _changed(change) -> dict:
    document = copy.deepcopy(r.EXAMPLE)
    change(document)
    return document


# --------------------------------------------------------------------------- the example


def test_the_example_reads_whole():
    declared = r.declared()

    incident, note = declared.types
    assert (incident.name, incident.label, incident.title, incident.evidence) == ("incident", "Incident", "summary",
                                                                                   False)
    assert (incident.read_key, incident.change_key, incident.keep_days, incident.remove_after_days) == (
        "read", "manage", 30, 730)
    assert [field.name for field in incident.fields] == ["summary", "severity", "status", "opened_on", "reporter"]
    severity = incident.field("severity")
    assert (severity.type, severity.required, severity.choices, severity.of) == ("choice", True,
                                                                                ("low", "medium", "high"), None)
    reporter = incident.field("reporter")
    assert (reporter.sensitive, reporter.required, reporter.choices) == (True, False, ())
    assert incident.field("nothing") is None
    assert (note.read_key, note.change_key, note.keep_days, note.remove_after_days) == ("read", "manage", None, None)
    link = note.field("incident")
    assert (link.type, link.of, link.required) == ("record", "incident", True)
    (close,) = declared.actions
    assert (close.name, close.label, close.type, dict(close.set), close.key, close.confirm) == (
        "close", "Close", "incident", {"status": "closed"}, "manage", "Close this incident?")
    assert declared.type("note") is note and declared.action("close") is close and declared.type("x") is None


def test_a_field_with_no_label_shows_its_name_and_types_across_files_read_in_order():
    declared = r.declared({"a.json": r.EXAMPLE, "b.json": {"format": RECORDS_FORMAT, "types": [r.READING]}})
    assert [record_type.name for record_type in declared.types] == ["incident", "note", "reading"]
    assert declared.type("reading").field("amount").label == "amount"


def test_a_record_field_may_point_at_a_type_of_a_later_file():
    first = {"format": RECORDS_FORMAT, "types": [r.EXAMPLE["types"][1]]}
    second = {"format": RECORDS_FORMAT, "types": [r.EXAMPLE["types"][0]]}
    assert [t.name for t in r.declared({"a.json": first, "b.json": second}).types] == ["note", "incident"]


def test_a_module_with_no_records_part_declares_nothing():
    raw = h.manifest(h.module_id(), parts=[h.service_part()])
    assert declared_of(parse_manifest(raw), {}) is EMPTY


def test_a_datetime_an_action_sets_is_kept_in_utc():
    document = {"format": RECORDS_FORMAT, "types": [r.READING, r.EXAMPLE["types"][0]], "actions": [
        {"name": "stamp", "label": "Stamp", "type": "reading", "set": {"at": "2026-12-03T10:00:00+02:00", "on": None}}]}
    assert dict(r.declared({FILE: document}).action("stamp").set) == {"at": "2026-12-03T08:00:00.000000Z", "on": None}


# --------------------------------------------------------------------------- refusals


def test_a_file_that_is_not_json_is_refused():
    assert FILE in _refused({FILE: "{not json"}).message


def test_a_file_nested_too_deeply_to_read_is_refused_as_not_json():
    refused = _refused({FILE: "[" * 100_000})
    assert FILE in refused.message and "is not a JSON document" in refused.message


@pytest.mark.parametrize("change", [
    lambda d: d.update(format="automatos-records/v2"),
    lambda d: d.update(extra=True),
    lambda d: d["types"][0]["fields"][0].update(color="red"),
    lambda d: d["types"][0].update(keep_days=0),
    lambda d: d["types"][0].update(keep_days=36_501),
    lambda d: d["types"][0].update(keep_days=1.5),
    lambda d: d["types"][0].update(label=""),
    lambda d: d["types"][0].update(label="x" * 61),
    lambda d: d["types"][0].update(fields=[]),
    lambda d: d["types"][0]["fields"][1].update(choices=["x" * 61]),
    lambda d: d["actions"][0].update(run="agent"),
    lambda d: d.pop("types"),
    lambda d: d.pop("format"),
], ids=["format", "top-key", "deep-key", "keep-0", "keep-too-long", "keep-fraction", "label-empty", "label-long",
        "no-fields", "choice-long", "action-key", "no-types", "no-format"])
def test_a_shape_off_the_format_is_refused_naming_the_file(change):
    refused = _refused({FILE: _changed(change)})
    assert f'The records file "{FILE}" is off the format {RECORDS_FORMAT}' in refused.message


@pytest.mark.parametrize("change, named", [
    (lambda d: d["types"][0].update(name="Incident"), '"Incident"'),
    (lambda d: d["types"][0]["fields"][0].update(name="1summary"), '"1summary"'),
    (lambda d: d["actions"][0].update(name="close-now"), '"close-now"'),
    (lambda d: d["types"][1].update(name="incident"), "record type \"incident\" a second time"),
    (lambda d: d["types"][0]["fields"].append({"name": "status", "type": "text"}), '"status" a second time'),
    (lambda d: d["actions"].append(dict(d["actions"][0])), 'action "close" a second time'),
    (lambda d: d["types"][0].update(title="severity"), 'the title "severity"'),
    (lambda d: d["types"][0].update(title="nothing"), 'the title "nothing"'),
    (lambda d: d["types"][0]["fields"][0].update(type="money"), 'the type "money"'),
    (lambda d: d["types"][0]["fields"][0].update(choices=["a"]), 'field "summary"'),
    (lambda d: d["types"][0]["fields"][1].pop("choices"), 'field "severity"'),
    (lambda d: d["types"][0]["fields"][1].update(choices=["low", "low"]), 'field "severity"'),
    (lambda d: d["types"][0]["fields"][0].update(of="note"), 'field "summary"'),
    (lambda d: d["types"][1]["fields"][0].pop("of"), 'field "incident"'),
    (lambda d: d["types"][1]["fields"][0].update(of="ticket"), 'record type "ticket"'),
    (lambda d: d["types"][0].update(keys={"read": "audit"}), 'key "audit"'),
    (lambda d: d["types"][0].update(remove_after_days=29), "after 29 days but keeps them for 30"),
    (lambda d: d["actions"][0].update(type="ticket"), 'record type "ticket"'),
    (lambda d: d["actions"][0].update(set={}), 'action "close", which sets no field'),
    (lambda d: d["actions"][0].update(set={"state": "closed"}), 'set "state"'),
    (lambda d: d["actions"][0].update(set={"status": "done"}), "must be one of: open, closed"),
    (lambda d: d["actions"][0].update(set={"summary": None}), 'empty the field "summary"'),
    (lambda d: d["actions"][0].update(key="close"), 'key "close"'),
], ids=["type-name", "field-name", "action-name", "type-twice", "field-twice", "action-twice", "title-choice",
        "title-missing", "field-type", "choices-on-text", "choice-no-choices", "choice-twice", "of-on-text",
        "record-no-of", "of-unknown", "key-unlisted", "remove-before-keep", "action-type", "action-sets-nothing",
        "action-field", "action-value", "action-empties-required", "action-key"])
def test_each_rule_refuses_naming_the_file_and_the_name(change, named):
    refused = _refused({FILE: _changed(change)})
    assert f'The records file "{FILE}"' in refused.message and named in refused.message, refused.message


@pytest.mark.parametrize("name", ["id", "type", "created_at", "updated_at"])
def test_a_field_never_takes_a_name_a_record_keeps_for_itself(name):
    document = _changed(lambda d: d["types"][0]["fields"].append({"name": name, "type": "text"}))
    refused = _refused({FILE: document})
    assert f'The records file "{FILE}"' in refused.message and f'"{name}"' in refused.message


def test_a_file_may_declare_no_types_yet_and_no_actions():
    assert r.declared({FILE: {"format": RECORDS_FORMAT, "types": []}}).types == ()


def test_a_type_named_in_two_files_is_refused_naming_the_second():
    other = {"format": RECORDS_FORMAT, "types": [copy.deepcopy(r.EXAMPLE["types"][1])]}
    refused = _refused({FILE: r.EXAMPLE, "more.json": other})
    assert '"more.json"' in refused.message and '"note" a second time' in refused.message


def test_a_default_key_the_manifest_does_not_list_is_refused():
    mid = h.module_id()
    refused = _refused({FILE: r.EXAMPLE}, mid=mid, permissions=[f"{mid}:read"])
    assert f'"{mid}:manage"' in refused.message


def test_more_than_thirty_types_in_a_module_are_refused():
    def kind(index):
        return {"name": f"t{index}", "label": "T", "title": "a", "fields": [{"name": "a", "type": "text"}]}

    first = {"format": RECORDS_FORMAT, "types": [kind(i) for i in range(20)]}
    second = {"format": RECORDS_FORMAT, "types": [kind(i) for i in range(20, 31)]}
    refused = _refused({"a.json": first, "b.json": second})
    assert "31 record types" in refused.message and "at most 30" in refused.message


# --------------------------------------------------------------------------- a stored package


def _package(docs, *, stored=True) -> ModulePackage:
    raw, files = r.module(docs)
    return ModulePackage(module_id=raw["module"]["id"], version=raw["version"], manifest=raw, files=files,
                         all_files_stored=stored)


def test_a_stored_package_is_read_once_per_manifest():
    package = _package({FILE: r.EXAMPLE})
    first = declared_for(package)
    assert [t.name for t in first.types] == ["incident", "note"]
    package.files = {FILE: json.dumps({"format": RECORDS_FORMAT, "types": []})}  # not read again
    assert declared_for(package) is first
    package.manifest = {**package.manifest, "version": "0.2.0"}  # another manifest: read again
    assert declared_for(package).types == ()


def test_a_package_without_every_file_declares_nothing():
    assert declared_for(_package({FILE: r.EXAMPLE}, stored=False)) is EMPTY


def test_a_stored_package_whose_records_do_not_read_declares_nothing_and_says_so(caplog):
    package = _package({FILE: '{"types": []}'})
    with caplog.at_level(logging.WARNING, logger=declared_module.__name__):
        assert declared_for(package) is EMPTY
    assert package.module_id in caplog.text
