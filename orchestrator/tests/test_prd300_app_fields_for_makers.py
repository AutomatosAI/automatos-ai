"""PRD-300 §5.5, §5.6, §5.9 (16 Dec 2026): a connected app's fields are usable, and a field that is not there is said.

* An action's stored schemas, wherever the sync kept them, become its parameters and the paths a shape takes: through
  references and alternatives, out of the provider's envelope, a list inside a row read by its place.
* Every path the listing gives reads a value of an answer of that form.
* A field no row has and the schema does not name fails the run and gives the closest names; a field the schema names
  or does not speak of is a note for whoever tries the feed, and the run stands.
* One of core's own reads that is not run is held against its declared outline.

Every schema and answer here is made up.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from services.dashboards import feed_run
from services.dashboards.feeds import action_fields
from services.dashboards.feeds.action_fields import (
    LIMITS, input_listing, list_paths, output_listing, row_paths, tightened,
)
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.feeds.schema_walk import VARIANTS_MAX, answer_node, declares, variants
from services.dashboards.feeds.unread_said import declared_note, fields_said
from services.dashboards.shapes.apply import written_keys
from services.dashboards.shapes.outline import outline_of, sample_of, to_depth
from services.dashboards.shapes.pointers import MISSING, read_pointer
from services.dashboards.shapes.unread import CELL, DATE, NOT_THERE, NUMBER, unread_fields
from services.dashboards.view_reads import not_run_outcome, records_schema

NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)

# An analytics report's answer as a catalogue describes it: an envelope, references, a list of values inside a row.
REPORT_OUTPUT = {
    "$defs": {
        "Value": {"type": "object", "properties": {"value": {"type": "string"}}},
        "Row": {"type": "object", "properties": {
            "metricValues": {"type": "array", "items": {"$ref": "#/$defs/Value"}},
            "dimensionValues": {"anyOf": [{"type": "array", "items": {"$ref": "#/$defs/Value"}}, {"type": "null"}]}}},
        "Report": {"type": "object", "properties": {
            "rowCount": {"type": ["integer", "null"]}, "kind": {"type": "string"}, "note": {"type": "string"},
            "rows": {"type": "array", "items": {"$ref": "#/$defs/Row"}}}},
    },
    "type": "object",
    "properties": {"data": {"$ref": "#/$defs/Report"}, "successful": {"type": "boolean"}, "error": {"type": "string"}},
}
REPORT_INPUT = {"type": "object", "required": ["property"], "properties": {
    "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 10},
    "metrics": {"type": "array", "items": {"type": "object"}, "description": "What\nto count.",
                "examples": [{"name": "visits"}, {"name": "users"}]},
    "state": {"anyOf": [{"type": "string", "enum": ["open", "closed"]}, {"type": "null"}]},
    "property": {"type": "string", "description": "The site.", "examples": ["sites/1"]},
}}
REPORT = {"rowCount": 2, "note": "", "rows": [
    {"dimensionValues": [{"value": "2026-12-01"}], "metricValues": [{"value": "5"}]},
    {"dimensionValues": [{"value": "2026-12-02"}], "metricValues": [{"value": "7"}]}]}
VISITS = {"kind": "sum", "rows": "/rows", "field": "/metricValues/0/value"}


def _ran(shape, answer=REPORT, schema=REPORT_OUTPUT):
    feed = checked_feed("visits", {"source": {"kind": "tool", "app": "ACME", "action": "ACME_RUN_REPORT"},
                                   "shape": shape})
    return feed_run.shaped_outcome(feed, answer, {}, NOW, time.monotonic(), feed_run.known_keys(schema), schema)


# ── the listing ───────────────────────────────────────────────────────────────


def test_an_answers_schema_is_listed_as_the_paths_a_shape_takes():
    assert output_listing(REPORT_OUTPUT) == {
        "rows": {"/rows": {"/metricValues/0/value": "text", "/dimensionValues/0/value": "text"}},
        "fields": {"/rowCount": "number", "/kind": "text", "/note": "text"}}
    assert list_paths(REPORT_OUTPUT) == ("/rows",)


def test_every_path_listed_reads_the_answer():
    listed = output_listing(REPORT_OUTPUT)
    for rows, fields in listed["rows"].items():
        for row in read_pointer(REPORT, rows):
            assert all(read_pointer(row, path) is not MISSING for path in fields)
    whole = {**REPORT, "kind": "report"}
    assert all(read_pointer(whole, path) is not MISSING for path in listed["fields"])


def test_the_parameters_are_listed_the_required_first_with_what_each_takes():
    listed = input_listing(REPORT_INPUT)
    assert list(listed)[0] == "property"
    assert listed == {
        "property": {"type": "text", "required": True, "what": "The site.", "example": "sites/1"},
        "limit": {"type": "number", "from": 1, "to": 1000, "default": 10},
        "metrics": {"type": "list of object", "what": "What to count.", "example": [{"name": "visits"}]},
        "state": {"type": "text", "allowed": ["open", "closed"]}}


@pytest.mark.parametrize("schema", [None, {}, [], "text", {"type": "object"}, {"$ref": "#/$defs/None"},
                                    {"properties": {"data": {"type": "object"}, "successful": {"type": "boolean"}}}])
def test_a_schema_that_names_nothing_is_listed_as_nothing(schema):
    assert output_listing(schema) == {} and row_paths(schema, "/rows") == ()
    assert input_listing(schema) in ({}, {"data": {"type": "object"}, "successful": {"type": "true or false"}})


def test_a_schema_that_refers_to_itself_ends():
    tree = {"$defs": {"Node": {"type": "object", "properties": {
        "name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
        "parent": {"$ref": "#/$defs/Node"}}}, "Loop": {"$ref": "#/$defs/Loop"}},
        "type": "object", "properties": {"root": {"$ref": "#/$defs/Node"}, "loop": {"$ref": "#/$defs/Loop"}}}
    listed = output_listing(tree)
    assert listed["fields"]["/root/name"] == "text" and "/root/children" in listed["rows"]


def _fans_out(width):
    """Two schemas a few hundred characters long that would open ``width`` to the fifth or sixth power of parts."""
    joined = {f"A{n}": {"allOf": [{"$ref": f"#/$defs/A{n + 1}"}] * width} for n in range(5)}
    inside = {"type": "object", "properties": {f"p{n}": {"$ref": "#/$defs/Wide"} for n in range(width)}}
    return [{"$defs": {**joined, "A5": {"type": "object", "properties": {"x": {"type": "string"}}}},
             "$ref": "#/$defs/A0"},
            {"$defs": {"Wide": inside}, "type": "object", "properties": {"rows": {
                "type": "array", "items": {"$ref": "#/$defs/Wide"}}}}]


@pytest.mark.parametrize("which", [0, 1])
def test_a_schema_that_fans_out_is_read_within_its_bounds(which, monkeypatch):
    opened = []
    real = action_fields.variants
    monkeypatch.setattr(action_fields, "variants", lambda *args: opened.append(1) or real(*args))
    schema = _fans_out(60)[which]
    output_listing(schema), input_listing(schema), list_paths(schema), row_paths(schema, "/rows")
    assert len(opened) < 100_000
    assert len(real(schema, schema)) <= VARIANTS_MAX + 1


@pytest.mark.parametrize("node", [
    {"allOf": [{"$ref": "#/$defs/Base"}], "properties": {"own": {"type": "string"}}},
    {"anyOf": [{"$ref": "#/$defs/Base"}, {"type": "null"}], "properties": {"own": {"type": "string"}}},
    {"$ref": "#/$defs/Base", "properties": {"own": {"type": "string"}}},
    {"allOf": [{"$ref": "#/$defs/Base"}, {"type": "object", "properties": {"own": {"type": "string"}}}]},
])
def test_what_a_part_says_beside_its_references_is_kept(node):
    schema = {"$defs": {"Base": {"type": "object", "properties": {"id": {"type": "string"}}}}, **node}
    assert [declares(schema, schema, path) for path in ("/id", "/own", "/nope")] == [True, True, False]


def test_a_joined_part_that_is_open_leaves_the_whole_open():
    more = {"type": "object", "properties": {"id": {"type": "string"}}, "additionalProperties": True}
    schema = {"allOf": [more, {"type": "object", "properties": {"own": {"type": "string"}}}]}
    assert declares(schema, schema, "/anything") is None
    assert declares({}, {"properties": {}}, "/anything") is None


def _rows_of(*names):
    return {"type": "object", "properties": {"rows": {"type": "array", "items": {
        "type": "object", "required": list(names), "properties": {name: {"type": "string"} for name in names}}}}}


@pytest.mark.parametrize("schema", [
    {"anyOf": [_rows_of("a"), _rows_of("b")]}, {"allOf": [_rows_of("a"), _rows_of("b")]},
])
def test_a_list_described_in_two_forms_has_the_fields_of_both(schema):
    assert [declares(schema, schema, f"/rows/0/{name}") for name in ("a", "b", "c")] == [True, True, False]


def test_a_field_named_only_past_the_bounds_is_never_said_not_to_exist():
    many = {"anyOf": [_rows_of(f"f{n}") for n in range(VARIANTS_MAX + 1)]}
    assert declares(many, many, f"/rows/0/f{VARIANTS_MAX}") is None
    assert len(variants(many, many)) == VARIANTS_MAX + 1


def test_parameters_joined_from_parts_keep_what_is_required():
    part = {"type": "object", "required": ["site"], "properties": {"site": {"type": "string"}}}
    joined = {"allOf": [part, {"type": "object", "properties": {"limit": {"type": "integer"}}}]}
    assert input_listing(joined) == {"site": {"type": "text", "required": True}, "limit": {"type": "number"}}


def test_a_long_example_or_default_is_left_out_whole():
    listed = input_listing({"type": "object", "properties": {"q": {
        "type": "string", "default": "x" * 500, "examples": ["y" * 500], "enum": ["open", "z" * 500]}}})
    assert listed == {"q": {"type": "text", "allowed": ["open"]}}


def test_a_list_of_reports_gives_the_rows_of_the_first_one():
    batch = {**REPORT_OUTPUT, "properties": {"data": {"type": "object", "properties": {
        "reports": {"type": "array", "items": {"$ref": "#/$defs/Report"}}}}, "successful": {"type": "boolean"}}}
    assert output_listing(batch)["rows"]["/reports/0/rows"] == {"/metricValues/0/value": "text",
                                                                 "/dimensionValues/0/value": "text"}


def test_a_long_action_is_tightened_and_counts_what_it_leaves_out():
    entry = {"action": "ACME_LIST", "input": input_listing(REPORT_INPUT),
             "output": {"rows": {"/rows": {f"/f{n}": "text" for n in range(70)}}, "fields_left_out": 5}}
    tight = tightened(entry, LIMITS[-1])
    assert tight["output"] == {"rows": {"/rows": {f"/f{n}": "text" for n in range(12)}}, "fields_left_out": 63}
    assert tight["input"]["property"] == {"type": "text", "required": True}
    assert entry["input"]["property"]["what"] == "The site."


@pytest.mark.parametrize("pointer, known", [
    ("/metricValues/0/value", True), ("/metricValues/4/value", True), ("/metricValue/0/value", False),
    ("/metricValues/0/amount", False),
])
def test_a_schema_says_whether_a_row_has_a_field(pointer, known):
    root, node = answer_node(REPORT_OUTPUT)
    assert declares(root, node, f"/rows/0{pointer}") is known


def test_a_schema_with_an_open_part_does_not_say():
    open_rows = {"type": "object", "properties": {"rows": {"type": "array"}, "more": {"type": "object"}}}
    assert declares(open_rows, open_rows, "/rows/0/anything") is None
    assert declares(open_rows, open_rows, "/more/anything") is None
    assert declares(open_rows, open_rows, "/other") is False


# ── a field that is not there ─────────────────────────────────────────────────


def test_a_shape_whose_fields_are_there_runs_with_nothing_to_say():
    outcome = _ran(VISITS)
    assert (outcome.status, outcome.data, outcome.error, outcome.note) == ("ok", {"value": 12}, None, None)


@pytest.mark.parametrize("shape, pointer", [
    ({**VISITS, "field": "/metricValue/0/value"}, "/metricValue/0/value"),
    ({"kind": "value", "field": "/rowcount"}, "/rowcount"),
    ({**VISITS, "where": [{"field": "/dimensionValue/0/value", "is": "x"}]}, "/dimensionValue/0/value"),
    ({"kind": "series", "rows": "/rows", "x": {"field": "/day", "bucket": "day"}, "y": {"agg": "count"}}, "/day"),
    ({"kind": "table", "rows": "/rows", "limit": 5, "columns": [{"key": "n", "field": "/metricvalues/0/value"}]},
     "/metricvalues/0/value"),
])
def test_a_field_that_neither_the_answer_nor_the_schema_has_fails_the_run_and_names_it(shape, pointer):
    outcome = _ran(shape)
    assert (outcome.status, outcome.data) == ("failed", None)
    assert f'"{pointer}"' in outcome.error and "do not name it" in outcome.error
    assert "2026-12-01" not in outcome.error


def test_the_sentence_gives_the_closest_names_and_a_wrong_list_gives_the_lists():
    assert 'Close to it: "/metricValues/0/value"' in _ran({**VISITS, "field": "/metricValue/0/value"}).error
    assert _ran({**VISITS, "rows": "/row"}).error.endswith('The action\'s lists: "/rows".')
    assert "The action's lists" not in _ran(VISITS, answer={"rowCount": 0}).error       # the list it asked for


def test_a_field_the_schema_names_but_the_answer_leaves_out_is_a_note_and_the_run_stands():
    outcome = _ran({"kind": "value", "field": "/kind"})
    assert (outcome.status, outcome.data) == ("ok", {"value": None})
    assert "The action does name that field" in outcome.note


@pytest.mark.parametrize("schema", [None, {}, {"type": "object", "properties": {"rows": {"type": "array"}}}])
def test_a_field_the_schema_does_not_speak_of_is_a_note_and_the_run_stands(schema):
    outcome = _ran({**VISITS, "field": "/nope"}, schema=schema)
    assert (outcome.status, outcome.data) == ("ok", {"value": 0}) and '"/nope"' in outcome.note


def test_an_answer_with_no_rows_says_nothing_about_a_field():
    outcome = _ran({**VISITS, "field": "/nope"}, answer={"rows": []})
    assert (outcome.status, outcome.error, outcome.note) == ("ok", None, None)


@pytest.mark.parametrize("shape, problem", [
    ({**VISITS, "field": "/metricValues"}, NUMBER),
    ({**VISITS, "compare": {"field": "/metricValues/0/value", "bucket": "day"}}, DATE),
    ({"kind": "top", "rows": "/rows", "by": "/dimensionValues/0", "y": {"agg": "count"}, "limit": 3}, CELL),
    ({"kind": "pairs", "rows": "/rows", "x": {"field": "/metricValues/0/value"}, "y": {"field": "/no"}}, NOT_THERE),
])
def test_a_field_of_the_wrong_kind_is_found(shape, problem):
    checked = checked_feed("k", {"source": {"kind": "tool", "app": "A", "action": "A_LIST"}, "shape": shape}).shape
    assert [found.problem for found in unread_fields(checked, REPORT)] == [problem]
    assert fields_said(checked, REPORT).refused is None and fields_said(checked, REPORT).note


@pytest.mark.parametrize("pointer, said", [
    ("/metricValues/0/value", None), ("/metricValues/7/value", None), ("/metricValue/0/value", "does not list that field"),
])
def test_a_makers_note_is_the_schemas_alone(pointer, said):
    note = declared_note({**VISITS, "field": pointer}, REPORT_OUTPUT)
    assert note is None if said is None else said in note and 'Close to it: "/metricValues/0/value"' in note
    assert "does not say whether" in declared_note({**VISITS, "field": pointer}, None)


def test_a_modules_records_are_described_by_their_types_fields():
    described = records_schema(["amount"])
    count = {"kind": "sum", "rows": "/records", "field": "/data/amount"}
    assert declared_note(count, described) is None
    assert "/data/amont" in declared_note({**count, "field": "/data/amont"}, described)


def test_a_field_that_is_there_and_empty_in_every_row_is_fine():
    answer = {"rows": [{"paid": None}, {"paid": None}]}
    assert unread_fields({"kind": "sum", "rows": "/rows", "field": "/paid"}, answer) == ()


# ── core's reads, and outlines ────────────────────────────────────────────────


@pytest.mark.parametrize("shape, said", [
    ({"kind": "value", "field": "/total_tasks"}, None),
    ({"kind": "sum", "rows": "/workload", "field": "/task_count"}, None),
    ({"kind": "sum", "rows": "/workload", "field": "/tasks"}, '"/tasks"'),
    ({"kind": "count", "rows": "/nothing"}, '"/nothing"'),
])
def test_a_core_read_that_is_not_run_is_held_against_its_outline(shape, said):
    feed = checked_feed("board", {"source": {"kind": "automatos", "read": "board.stats"}, "shape": shape})
    outcome = not_run_outcome(feed, 0)
    assert (outcome.status, outcome.data) == ("ok", None)
    assert outcome.note is None if said is None else said in outcome.note


def test_an_outlines_sample_holds_no_value_and_a_cut_outline_stops_at_its_depth():
    outline = outline_of({"rows": [{"n": 3}], "total": 9}, {"rows", "n", "total"})
    assert sample_of(outline) == {"rows": [{"n": None}], "total": None}
    assert to_depth(outline, 1) == {"rows": "…", "total": "number"}


@pytest.mark.parametrize("shape, keys", [
    ({"kind": "value", "field": "/a"}, {"value"}),
    ({"kind": "count", "rows": "/r", "compare": {"field": "/a", "bucket": "day"}}, {"value", "previous", "change"}),
    ({"kind": "count", "rows": "/r", "trend": {"field": "/a", "bucket": "day"}}, {"value", "trend", "x", "y"}),
    ({"kind": "series", "rows": "/r", "x": {"field": "/a"}, "y": {"agg": "count"}}, {"points", "x", "y"}),
    ({"kind": "top", "rows": "/r", "by": "/a", "y": {"agg": "count"}, "limit": 3}, {"rows", "key", "value"}),
    ({"kind": "table", "rows": "/r", "columns": [{"key": "name", "field": "/a"}], "limit": 3},
     {"rows", "total", "name"}),
])
def test_the_keys_of_shaped_data_are_its_own_kinds(shape, keys):
    assert written_keys(shape) == keys
