"""PRD-300 W1 US-104 and US-105: the cut-off mark (``shapes.cutoff``) and the outline (``shapes.outline``). Pure.

Pinned:

* an answer looks cut off when its row count equals a limit parameter (each of the names, whatever their case,
  ``_`` or ``-``) and for each next-page marker, at the top level and up to ``MARKER_DEPTH`` objects down
  (``data.pageInfo.hasNextPage``); not for a count under the limit, a limit that is not a whole number, an empty
  marker, a marker deeper than that or one inside a list;
* a figure over exactly a common page size of rows with no limit parameter may be a first page
  (``looks_first_page``); a table, a limit of any value, or another count is not;
* an outline holds no value: an answer whose every text is a marker and whose every number is a marker number gives
  an outline in which neither appears;
* an outline of an answer shows only the keys core knows (``outline_of(value, known)``): an unknown key is counted,
  never copied, even when it has a field name's form; an object with no known key is a map; with nothing known no
  key is shown; a known key that looks like data is still not copied;
* ``schema_names`` finds a schema's property names wherever they sit; ``outline_of_core_structure`` keeps today's
  form for what core writes itself; depth, keys and lists are cut as the module says.
"""
from __future__ import annotations

import json

import pytest

from services.dashboards.shapes.cutoff import (
    COMMON_PAGE_SIZES, LIMIT_PARAM_NAMES, MARKER_DEPTH, MORE_FLAGS, NEXT_PAGE_KEYS, looks_cut_off, looks_first_page,
)
from services.dashboards.shapes.outline import (
    OUTLINE_MAX_NODES, outline_names, outline_of, outline_of_core_structure, schema_names,
)

ROWS_3 = [{"id": 1}, {"id": 2}, {"id": 3}]
MARKER = "SECRET-VALUE-7f3a"
MARKER_NUMBER = 98765.4321


# --------------------------------------------------------------------------- the cut-off mark


def test_the_names_are_kept_in_constants():
    assert LIMIT_PARAM_NAMES == frozenset(("limit", "perpage", "pagesize", "maxresults", "count", "top", "first"))
    assert NEXT_PAGE_KEYS == ("next_cursor", "nextCursor", "next_page_token", "nextPageToken", "next_page",
                              "nextPage", "next_page_url", "nextPageUrl", "next_url", "nextUrl", "next_link",
                              "nextLink", "@odata.nextLink", "next")
    assert MORE_FLAGS == ("has_more", "hasMore", "has_next_page", "hasNextPage", "has_next", "hasNext")
    assert MARKER_DEPTH == 3
    assert COMMON_PAGE_SIZES == frozenset((10, 20, 25, 30, 50, 100))


@pytest.mark.parametrize("name", ["limit", "LIMIT", "per_page", "perPage", "page_size", "pageSize", "max_results",
                                  "maxResults", "max-results", "count", "top", "first", "Per-Page"])
def test_a_row_count_that_equals_a_limit_parameter_looks_cut_off(name):
    assert looks_cut_off({"rows": ROWS_3}, ROWS_3, {name: 3, "status": "open"})


def test_a_limit_written_as_a_whole_float_counts_and_a_count_under_it_does_not():
    assert looks_cut_off({}, ROWS_3, {"limit": 3.0})
    assert not looks_cut_off({}, ROWS_3, {"limit": 50})
    assert not looks_cut_off({}, ROWS_3 * 2, {"limit": 3})


@pytest.mark.parametrize("params", [{"limit": "3"}, {"limit": True}, {"limit": 3.5}, {"page": 3}, {"offset": 3},
                                    {"limit": {"time": "now"}}, {}])
def test_no_limit_parameter_of_that_count_means_not_cut_off(params):
    assert not looks_cut_off({"rows": ROWS_3}, ROWS_3, params)


def test_no_rows_or_empty_rows_never_equal_a_limit():
    assert not looks_cut_off({"value": 1}, None, {"limit": 0})
    assert not looks_cut_off({"rows": []}, [], {"limit": 0})


@pytest.mark.parametrize("key", NEXT_PAGE_KEYS)
def test_each_next_page_marker_at_the_top_and_one_object_down(key):
    assert looks_cut_off({"orders": ROWS_3, key: "cursor-abc"}, ROWS_3, {})
    assert looks_cut_off({"orders": ROWS_3, "meta": {key: 2}}, ROWS_3, {})
    assert looks_cut_off({"orders": ROWS_3, key: {"after": "abc"}}, ROWS_3, {})


@pytest.mark.parametrize("empty", [None, "", False, [], {}])
def test_an_empty_next_page_marker_is_no_marker(empty):
    assert not looks_cut_off({"orders": ROWS_3, "next_cursor": empty, "links": {"next": empty}}, ROWS_3, {})


@pytest.mark.parametrize("flag", MORE_FLAGS)
def test_each_more_flag_that_is_true(flag):
    assert looks_cut_off({"data": ROWS_3, flag: True}, ROWS_3, {})
    assert looks_cut_off({"data": ROWS_3, "page_info": {flag: True}}, ROWS_3, {})
    assert not looks_cut_off({"data": ROWS_3, flag: False}, ROWS_3, {})
    assert not looks_cut_off({"data": ROWS_3, flag: "true"}, ROWS_3, {})
    assert not looks_cut_off({"data": ROWS_3, flag: 1}, ROWS_3, {})


def test_a_marker_nested_up_to_three_objects_down_is_read():
    assert looks_cut_off({"data": {"items": ROWS_3, "pageInfo": {"hasNextPage": True}}}, ROWS_3, {})
    assert looks_cut_off({"data": {"page": {"has_more": True}}}, ROWS_3, {})
    assert looks_cut_off({"a": {"b": {"c": {"next_cursor": "abc"}}}}, ROWS_3, {})
    assert not looks_cut_off({"data": {"items": ROWS_3, "pageInfo": {"hasNextPage": False}}}, ROWS_3, {})


def test_a_marker_four_objects_down_or_in_a_list_is_not_read():
    assert not looks_cut_off({"a": {"b": {"c": {"d": {"has_more": True}}}}}, ROWS_3, {})
    assert not looks_cut_off([{"has_more": True}], [{"has_more": True}], {})
    assert not looks_cut_off({"orders": [{"has_more": True, "next": "x"}]}, [{"has_more": True, "next": "x"}], {})


@pytest.mark.parametrize("size", sorted(COMMON_PAGE_SIZES))
@pytest.mark.parametrize("kind", ["count", "sum", "avg", "min", "max"])
def test_a_figure_over_exactly_a_page_size_with_no_limit_may_be_a_first_page(kind, size):
    rows = [{"id": n} for n in range(size)]
    assert looks_first_page(kind, rows, {})
    assert looks_first_page(kind, rows, {"status": "open"})


@pytest.mark.parametrize("kind, count, params", [
    ("count", 30, {"limit": 100}),          # a limit was asked for, whatever its value
    ("count", 30, {"per_page": 30}),
    ("count", 31, {}),                      # not a page size
    ("count", 0, {}),
    ("table", 30, {}),                      # a table counts its own total
    ("series", 30, {}),
])
def test_not_a_first_page(kind, count, params):
    assert not looks_first_page(kind, [{"id": n} for n in range(count)], params)
    assert not looks_first_page("count", None, {})


# --------------------------------------------------------------------------- the outline


ORDER_NAMES = frozenset({"orders", "id", "total", "customer", "name", "email", "paid", "amount", "note", "lines", "sku",
                         "next_cursor", "count", "by_customer", "spent"})


def test_an_outline_holds_no_value_of_the_answer():
    answer = {
        "orders": [{"id": MARKER, "total": MARKER, "customer": {"name": MARKER, "email": MARKER},
                    "paid": True, "amount": MARKER_NUMBER, "note": None, "lines": [{"sku": MARKER}]}],
        "next_cursor": MARKER, "count": MARKER_NUMBER, "by_customer": {f"{MARKER}@example.com": {"spent": 5}},
    }

    outline = outline_of(answer, ORDER_NAMES)

    assert outline == {
        "orders": {"list": 1, "first": {"id": "text", "total": "text", "customer": {"name": "text", "email": "text"},
                                        "paid": "boolean", "amount": "number", "note": "nothing",
                                        "lines": {"list": 1, "first": {"sku": "text"}}}},
        "next_cursor": "text", "count": "number", "by_customer": {"map": 1, "each": {"spent": "number"}},
    }
    written = json.dumps(outline, ensure_ascii=False)
    assert MARKER not in written
    assert "98765" not in written and "4321" not in written


def test_keys_of_a_field_names_form_that_core_does_not_know_are_never_copied():
    # R1-02: a name, a domain, a handle and a user id used as keys all have a field name's form.
    answer = {"by_customer": {"Alice": {"spent": 1}, "acme.com": {"spent": 2}, "@janedoe": {"spent": 3},
                              "U02ABCDEF": {"spent": 4}}}

    outline = outline_of(answer, frozenset({"by_customer", "spent"}))

    assert outline == {"by_customer": {"map": 4, "each": {"spent": "number"}}}
    written = json.dumps(outline)
    for key in ("Alice", "acme.com", "@janedoe", "U02ABCDEF"):
        assert key not in written


def test_a_known_key_beside_unknown_ones_is_shown_and_the_others_are_counted():
    answer = {"orders": [{"id": 1}], "Alice": 2, "acme.com": 3}

    assert outline_of(answer, frozenset({"orders", "id"})) == {"orders": {"list": 1, "first": {"id": "number"}},
                                                             "…": "2 more keys"}


def test_with_nothing_known_no_key_is_shown():
    answer = {"orders": [{"id": 1, "total": 2}], "count": 1}

    outline = outline_of(answer, frozenset())

    assert outline == {"map": 2, "each": {"list": 1, "first": {"map": 2, "each": "number"}}}
    assert "orders" not in json.dumps(outline) and "count" not in json.dumps(outline)


def test_known_must_be_given():
    with pytest.raises(TypeError):
        outline_of({"a": 1})  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        outline_of({"a": 1}, None)  # type: ignore[arg-type]


@pytest.mark.parametrize("key", ["jane@example.com", "Joe Bloggs", "cus_12345", "2026-12-10", "550e8400",
                                 "a" * 65, "", "名前"])
def test_a_key_that_looks_like_data_is_not_copied_even_when_known(key):
    answer = {"totals": {key: 2}}
    assert outline_of(answer, frozenset({"totals", key})) == {"totals": {"map": 1, "each": "number"}}


@pytest.mark.parametrize("key", ["jane@example.com", "Joe Bloggs", "cus_12345", "2026-12-10", "550e8400",
                                 "a" * 65, "", "名前"])
def test_core_structure_with_a_key_that_looks_like_data_is_a_map(key):
    answer = {"totals": {"ok": 1, key: 2}}
    assert outline_of_core_structure(answer) == {"totals": {"map": 2, "each": "number"}}
    if key:
        assert key not in json.dumps(outline_of_core_structure(answer), ensure_ascii=False)


@pytest.mark.parametrize("key", ["id", "created_at", "nextPageToken", "@odata.nextLink", "$ref", "Content-Type",
                                 "x:y", "v2", "address_line1"])
def test_keys_that_name_fields_are_kept_when_known_and_in_core_structure(key):
    assert outline_of({key: "x"}, frozenset({key})) == {key: "text"}
    assert outline_of_core_structure({key: "x"}) == {key: "text"}


def test_a_list_gives_its_length_and_the_outline_of_its_first_item():
    assert outline_of([1, "two", None], frozenset()) == {"list": 3, "first": "number"}
    assert outline_of({"rows": []}, frozenset({"rows"})) == {"rows": {"list": 0}}
    assert outline_of({}, frozenset()) == {}
    assert outline_of("text", frozenset()) == "text"
    assert outline_of(None, frozenset()) == "nothing"
    assert outline_of(False, frozenset()) == "boolean"


def test_an_outline_is_cut_at_six_levels():
    answer: object = "x"
    for _ in range(8):
        answer = {"a": answer}
    assert outline_of(answer, frozenset({"a"})) == {"a": {"a": {"a": {"a": {"a": {"a": "…"}}}}}}


def test_an_object_past_sixty_keys_says_how_many_more():
    answer = {f"k{place}": place for place in range(65)}

    outline = outline_of_core_structure(answer)

    assert len(outline) == 61
    assert [key for key in outline][:3] == ["k0", "k1", "k2"]
    assert "k59" in outline and "k60" not in outline
    assert outline["…"] == "5 more keys"
    assert outline_of(answer, frozenset(answer)) == outline


def test_an_outline_describes_at_most_its_budget_of_objects_and_lists():
    answer = {"groups": [[{"a": 1}] for _ in range(3)], "wide": {f"k{place}": [1] for place in range(60)}}
    assert outline_of_core_structure(answer)["groups"] == {"list": 3, "first": {"list": 1, "first": {"a": "number"}}}

    wide = {f"k{place}": {f"j{inner}": [1] for inner in range(60)} for place in range(60)}
    outline = outline_of_core_structure(wide)

    # The budget is 2,000 objects and lists. The top takes 1 and each "k" object 61 (itself and its 60 lists), so
    # k0 to k31 take 1 + 32 * 61 = 1,953; k32 takes 1 more and its lists j0 to j45 the last 46; the rest are cut.
    assert OUTLINE_MAX_NODES == 2000
    assert outline["k0"]["j0"] == {"list": 1, "first": "number"}
    assert outline["k31"]["j59"] == {"list": 1, "first": "number"}
    assert outline["k32"]["j45"] == {"list": 1, "first": "number"}
    assert outline["k32"]["j46"] == "…"
    assert outline["k33"] == "…" and outline["k59"] == "…"


# --------------------------------------------------------------------------- the names core knows


def test_a_schemas_property_names_are_found_wherever_they_sit():
    schema = {
        "type": "object",
        "properties": {"data": {"type": "object", "properties": {"orders": {
            "type": "array", "items": {"$ref": "#/$defs/order"}}}}},
        "$defs": {"order": {"type": "object", "properties": {"id": {"type": "integer"}},
                            "anyOf": [{"properties": {"total": {}}}], "oneOf": [{"properties": {"paid": {}}}],
                            "allOf": [{"properties": {"note": {}}}]}},
        "definitions": {"line": {"properties": {"sku": {}}}},
        "additionalProperties": {"properties": {"extra": {}}},
        "items": [{"properties": {"tuple_item": {}}}],
        "examples": [{"properties": {"from_an_example": {}}}],
    }

    assert schema_names(schema) == {"data", "orders", "id", "total", "paid", "note", "sku", "extra", "tuple_item"}


@pytest.mark.parametrize("schema", [{}, None, [], "text", {"type": "object"}, {"properties": "none"},
                                    {"properties": {}}])
def test_a_schema_that_names_nothing_gives_no_name(schema):
    assert schema_names(schema) == frozenset()


def test_the_names_of_a_declared_outline_are_its_keys_at_every_depth():
    declared = {"total": "number", "columns": {"list": 1, "first": {"status": "text", "count": "number"}}}
    assert outline_names(declared) == {"total", "columns", "list", "first", "status", "count"}
