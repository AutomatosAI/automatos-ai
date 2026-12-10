"""PRD-300 W1 US-104 and US-105: the cut-off mark (``shapes.cutoff``) and the outline (``shapes.outline``). Pure.

Pinned:

* an answer looks cut off when its row count equals a limit parameter (each of the names, whatever their case,
  ``_`` or ``-``) and for each next-page marker, at the top level and one object down; not for a count under the
  limit, a limit that is not a whole number, an empty marker or a marker two objects down;
* an outline holds no value: an answer whose every text is a marker and whose every number is a marker number gives
  an outline in which neither appears; keys that look like data (an e-mail address, a name with a space, an id with
  a run of digits, a date) are never copied; depth, keys and lists are cut as the module says.
"""
from __future__ import annotations

import json

import pytest

from services.dashboards.shapes.cutoff import LIMIT_PARAM_NAMES, MORE_FLAGS, NEXT_PAGE_KEYS, looks_cut_off
from services.dashboards.shapes.outline import OUTLINE_MAX_NODES, outline_of

ROWS_3 = [{"id": 1}, {"id": 2}, {"id": 3}]
MARKER = "SECRET-VALUE-7f3a"
MARKER_NUMBER = 98765.4321


# --------------------------------------------------------------------------- the cut-off mark


def test_the_names_are_kept_in_constants():
    assert LIMIT_PARAM_NAMES == frozenset(("limit", "perpage", "pagesize", "maxresults", "count", "top", "first"))
    assert NEXT_PAGE_KEYS == ("next_cursor", "next_page_token", "nextPageToken", "next_page", "nextPage", "next")
    assert MORE_FLAGS == ("has_more", "hasMore", "has_next_page", "hasNextPage")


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


@pytest.mark.parametrize("key", ["next_cursor", "next_page_token", "nextPageToken", "next_page", "nextPage", "next"])
def test_each_next_page_marker_at_the_top_and_one_object_down(key):
    assert looks_cut_off({"orders": ROWS_3, key: "cursor-abc"}, ROWS_3, {})
    assert looks_cut_off({"orders": ROWS_3, "meta": {key: 2}}, ROWS_3, {})
    assert looks_cut_off({"orders": ROWS_3, key: {"after": "abc"}}, ROWS_3, {})


@pytest.mark.parametrize("empty", [None, "", False, [], {}])
def test_an_empty_next_page_marker_is_no_marker(empty):
    assert not looks_cut_off({"orders": ROWS_3, "next_cursor": empty, "links": {"next": empty}}, ROWS_3, {})


@pytest.mark.parametrize("flag", ["has_more", "hasMore", "has_next_page", "hasNextPage"])
def test_each_more_flag_that_is_true(flag):
    assert looks_cut_off({"data": ROWS_3, flag: True}, ROWS_3, {})
    assert looks_cut_off({"data": ROWS_3, "page_info": {flag: True}}, ROWS_3, {})
    assert not looks_cut_off({"data": ROWS_3, flag: False}, ROWS_3, {})
    assert not looks_cut_off({"data": ROWS_3, flag: "true"}, ROWS_3, {})
    assert not looks_cut_off({"data": ROWS_3, flag: 1}, ROWS_3, {})


def test_a_marker_two_objects_down_or_in_a_list_answer_is_not_read():
    assert not looks_cut_off({"data": {"page": {"has_more": True, "next": "abc"}}}, ROWS_3, {})
    assert not looks_cut_off([{"has_more": True}], [{"has_more": True}], {})


# --------------------------------------------------------------------------- the outline


def test_an_outline_holds_no_value_of_the_answer():
    answer = {
        "orders": [{"id": MARKER, "total": MARKER, "customer": {"name": MARKER, "email": MARKER},
                    "paid": True, "amount": MARKER_NUMBER, "note": None, "lines": [{"sku": MARKER}]}],
        "next_cursor": MARKER, "count": MARKER_NUMBER, "by_customer": {f"{MARKER}@example.com": {"spent": 5}},
    }

    outline = outline_of(answer)

    assert outline == {
        "orders": {"list": 1, "first": {"id": "text", "total": "text", "customer": {"name": "text", "email": "text"},
                                        "paid": "boolean", "amount": "number", "note": "nothing",
                                        "lines": {"list": 1, "first": {"sku": "text"}}}},
        "next_cursor": "text", "count": "number", "by_customer": {"map": 1, "each": {"spent": "number"}},
    }
    written = json.dumps(outline, ensure_ascii=False)
    assert MARKER not in written
    assert "98765" not in written and "4321" not in written


@pytest.mark.parametrize("key", ["jane@example.com", "Joe Bloggs", "cus_12345", "2026-12-10", "550e8400",
                                 "a" * 65, "", "名前"])
def test_an_object_with_a_key_that_looks_like_data_is_a_map(key):
    answer = {"totals": {"ok": 1, key: 2}}
    assert outline_of(answer) == {"totals": {"map": 2, "each": "number"}}
    if key:
        assert key not in json.dumps(outline_of(answer), ensure_ascii=False)


@pytest.mark.parametrize("key", ["id", "created_at", "nextPageToken", "@odata.nextLink", "$ref", "Content-Type",
                                 "x:y", "v2", "address_line1"])
def test_keys_that_name_fields_are_kept(key):
    assert outline_of({key: "x"}) == {key: "text"}


def test_a_list_gives_its_length_and_the_outline_of_its_first_item():
    assert outline_of([1, "two", None]) == {"list": 3, "first": "number"}
    assert outline_of({"rows": []}) == {"rows": {"list": 0}}
    assert outline_of("text") == "text"
    assert outline_of(None) == "nothing"
    assert outline_of(False) == "boolean"


def test_an_outline_is_cut_at_six_levels():
    answer: object = "x"
    for _ in range(8):
        answer = {"a": answer}
    assert outline_of(answer) == {"a": {"a": {"a": {"a": {"a": {"a": "…"}}}}}}


def test_an_object_past_sixty_keys_says_how_many_more():
    answer = {f"k{place}": place for place in range(65)}

    outline = outline_of(answer)

    assert len(outline) == 61
    assert [key for key in outline][:3] == ["k0", "k1", "k2"]
    assert "k59" in outline and "k60" not in outline
    assert outline["…"] == "5 more keys"


def test_an_outline_describes_at_most_its_budget_of_objects_and_lists():
    answer = {"groups": [[{"a": 1}] for _ in range(3)], "wide": {f"k{place}": [1] for place in range(60)}}
    assert outline_of(answer)["groups"] == {"list": 3, "first": {"list": 1, "first": {"a": "number"}}}

    wide = {f"k{place}": {f"j{inner}": [1] for inner in range(60)} for place in range(60)}
    outline = outline_of(wide)

    # The budget is 2,000 objects and lists. The top takes 1 and each "k" object 61 (itself and its 60 lists), so
    # k0 to k31 take 1 + 32 * 61 = 1,953; k32 takes 1 more and its lists j0 to j45 the last 46; the rest are cut.
    assert OUTLINE_MAX_NODES == 2000
    assert outline["k0"]["j0"] == {"list": 1, "first": "number"}
    assert outline["k31"]["j59"] == {"list": 1, "first": "number"}
    assert outline["k32"]["j45"] == {"list": 1, "first": "number"}
    assert outline["k32"]["j46"] == "…"
    assert outline["k33"] == "…" and outline["k59"] == "…"
