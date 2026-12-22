"""PRD-300 W1 US-104: the rules of a shape (``services.dashboards.shapes.check``). Pure checks, no database.

Pinned:

* a good shape of every kind comes back as a new plain dict, ``kind`` first and its keys in the order of the table,
  and the argument is left as it was;
* an unknown kind, an unknown key and a missing key are refused by name; so are a pointer that is not a JSON Pointer,
  a bucket, an agg, a limit, an order and a column key out of their lists or ranges, more than five ``where`` tests,
  a test that gives other than exactly one of is, after and before, and a sort by a column the table does not have.
  Every refusal is one sentence that starts with the feed's name.
"""
from __future__ import annotations

import copy
from typing import Any

import pytest

from services.dashboards.shapes.check import SHAPE_KINDS, checked_shape
from services.dashboards.shapes.errors import ShapeRefused

WHERE = "the feed 'orders_week'"


def _refused(value: Any) -> str:
    with pytest.raises(ShapeRefused) as refused:
        checked_shape(value, where=WHERE)
    return refused.value.message


# --------------------------------------------------------------------------- accepted


def test_the_nine_kinds_are_the_closed_list_of_the_prd():
    assert SHAPE_KINDS == ("value", "count", "sum", "avg", "min", "max", "series", "top", "table", "pairs", "grid")


def test_a_count_with_where_and_compare_comes_back_new_and_in_the_tables_order():
    given = {"compare": {"bucket": "week", "field": "/created_at"}, "rows": "/orders",
             "where": [{"is": "paid", "field": "/status"},
                       {"field": "/created_at", "after": {"time": "start_of_week", "offset_days": -7.0}}],
             "kind": "count"}
    before = copy.deepcopy(given)

    checked = checked_shape(given, where=WHERE)

    assert checked == {"kind": "count", "rows": "/orders",
                       "where": [{"field": "/status", "is": "paid"},
                                 {"field": "/created_at", "after": {"time": "start_of_week", "offset_days": -7}}],
                       "compare": {"field": "/created_at", "bucket": "week"}}
    assert list(checked) == ["kind", "rows", "where", "compare"]
    assert list(checked["compare"]) == ["field", "bucket"]
    assert type(checked["where"][1]["after"]["offset_days"]) is int
    assert given == before
    assert checked["compare"] is not given["compare"] and checked["where"] is not given["where"]


@pytest.mark.parametrize("shape", [
    {"kind": "value", "field": "/total_tasks"},
    {"kind": "value", "field": ""},
    {"kind": "sum", "rows": "/orders", "field": "/total"},
    {"kind": "avg", "rows": "", "field": "/a~1b/c~0d"},
    {"kind": "min", "rows": "/data/items", "field": "/price/amount", "where": []},
    {"kind": "max", "rows": "/orders", "field": "/total", "compare": {"field": "/at", "bucket": "month"}},
    {"kind": "series", "rows": "/orders", "x": {"field": "/created_at", "bucket": "day"}, "y": {"agg": "count"}},
    {"kind": "series", "rows": "/orders", "x": {"field": "/status"}, "y": {"agg": "sum", "field": "/total"}},
    {"kind": "top", "rows": "/orders", "by": "/customer/country", "y": {"agg": "avg", "field": "/total"},
     "limit": 50},
    {"kind": "table", "rows": "/orders", "columns": [{"key": "order", "field": "/id"}], "limit": 1},
])
def test_every_kind_is_accepted_as_written(shape):
    assert checked_shape(shape, where=WHERE) == shape


def test_a_table_with_eight_columns_and_a_sort_is_accepted():
    columns = [{"key": f"col_{letter}", "field": f"/{letter}"} for letter in "abcdefgh"]
    shape = {"kind": "table", "rows": "/orders", "columns": columns, "sort": {"by": "col_c", "order": "desc"},
             "limit": 10, "where": [{"field": "/paid", "is": True}]}

    checked = checked_shape(shape, where=WHERE)

    assert checked == {"kind": "table", "rows": "/orders", "columns": columns, "limit": 10,
                       "sort": {"by": "col_c", "order": "desc"}, "where": [{"field": "/paid", "is": True}]}
    assert list(checked) == ["kind", "rows", "columns", "limit", "sort", "where"]


# --------------------------------------------------------------------------- kind and keys


def test_an_unknown_kind_is_refused_by_name():
    assert _refused({"kind": "median", "rows": "/orders"}) == (
        "the feed 'orders_week': the shape's kind is \"median\", which is not one of value, count, sum, avg, min, "
        "max, series, top, table, pairs and grid.")


def test_a_shape_with_no_kind_or_that_is_not_an_object_is_refused():
    assert _refused({"rows": "/orders"}) == (
        "the feed 'orders_week': the shape has no \"kind\": give one of value, count, sum, avg, min, max, series, "
        "top, table, pairs and grid.")
    assert _refused(["count"]).startswith("the feed 'orders_week': the shape is a list: a shape is an object")


def test_an_unknown_key_is_refused_by_name():
    assert _refused({"kind": "count", "rows": "/orders", "filter": "paid"}) == (
        "the feed 'orders_week': the count shape has the key \"filter\", which it does not take: it takes kind, "
        "rows, where, compare and trend.")


def test_compare_on_a_series_is_a_key_the_series_does_not_take():
    message = _refused({"kind": "series", "rows": "/o", "x": {"field": "/at"}, "y": {"agg": "count"},
                        "compare": {"field": "/at", "bucket": "day"}})
    assert message == ("the feed 'orders_week': the series shape has the key \"compare\", which it does not take: "
                       "it takes kind, rows, x, y and where.")


def test_a_missing_key_is_refused_by_name():
    assert _refused({"kind": "sum", "rows": "/orders"}) == (
        "the feed 'orders_week': the sum shape has no \"field\": it needs kind, rows and field.")


def test_an_unknown_key_inside_a_part_is_refused_by_name():
    message = _refused({"kind": "series", "rows": "/o", "x": {"field": "/at", "zone": "UTC"}, "y": {"agg": "count"}})
    assert message == ("the feed 'orders_week': the shape's \"x\" has the key \"zone\", which it does not take: it "
                       "takes field and bucket.")


# --------------------------------------------------------------------------- pointers


@pytest.mark.parametrize("pointer, problem", [
    ("orders", "does not start with \"/\": a pointer is the empty text or text that starts with \"/\""),
    ("/orders/~2", "holds a \"~\" that is not \"~0\" or \"~1\", the only two escapes a pointer has"),
    ("/a~", "holds a \"~\" that is not \"~0\" or \"~1\", the only two escapes a pointer has"),
    ("/" + "a" * 256, "is longer than 256 characters"),
    ("/a" * 17, "has more than 16 parts"),
])
def test_a_rows_pointer_that_is_not_a_json_pointer_is_refused(pointer, problem):
    message = _refused({"kind": "count", "rows": pointer})
    assert message.startswith("the feed 'orders_week': the shape's \"rows\" is \"")
    assert message.endswith(f", which {problem}.")


def test_sixteen_parts_and_256_characters_are_the_most_a_pointer_has():
    sixteen = "/a" * 16
    longest = "/" + "a" * 255
    assert checked_shape({"kind": "count", "rows": sixteen}, where=WHERE)["rows"] == sixteen
    assert checked_shape({"kind": "count", "rows": longest}, where=WHERE)["rows"] == longest


def test_a_field_that_is_not_text_is_refused():
    assert _refused({"kind": "value", "field": 3}) == (
        "the feed 'orders_week': the shape's \"field\" is 3, which is not text: a pointer is text such as "
        "\"/orders\" or \"/total\".")


# --------------------------------------------------------------------------- buckets, aggs, limits


def test_a_bucket_off_the_list_is_refused():
    message = _refused({"kind": "series", "rows": "/o", "x": {"field": "/at", "bucket": "year"},
                        "y": {"agg": "count"}})
    assert message == ("the feed 'orders_week': the bucket of the shape's \"x\" is \"year\", which is not one of "
                       "hour, day, week and month.")
    assert _refused({"kind": "count", "rows": "/o", "compare": {"field": "/at", "bucket": "quarter"}}) == (
        "the feed 'orders_week': the bucket of the shape's \"compare\" is \"quarter\", which is not one of hour, "
        "day, week and month.")


def test_an_agg_off_the_list_and_an_agg_with_no_field_are_refused():
    assert _refused({"kind": "top", "rows": "/o", "by": "/c", "y": {"agg": "median", "field": "/t"},
                     "limit": 5}) == (
        "the feed 'orders_week': the agg of the shape's \"y\" is \"median\", which is not one of count, sum, avg, "
        "min and max.")
    assert _refused({"kind": "top", "rows": "/o", "by": "/c", "y": {"agg": "sum"}, "limit": 5}) == (
        "the feed 'orders_week': the shape's \"y\" is sum and gives no \"field\": every agg but count needs the "
        "field it reads in each row.")


@pytest.mark.parametrize("limit, shown", [(0, "0"), (51, "51"), (2.5, "2.5"), (True, "a boolean"),
                                          ("10", "\"10\"")])
def test_a_limit_out_of_range_is_refused(limit, shown):
    message = _refused({"kind": "top", "rows": "/o", "by": "/c", "y": {"agg": "count"}, "limit": limit})
    assert message == (f"the feed 'orders_week': the shape's \"limit\" is {shown}: it is a whole number from 1 "
                       "to 50.")


# --------------------------------------------------------------------------- where


def test_more_than_five_where_tests_are_refused():
    tests = [{"field": "/status", "is": "paid"}] * 6
    assert _refused({"kind": "count", "rows": "/o", "where": tests}) == (
        "the feed 'orders_week': the shape's \"where\" holds 6 tests: a shape takes at most 5.")


def test_a_where_test_gives_exactly_one_of_is_after_and_before():
    both = {"field": "/at", "is": "x", "after": {"time": "now"}}
    assert _refused({"kind": "count", "rows": "/o", "where": [both]}) == (
        "the feed 'orders_week': where test 1 gives \"is\" and \"after\": a test gives exactly one of \"is\", "
        "\"after\" and \"before\".")
    assert _refused({"kind": "count", "rows": "/o", "where": [{"field": "/at", "is": 1}, {"field": "/at"}]}) == (
        "the feed 'orders_week': where test 2 gives none of them: a test gives exactly one of \"is\", \"after\" "
        "and \"before\".")


def test_an_is_value_is_text_a_number_or_a_boolean():
    assert _refused({"kind": "count", "rows": "/o", "where": [{"field": "/a", "is": {"in": [1, 2]}}]}) == (
        "the feed 'orders_week': the \"is\" of where test 1 is an object: it is text (at most 500 characters), a "
        "number, true or false.")
    assert _refused({"kind": "count", "rows": "/o", "where": [{"field": "/a", "is": None}]}).endswith(
        "the \"is\" of where test 1 is nothing: it is text (at most 500 characters), a number, true or false.")


def test_an_after_that_is_not_a_good_time_word_is_refused():
    assert _refused({"kind": "count", "rows": "/o", "where": [{"field": "/at", "after": {"time": "yesterday"}}]}) == (
        "the feed 'orders_week', the \"after\" of where test 1: the time word's \"time\" is \"yesterday\", which is "
        "not one of now, start_of_day, start_of_week and start_of_month.")
    assert _refused({"kind": "count", "rows": "/o", "where": [{"field": "/at", "before": "2026-12-01"}]}) == (
        "the feed 'orders_week', the \"before\" of where test 1: \"2026-12-01\" is not a time word: a time word is "
        "an object such as {\"time\": \"start_of_week\", \"offset_days\": -7}.")


def test_where_that_is_not_a_list_is_refused():
    assert _refused({"kind": "count", "rows": "/o", "where": {"field": "/a", "is": 1}}) == (
        "the feed 'orders_week': the shape's \"where\" is an object: it is a list of at most 5 tests, each "
        "{\"field\", \"is\" or \"after\" or \"before\"}.")


# --------------------------------------------------------------------------- columns and sort


def test_columns_are_one_to_eight():
    assert _refused({"kind": "table", "rows": "/o", "columns": [], "limit": 5}) == (
        "the feed 'orders_week': the shape's \"columns\" is a list of 0: it is a list of 1 to 8 columns, each "
        "{\"key\", \"field\"}.")
    nine = [{"key": f"c_{letter}", "field": "/a"} for letter in "abcdefghi"]
    assert "is a list of 9: it is a list of 1 to 8 columns" in _refused(
        {"kind": "table", "rows": "/o", "columns": nine, "limit": 5})


def test_a_column_key_off_the_form_or_twice_is_refused():
    assert _refused({"kind": "table", "rows": "/o", "columns": [{"key": "Order-ID", "field": "/id"}],
                     "limit": 5}) == (
        "the feed 'orders_week': the key of column 1 is \"Order-ID\": a column's key is a lower-case letter, then up "
        "to 31 lower-case letters, digits or underscores.")
    twice = [{"key": "total", "field": "/a"}, {"key": "total", "field": "/b"}]
    assert _refused({"kind": "table", "rows": "/o", "columns": twice, "limit": 5}) == (
        "the feed 'orders_week': the key \"total\" is on two columns: each column's key appears once.")


def test_a_sort_by_a_column_the_table_does_not_have_or_in_no_order_is_refused():
    columns = [{"key": "order", "field": "/id"}, {"key": "total", "field": "/total"}]
    assert _refused({"kind": "table", "rows": "/o", "columns": columns, "limit": 5,
                     "sort": {"by": "price", "order": "asc"}}) == (
        "the feed 'orders_week': the shape's \"sort\" is by \"price\", which is not a column's key: it is one of "
        "order and total.")
    assert _refused({"kind": "table", "rows": "/o", "columns": columns, "limit": 5,
                     "sort": {"by": "total", "order": "up"}}) == (
        "the feed 'orders_week': the order of the shape's \"sort\" is \"up\", which is not one of asc and desc.")
