"""PRD-300 W1 US-104: applying a shape to an answer (``services.dashboards.shapes.apply``). Pure, no database.

Every expected value is worked out by hand from ``ORDERS`` below and written as a literal. Pinned, for each shape:
its ordinary case, an empty answer, a missing field, text that holds a number; ``where`` (is, after, before);
``compare`` for each bucket size, across a year's end, each period up to the same time into it; a series bucketed
by hour, day, week and month, with a week that crosses a month and one that crosses a year, filled gaps up to now's
bucket and the 366-point cap; ``top`` and ``table`` with their order and their limit; the 64 KiB cap at its exact
edge; ``rows_of``; and that nothing given is changed. A series whose rows reach past ``NOW`` is given its own now,
so its rows are not dated in the future (``test_prd300_numbers_said`` pins those).

The clock is Thursday 2026-12-10 15:30 UTC: its week started on Monday 2026-12-07, the week before on Monday
2026-11-30.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any, Dict, List

import pytest

from services.dashboards.shapes.apply import SHAPED_MAX_BYTES, apply_shape, rows_of
from services.dashboards.shapes.values import cell_of, key_text
from services.dashboards.shapes.errors import ShapeRefused

NOW = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)

ORDERS: List[Dict[str, Any]] = [
    # 2026-12-10 09:00, this week; a total written as text
    {"id": "a", "total": "12.50", "status": "paid", "created_at": "2026-12-10T09:00:00Z",
     "customer": {"country": "IE"}},
    # 2026-12-08 00:00 (a date alone is midnight UTC), this week
    {"id": "b", "total": 30, "status": "paid", "created_at": "2026-12-08", "customer": {"country": "GB"}},
    # 1,796,601,600 seconds is 2026-12-07 00:00, the very start of this week
    {"id": "c", "total": 7.25, "status": "refunded", "created_at": 1796601600, "customer": {"country": "IE"}},
    # 2026-12-03 23:59:59, last week; a total that is not a number
    {"id": "d", "total": "n/a", "status": "paid", "created_at": "2026-12-03T23:59:59+00:00",
     "customer": {"country": "IE"}},
    # 1,796,083,200,000 is over 100,000,000,000, so milliseconds: 2026-12-01 00:00, last week
    {"id": "e", "total": 20, "status": "paid", "created_at": 1796083200000, "customer": {"country": "GB"}},
    # no total and no date
    {"id": "f", "status": "pending", "created_at": "not a date", "customer": {"country": "FR"}},
]
ANSWER = {"orders": ORDERS, "next_cursor": None}
EMPTY = {"orders": []}
COLUMNS = [{"key": "order", "field": "/id"}, {"key": "total", "field": "/total"},
           {"key": "country", "field": "/customer/country"}, {"key": "customer", "field": "/customer"}]


def _apply(shape: Dict[str, Any], answer: Any = None, now: datetime = NOW) -> Dict[str, Any]:
    return apply_shape(shape, ANSWER if answer is None else answer, now=now)


def _refused(shape: Dict[str, Any], answer: Any) -> str:
    with pytest.raises(ShapeRefused) as refused:
        apply_shape(shape, answer, now=NOW)
    return refused.value.message


def _dated(*moments: str) -> Dict[str, Any]:
    return {"rows": [{"at": moment} for moment in moments]}


def _series(bucket: str, agg: str = "count", field: str = "") -> Dict[str, Any]:
    y = {"agg": agg, "field": field} if field else {"agg": agg}
    return {"kind": "series", "rows": "/orders", "x": {"field": "/created_at", "bucket": bucket}, "y": y}


# --------------------------------------------------------------------------- value


def test_value_gives_the_value_at_its_field():
    assert _apply({"kind": "value", "field": "/stats/total_tasks"}, {"stats": {"total_tasks": 42}}) == {"value": 42}
    assert _apply({"kind": "value", "field": "/x"}, {"x": "12.50"}) == {"value": "12.50"}
    assert _apply({"kind": "value", "field": "/x"}, {"x": 3.14159265}) == {"value": 3.141593}
    assert _apply({"kind": "value", "field": "/x"}, {"x": False}) == {"value": False}
    assert _apply({"kind": "value", "field": ""}, 5) == {"value": 5}
    assert _apply({"kind": "value", "field": "/items/1"}, {"items": ["a", "b"]}) == {"value": "b"}


def test_value_of_a_missing_field_or_an_empty_answer_is_nothing():
    assert _apply({"kind": "value", "field": "/stats/total_tasks"}, {"stats": {}}) == {"value": None}
    assert _apply({"kind": "value", "field": "/stats/total_tasks"}, {}) == {"value": None}
    assert _apply({"kind": "value", "field": "/items/2"}, {"items": ["a", "b"]}) == {"value": None}
    assert _apply({"kind": "value", "field": "/x"}, {"x": float("nan")}) == {"value": None}


def test_value_of_an_object_or_a_list_is_refused_without_its_contents():
    assert _refused({"kind": "value", "field": "/stats"}, {"stats": {"secret": "x"}}) == (
        "The answer has an object at \"/stats\": a value shape shows one text, number, true or false, so point its "
        "\"field\" at one.")
    assert _refused({"kind": "value", "field": "/items"}, {"items": ["x"]}).startswith(
        "The answer has a list at \"/items\":")


# --------------------------------------------------------------------------- count, sum, avg, min, max


@pytest.mark.parametrize("kind, value", [("count", 6), ("sum", 69.75), ("avg", 17.4375), ("min", 7.25), ("max", 30)])
def test_the_five_numbers_over_the_orders(kind, value):
    # The totals that are numbers: 12.5 (text), 30, 7.25 and 20; "n/a" and the missing one are skipped.
    shape = {"kind": kind, "rows": "/orders"} if kind == "count" else {"kind": kind, "rows": "/orders",
                                                                        "field": "/total"}
    assert _apply(shape) == {"value": value}


@pytest.mark.parametrize("kind, value", [("count", 0), ("sum", 0), ("avg", None), ("min", None), ("max", None)])
def test_the_five_numbers_of_an_empty_answer(kind, value):
    shape = {"kind": kind, "rows": "/orders"} if kind == "count" else {"kind": kind, "rows": "/orders",
                                                                        "field": "/total"}
    assert _apply(shape, EMPTY) == {"value": value}


@pytest.mark.parametrize("kind, value", [("sum", 0), ("avg", None), ("min", None), ("max", None)])
def test_a_missing_field_is_skipped_in_every_row(kind, value):
    assert _apply({"kind": kind, "rows": "/orders", "field": "/no_such_field"}) == {"value": value}


def test_text_that_holds_a_number_counts_and_nothing_else_does():
    # "1,00" groups no three digits, so it is not a number (test_prd300_numbers_said pins the formats that are).
    rows = {"rows": [{"v": " 1e3 "}, {"v": "1,00"}, {"v": True}, {"v": "nan"}, {"v": float("nan")},
                     {"v": float("inf")}, {"v": "-2.5"}, {"v": None}, {"v": [1]}]}
    # 1000.0 and -2.5 are the only numbers.
    assert _apply({"kind": "sum", "rows": "/rows", "field": "/v"}, rows) == {"value": 997.5}
    assert _apply({"kind": "avg", "rows": "/rows", "field": "/v"}, rows) == {"value": 498.75}
    assert _apply({"kind": "min", "rows": "/rows", "field": "/v"}, rows) == {"value": -2.5}


def test_a_result_is_rounded_to_six_places_and_an_overflow_is_nothing():
    assert _apply({"kind": "sum", "rows": "", "field": "/v"}, [{"v": 0.1}, {"v": 0.2}]) == {"value": 0.3}
    assert _apply({"kind": "avg", "rows": "", "field": "/v"}, [{"v": 10 ** 400}, {"v": 1}]) == {"value": None}


def test_rows_at_the_empty_pointer_are_the_whole_answer():
    assert _apply({"kind": "count", "rows": ""}, [1, 2, 3]) == {"value": 3}


# --------------------------------------------------------------------------- where


@pytest.mark.parametrize("tests, count", [
    ([{"field": "/status", "is": "paid"}], 4),
    ([{"field": "/total", "is": 12.5}], 1),                 # "12.50" holds 12.5
    ([{"field": "/total", "is": "30"}], 1),                 # 30 is the number "30" holds
    ([{"field": "/no_such_field", "is": "paid"}], 0),
    ([{"field": "/created_at", "after": {"time": "start_of_week"}}], 3),     # a, b and c (at the very start)
    ([{"field": "/created_at", "before": {"time": "start_of_week"}}], 2),    # d and e; f has no date
    ([{"field": "/created_at", "before": {"time": "start_of_day"}}], 4),     # b, c, d and e
    ([{"field": "/created_at", "after": {"time": "start_of_week", "offset_days": -7}},
      {"field": "/created_at", "before": {"time": "start_of_week"}}], 2),    # d and e
    ([{"field": "/status", "is": "paid"}, {"field": "/created_at", "after": {"time": "start_of_week"}}], 2),
])
def test_where_keeps_the_rows_for_which_every_test_holds(tests, count):
    assert _apply({"kind": "count", "rows": "/orders", "where": tests}) == {"value": count}


@pytest.mark.parametrize("wanted, count", [(True, 1), (False, 1), (1, 1), ("true", 1)])
def test_is_compares_a_boolean_only_with_a_boolean(wanted, count):
    rows = {"rows": [{"paid": True}, {"paid": "true"}, {"paid": 1}, {"paid": False}]}
    assert _apply({"kind": "count", "rows": "/rows", "where": [{"field": "/paid", "is": wanted}]}, rows) == {
        "value": count}


def test_where_then_sum():
    shape = {"kind": "sum", "rows": "/orders", "field": "/total",
             "where": [{"field": "/status", "is": "paid"}, {"field": "/created_at", "after": {"time": "start_of_week"}}]}
    assert _apply(shape) == {"value": 42.5}


# --------------------------------------------------------------------------- compare


@pytest.mark.parametrize("kind, data", [
    ("count", {"value": 3, "previous": 1, "change": 2}),
    ("sum", {"value": 49.75, "previous": 20, "change": 29.75}),
    ("avg", {"value": 16.583333, "previous": 20.0, "change": -3.416667}),
    ("min", {"value": 7.25, "previous": 20, "change": -12.75}),
    ("max", {"value": 30, "previous": 20, "change": 10}),
])
def test_compare_by_week_splits_this_week_from_the_one_before(kind, data):
    # This week to Thursday 15:30: a, b, c (12.5, 30, 7.25). The week before to Thursday 15:30: e (20); d, on
    # Thursday at 23:59:59, is past that stretch (and its "n/a" is not counted anyway). f has no date.
    shape = {"kind": kind, "rows": "/orders", "compare": {"field": "/created_at", "bucket": "week"}}
    if kind != "count":
        shape["field"] = "/total"
    assert _apply(shape) == data


def test_compare_by_day_gives_nothing_for_a_change_from_nothing():
    compare = {"field": "/created_at", "bucket": "day"}
    assert _apply({"kind": "count", "rows": "/orders", "compare": compare}) == {"value": 1, "previous": 0, "change": 1}
    assert _apply({"kind": "sum", "rows": "/orders", "field": "/total", "compare": compare}) == {
        "value": 12.5, "previous": 0, "change": 12.5}
    assert _apply({"kind": "max", "rows": "/orders", "field": "/total", "compare": compare}) == {
        "value": 12.5, "previous": None, "change": None}


def test_compare_by_month_and_by_hour():
    assert _apply({"kind": "count", "rows": "/orders", "compare": {"field": "/created_at", "bucket": "month"}}) == {
        "value": 5, "previous": 0, "change": 5}
    hours = _dated("2026-12-10T15:05:00Z", "2026-12-10T15:59:59Z", "2026-12-10T14:00:00Z", "2026-12-10T16:00:00Z",
                   "2026-12-10T13:59:59Z")
    # 15:00 to 15:30: 15:05 (15:59:59 and 16:00 are after now); 14:00 to 14:30: 14:00.
    assert _apply({"kind": "count", "rows": "/rows", "compare": {"field": "/at", "bucket": "hour"}}, hours) == {
        "value": 1, "previous": 1, "change": 0}


def test_compare_by_month_in_january_reaches_back_to_december():
    january = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)
    # January to the 5th at 12:00 against December to the 5th at 12:00: the 3rd is in it, the 15th would not be.
    rows = _dated("2026-12-03", "2027-01-02", "2027-01-03T08:00:00Z", "2026-11-30", "2026-12-15")
    assert _apply({"kind": "count", "rows": "/rows", "compare": {"field": "/at", "bucket": "month"}}, rows,
                  january) == {"value": 2, "previous": 1, "change": 1}


def test_compare_after_where_and_on_an_empty_answer():
    compare = {"field": "/created_at", "bucket": "week"}
    assert _apply({"kind": "count", "rows": "/orders", "where": [{"field": "/status", "is": "paid"}],
                   "compare": compare}) == {"value": 2, "previous": 1, "change": 1}
    assert _apply({"kind": "count", "rows": "/orders", "compare": compare}, EMPTY) == {
        "value": 0, "previous": 0, "change": 0}


# --------------------------------------------------------------------------- series


def test_series_by_day_fills_the_empty_days_with_zero_for_count_and_sum():
    days = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06", "2026-12-07",
            "2026-12-08", "2026-12-09", "2026-12-10"]
    counts = [1, 0, 1, 0, 0, 0, 1, 1, 0, 1]
    sums = [20, 0, 0, 0, 0, 0, 7.25, 30, 0, 12.5]
    averages = [20.0, None, None, None, None, None, 7.25, 30.0, None, 12.5]

    assert _apply(_series("day")) == {"points": [{"x": x, "y": y} for x, y in zip(days, counts)]}
    assert _apply(_series("day", "sum", "/total")) == {"points": [{"x": x, "y": y} for x, y in zip(days, sums)]}
    assert _apply(_series("day", "avg", "/total")) == {"points": [{"x": x, "y": y} for x, y in zip(days, averages)]}


def test_series_by_week_with_a_week_that_crosses_a_month():
    # The week of Monday 2026-11-30 runs to Sunday 2026-12-06: d and e. The week of 2026-12-07: a, b and c.
    assert _apply(_series("week")) == {"points": [{"x": "2026-11-30", "y": 2}, {"x": "2026-12-07", "y": 3}]}


def test_series_by_week_with_a_week_that_crosses_a_year():
    rows = _dated("2026-12-28", "2026-12-31T12:00:00Z", "2027-01-02", "2027-01-04T00:00:00Z")
    shape = {"kind": "series", "rows": "/rows", "x": {"field": "/at", "bucket": "week"}, "y": {"agg": "count"}}
    assert _apply(shape, rows, datetime(2027, 1, 4, 12, tzinfo=timezone.utc)) == {
        "points": [{"x": "2026-12-28", "y": 3}, {"x": "2027-01-04", "y": 1}]}


def test_series_by_month_fills_an_empty_month_and_crosses_a_year():
    shape = {"kind": "series", "rows": "/rows", "x": {"field": "/at", "bucket": "month"}, "y": {"agg": "count"}}
    year_end = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    assert _apply(shape, _dated("2026-10-15", "2026-12-01T00:00:00Z", "2026-12-31T23:59:59Z"), year_end) == {"points": [
        {"x": "2026-10-01", "y": 1}, {"x": "2026-11-01", "y": 0}, {"x": "2026-12-01", "y": 2}]}
    february = datetime(2027, 2, 1, 9, tzinfo=timezone.utc)
    assert _apply(shape, _dated("2026-12-15", "2027-02-01"), february) == {"points": [
        {"x": "2026-12-01", "y": 1}, {"x": "2027-01-01", "y": 0}, {"x": "2027-02-01", "y": 1}]}


def test_series_by_hour_in_utc_and_across_midnight():
    shape = {"kind": "series", "rows": "/rows", "x": {"field": "/at", "bucket": "hour"}, "y": {"agg": "count"}}
    # 15:45 at UTC+2 is 13:45 UTC.
    assert _apply(shape, _dated("2026-12-10T13:10:00Z", "2026-12-10T15:45:00+02:00", "2026-12-10T15:00:00Z")) == {
        "points": [{"x": "2026-12-10T13:00:00Z", "y": 2}, {"x": "2026-12-10T14:00:00Z", "y": 0},
                   {"x": "2026-12-10T15:00:00Z", "y": 1}]}
    after_midnight = datetime(2026, 12, 11, 0, 30, tzinfo=timezone.utc)
    assert _apply(shape, _dated("2026-12-10T23:30:00Z", "2026-12-11T00:10:00Z"), after_midnight) == {
        "points": [{"x": "2026-12-10T23:00:00Z", "y": 1}, {"x": "2026-12-11T00:00:00Z", "y": 1}]}


def test_series_keeps_the_newest_366_points():
    shape = {"kind": "series", "rows": "/rows", "x": {"field": "/at", "bucket": "day"}, "y": {"agg": "count"}}

    points = _apply(shape, _dated("2025-01-01", "2026-12-10"))["points"]

    # 709 days from 2025-01-01 to 2026-12-10; the newest 366 run from 2025-12-10.
    assert len(points) == 366
    assert points[0] == {"x": "2025-12-10", "y": 0}
    assert points[-1] == {"x": "2026-12-10", "y": 1}
    assert sum(point["y"] for point in points) == 1


def test_series_of_an_empty_answer_or_a_missing_field_has_no_points():
    assert _apply(_series("day"), EMPTY) == {"points": []}
    missing = {"kind": "series", "rows": "/orders", "x": {"field": "/shipped_at", "bucket": "day"},
               "y": {"agg": "count"}}
    assert _apply(missing) == {"points": []}


def test_series_without_a_bucket_groups_by_the_value_as_text():
    shape = {"kind": "series", "rows": "/orders", "x": {"field": "/status"}, "y": {"agg": "count"}}
    assert _apply(shape) == {"points": [{"x": "paid", "y": 4}, {"x": "pending", "y": 1}, {"x": "refunded", "y": 1}]}

    rows = {"rows": [{"k": 3}, {"k": "10"}, {"k": 2}, {"k": "abc"}, {"k": 2.0}, {"k": True}, {"k": None},
                     {"k": {"o": 1}}, {}]}
    keyed = {"kind": "series", "rows": "/rows", "x": {"field": "/k"}, "y": {"agg": "count"}}
    assert _apply(keyed, rows) == {"points": [{"x": "2", "y": 2}, {"x": "3", "y": 1}, {"x": "10", "y": 1},
                                              {"x": "abc", "y": 1}, {"x": "true", "y": 1}]}


# --------------------------------------------------------------------------- top


def test_top_gives_the_largest_first_cut_at_its_limit():
    # IE: 12.5 + 7.25 ("n/a" skipped) = 19.75; GB: 30 + 20 = 50; FR: no number, so 0.
    shape = {"kind": "top", "rows": "/orders", "by": "/customer/country", "y": {"agg": "sum", "field": "/total"},
             "limit": 2}
    assert _apply(shape) == {"rows": [{"key": "GB", "value": 50}, {"key": "IE", "value": 19.75}]}


def test_top_puts_nothing_last_and_breaks_ties_by_key():
    avg = {"kind": "top", "rows": "/orders", "by": "/customer/country", "y": {"agg": "avg", "field": "/total"},
           "limit": 5}
    assert _apply(avg) == {"rows": [{"key": "GB", "value": 25.0}, {"key": "IE", "value": 9.875},
                                    {"key": "FR", "value": None}]}
    count = {"kind": "top", "rows": "/orders", "by": "/status", "y": {"agg": "count"}, "limit": 3}
    assert _apply(count) == {"rows": [{"key": "paid", "value": 4}, {"key": "pending", "value": 1},
                                      {"key": "refunded", "value": 1}]}


def test_top_leaves_out_rows_without_a_key_and_follows_where():
    rows = {"rows": [{"c": "x"}, {"c": "x"}, {}, {"c": None}, {"c": ["l"]}]}
    assert _apply({"kind": "top", "rows": "/rows", "by": "/c", "y": {"agg": "count"}, "limit": 5}, rows) == {
        "rows": [{"key": "x", "value": 2}]}
    paid = {"kind": "top", "rows": "/orders", "by": "/customer/country", "y": {"agg": "count"}, "limit": 5,
            "where": [{"field": "/status", "is": "paid"}]}
    assert _apply(paid) == {"rows": [{"key": "GB", "value": 2}, {"key": "IE", "value": 2}]}
    assert _apply({"kind": "top", "rows": "/orders", "by": "/status", "y": {"agg": "count"}, "limit": 5},
                  EMPTY) == {"rows": []}


# --------------------------------------------------------------------------- table


def test_table_gives_a_cell_for_each_column_and_the_total_before_the_limit():
    assert _apply({"kind": "table", "rows": "/orders", "columns": COLUMNS, "limit": 2}) == {"rows": [
        {"order": "a", "total": "12.50", "country": "IE", "customer": None},
        {"order": "b", "total": 30, "country": "GB", "customer": None}], "total": 6}


def test_table_sorts_numbers_as_numbers_then_text_then_nothing():
    desc = {"kind": "table", "rows": "/orders", "columns": COLUMNS[:2], "limit": 3,
            "sort": {"by": "total", "order": "desc"}}
    assert _apply(desc) == {"rows": [{"order": "b", "total": 30}, {"order": "e", "total": 20},
                                     {"order": "a", "total": "12.50"}], "total": 6}
    asc = {**desc, "limit": 50, "sort": {"by": "total", "order": "asc"}}
    assert [row["order"] for row in _apply(asc)["rows"]] == ["c", "a", "e", "b", "d", "f"]


def test_table_after_where_and_ties_keep_their_order():
    paid = {"kind": "table", "rows": "/orders", "columns": COLUMNS[:2], "limit": 10,
            "sort": {"by": "total", "order": "asc"}, "where": [{"field": "/status", "is": "paid"}]}
    shaped = _apply(paid)
    assert [row["order"] for row in shaped["rows"]] == ["a", "e", "b", "d"]
    assert shaped["total"] == 4

    rows = {"rows": [{"id": 1, "g": "b"}, {"id": 2, "g": "a"}, {"id": 3, "g": "b"}]}
    ties = {"kind": "table", "rows": "/rows", "columns": [{"key": "id", "field": "/id"}, {"key": "g", "field": "/g"}],
            "limit": 5, "sort": {"by": "g", "order": "desc"}}
    assert [row["id"] for row in _apply(ties, rows)["rows"]] == [1, 3, 2]


def test_a_cell_is_text_cut_at_500_a_number_a_boolean_or_nothing():
    rows = {"rows": [{"v": "x" * 600}, {"v": [1]}, {"v": {"a": 1}}, {"v": True}, {"v": 2.1234567}, {"v": None}, {}]}
    shaped = _apply({"kind": "table", "rows": "/rows", "columns": [{"key": "v", "field": "/v"}], "limit": 10}, rows)
    assert shaped == {"rows": [{"v": "x" * 500}, {"v": None}, {"v": None}, {"v": True}, {"v": 2.123457},
                               {"v": None}, {"v": None}], "total": 7}


def test_table_of_an_empty_answer():
    assert _apply({"kind": "table", "rows": "/orders", "columns": COLUMNS, "limit": 5}, EMPTY) == {
        "rows": [], "total": 0}


# --------------------------------------------------------------------------- rows_of, the cap, the rules


def test_rows_of_is_the_list_at_rows_or_none_for_a_value():
    rows = rows_of({"kind": "count", "rows": "/orders"}, ANSWER)
    assert rows == ORDERS and rows is not ORDERS
    assert rows_of({"kind": "value", "field": "/x"}, ANSWER) is None


@pytest.mark.parametrize("answer, found", [({}, "nothing"), ({"orders": {"a": 1}}, "an object"),
                                           ({"orders": None}, "nothing (null)"), ({"orders": "x"}, "text")])
def test_rows_that_find_no_list_are_refused_naming_the_pointer(answer, found):
    message = (f"The answer has {found} at \"/orders\", where the shape's \"rows\" looks for the list of rows: point "
               "\"rows\" at a list in the answer.")
    with pytest.raises(ShapeRefused) as refused:
        rows_of({"kind": "count", "rows": "/orders"}, answer)
    assert refused.value.message == message
    assert _refused({"kind": "count", "rows": "/orders"}, answer) == message


def test_the_shaped_data_is_at_most_64_kib_to_the_byte():
    # {"value":"…"} is 12 bytes around the text: 65,524 characters make exactly 65,536 bytes.
    assert SHAPED_MAX_BYTES == 65536
    assert _apply({"kind": "value", "field": "/x"}, {"x": "y" * 65524}) == {"value": "y" * 65524}
    assert _refused({"kind": "value", "field": "/x"}, {"x": "y" * 65525}) == (
        "The shaped data is over 64 KiB: lower the shape's \"limit\" or narrow the feed with \"where\" or the "
        "action's own parameters.")


def test_a_wide_table_over_the_cap_is_refused():
    columns = [{"key": f"col_{letter}", "field": "/text"} for letter in "abcdefgh"]
    rows = {"rows": [{"text": "z" * 500} for _ in range(50)]}
    with pytest.raises(ShapeRefused) as refused:
        apply_shape({"kind": "table", "rows": "/rows", "columns": columns, "limit": 50}, rows, now=NOW)
    assert refused.value.message.startswith("The shaped data is over 64 KiB")


def test_a_shape_that_breaks_the_rules_is_refused_when_applied():
    assert _refused({"kind": "median", "rows": "/orders"}, ANSWER).startswith(
        "the shape: the shape's kind is \"median\"")
    assert _refused({"kind": "count", "rows": "/orders", "filter": "x"}, ANSWER).startswith(
        "the shape: the count shape has the key \"filter\"")


def test_nothing_given_is_changed():
    answer = copy.deepcopy(ANSWER)
    shape = {"kind": "table", "rows": "/orders", "columns": COLUMNS, "limit": 3, "sort": {"by": "total", "order": "asc"},
             "where": [{"field": "/created_at", "after": {"time": "start_of_week", "offset_days": -7}}]}
    shape_before = copy.deepcopy(shape)

    apply_shape(shape, answer, now=NOW)

    assert answer == ANSWER and shape == shape_before


def test_a_nul_character_from_an_app_never_reaches_a_cell_or_a_key():
    # Postgres JSONB cannot store a NUL, so a stored feed with one would fail to save.
    assert cell_of("Acme\x00 Ltd") == "Acme Ltd" and key_text("Acme\x00 Ltd") == "Acme Ltd"
    shape = {"kind": "table", "rows": "/rows", "columns": [{"key": "name", "field": "/name"}], "limit": 5}
    data = apply_shape(shape, {"rows": [{"name": "a\x00b"}]}, now=NOW)
    assert data == {"rows": [{"name": "ab"}], "total": 1}
