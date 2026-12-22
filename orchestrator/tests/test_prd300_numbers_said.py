"""PRD-300, the 22 Dec review's package 3, "Numbers that are right, or say they're not": the shapes. Pure.

* **Numbers written as text** (``values.number_of``): thousands grouped by commas or spaces, a currency sign or a
  known code before or after, a percent sign after and an accounting negative in brackets are read; anything that
  could be read two ways is not, and the length cap still holds.
* **Rows not counted**: a sum, avg, min or max (and the ``y`` of a top, a series and a grid) says how many rows had a
  field that is there but is not a number; a missing or null field is not one of them, and a count or a table counts
  none. A table sorts the new formats as numbers.
* **Rows dated in the future**: a series with a dated bucket and a grid with dated columns keep rows dated after now
  when their buckets fit, and leave them out, saying how many, only when they would push the real points past the
  cap (one row dated 2099); a compare ends at now by itself, and a trend keeps them.
* **Like with like**: a compare counts the bucket before only up to the same time into it as now is into its own.
* **A NUL in a value**: cleaned out, as a key's and a cell's are.

Every expected value is worked out by hand and written as a literal.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from services.dashboards.shapes.aggregate import uncounted
from services.dashboards.shapes.apply import Shaped, apply_shape, counted_field, shaped_answer
from services.dashboards.shapes.check import checked_shape
from services.dashboards.shapes.filters import same_value
from services.dashboards.shapes.table import sorted_rows
from services.dashboards.shapes.values import NUMBER_TEXT_MAX_CHARS, number_of

NOW = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)        # a Thursday
MONDAY_NINE = datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc)


def _noted(shape, answer, now=NOW) -> Shaped:
    return shaped_answer(shape, answer, now=now)


# --------------------------------------------------------------------------- numbers written as text


@pytest.mark.parametrize("text, number", [
    ("1,200.00", 1200.0), ("1,200", 1200), ("1 200", 1200), ("1\u00a0200", 1200), ("12,345,678", 12345678),
    ("$1,200", 1200), ("€5", 5), ("£3.50", 3.5), ("5 EUR", 5), ("USD 1,200.50", 1200.5), ("5€", 5), ("EUR5", 5),
    ("12%", 12), ("12 %", 12), ("0.5%", 0.5), ("+12%", 12),
    ("(300)", -300), ("($1,200.50)", -1200.5), ("(1 200)", -1200),
    ("-$5", -5), ("$-5", -5), ("USD -5", -5),
    (" 7 ", 7), ("12.50", 12.5), ("1e3", 1000.0),                 # the plain forms read as before
])
def test_a_figure_as_people_write_it_is_a_number(text, number):
    assert number_of(text) == number
    assert type(number_of(text)) is type(number)


@pytest.mark.parametrize("text", [
    "1,5", "1,20", "12,34", "1,2345", "1234,567", "12,345,6", "1.200,50", "1,200 300", "1 200,300", "EUR 1 200,00",
    "$5%", "5 EUR%", "$5 EUR", "(-3)", "-(5)", "(5", "5)", "--5", "+-5", "-$-5",
    "ABC 5", "5 KG", "5 PCS", "$1e3", "1e3%", "$", "%", "()", "n/a", "five", "$.5",
    "0,500", "007 123", "€1.234", "1.200 €", "EUR 2.500",          # thousands written with a point, or a leading 0
])
def test_anything_that_could_be_read_two_ways_is_not_a_number(text):
    assert number_of(text) is None


def test_an_is_test_compares_plain_numbers_only():
    assert same_value("5", 5) and same_value(" 5.0 ", 5)
    assert not same_value("5%", 5) and not same_value("$5", 5) and not same_value("1,000", 1000)
    assert same_value("5%", "5%")


def test_the_length_cap_holds_for_a_figure_as_for_plain_digits():
    grouped = ",".join(["100"] * 20)        # 79 characters of grouped digits
    assert len(grouped) > NUMBER_TEXT_MAX_CHARS and number_of(grouped) is None
    assert number_of("$" + "1" * (NUMBER_TEXT_MAX_CHARS - 1)) == int("1" * (NUMBER_TEXT_MAX_CHARS - 1))


def test_a_figure_with_a_currency_or_a_percent_sums_and_compares():
    rows = {"rows": [{"v": "$1,200.00"}, {"v": "(200)"}, {"v": "12%"}]}
    assert apply_shape({"kind": "sum", "rows": "/rows", "field": "/v"}, rows, now=NOW) == {"value": 1012.0}
    # where is stays strict: a figure written with a currency matches its own text, not the plain number.
    assert apply_shape({"kind": "count", "rows": "/rows", "where": [{"field": "/v", "is": "$1,200.00"}]}, rows,
                       now=NOW) == {"value": 1}
    assert apply_shape({"kind": "count", "rows": "/rows", "where": [{"field": "/v", "is": 1200}]}, rows,
                       now=NOW) == {"value": 0}


def test_a_table_sorts_the_new_forms_as_numbers():
    rows = [{"t": "300"}, {"t": "$1,200"}, {"t": "(50)"}, {"t": "n/a"}, {"t": None}]
    assert [row["t"] for row in sorted_rows(rows, "t", "desc")] == ["$1,200", "300", "(50)", "n/a", None]


# --------------------------------------------------------------------------- rows not counted

ROWS = {"rows": [{"k": "a", "v": "12"}, {"k": "a", "v": "n/a"}, {"k": "b", "v": None}, {"k": "b"},
                 {"k": "b", "v": "$1,200.50"}, {"k": "c", "v": [1]}, {"k": "c", "v": True}]}


@pytest.mark.parametrize("kind, value", [("sum", 1212.5), ("avg", 606.25), ("min", 12), ("max", 1200.5)])
def test_an_aggregate_counts_the_rows_whose_field_is_not_a_number(kind, value):
    # "n/a", a list and true are there and are not numbers: 3 not counted. The null and the missing one are empty.
    noted = _noted({"kind": kind, "rows": "/rows", "field": "/v"}, ROWS)
    assert (noted.data, noted.not_counted, noted.future) == ({"value": value}, 3, 0)


def test_a_count_and_a_table_count_nothing_and_a_missing_field_is_never_not_counted():
    assert _noted({"kind": "count", "rows": "/rows"}, ROWS).not_counted == 0
    table = {"kind": "table", "rows": "/rows", "columns": [{"key": "v", "field": "/v"}], "limit": 10}
    assert _noted(table, ROWS).not_counted == 0
    assert _noted({"kind": "sum", "rows": "/rows", "field": "/nothing_here"}, ROWS).not_counted == 0
    assert uncounted(ROWS["rows"], None) == 0


def test_the_y_of_a_top_a_series_and_a_grid_counts_the_same_rows():
    top = {"kind": "top", "rows": "/rows", "by": "/k", "y": {"agg": "sum", "field": "/v"}, "limit": 5}
    noted = _noted(top, ROWS)
    assert noted.data == {"rows": [{"key": "b", "value": 1200.5}, {"key": "a", "value": 12}, {"key": "c", "value": 0}]}
    assert noted.not_counted == 3
    series = {"kind": "series", "rows": "/rows", "x": {"field": "/k"}, "y": {"agg": "max", "field": "/v"}}
    assert _noted(series, ROWS).not_counted == 3
    grid = {"kind": "grid", "rows": "/rows", "x": {"field": "/k"}, "group": {"field": "/k"},
            "y": {"agg": "avg", "field": "/v"}}
    assert _noted(grid, ROWS).not_counted == 3
    assert _noted({**top, "y": {"agg": "count"}}, ROWS).not_counted == 0


def test_the_field_an_aggregate_reads_is_named_by_kind():
    def field(shape):
        return counted_field(checked_shape(shape, where="w"))

    assert field({"kind": "sum", "rows": "/r", "field": "/v"}) == "/v"
    assert field({"kind": "count", "rows": "/r"}) is None
    assert field({"kind": "top", "rows": "/r", "by": "/k", "y": {"agg": "min", "field": "/v"}, "limit": 3}) == "/v"
    assert field({"kind": "series", "rows": "/r", "x": {"field": "/k"}, "y": {"agg": "count"}}) is None
    assert field({"kind": "pairs", "rows": "/r", "x": {"field": "/a"}, "y": {"field": "/b"}}) is None
    assert field({"kind": "value", "field": "/v"}) is None


# --------------------------------------------------------------------------- rows dated in the future


def _dated(*moments):
    return {"rows": [{"at": moment, "n": 1} for moment in moments]}


DAYS = {"kind": "series", "rows": "/rows", "x": {"field": "/at", "bucket": "day"}, "y": {"agg": "count"}}


def test_one_row_dated_2099_no_longer_pushes_the_real_points_off_a_series():
    noted = _noted(DAYS, _dated("2026-12-08T10:00:00Z", "2026-12-10T09:00:00Z", "2099-01-01T00:00:00Z"))
    assert noted.data == {"points": [{"x": "2026-12-08", "y": 1}, {"x": "2026-12-09", "y": 0},
                                     {"x": "2026-12-10", "y": 1}]}
    assert noted.future == 1


def test_rows_ahead_are_kept_when_the_buckets_fit():
    months = {**DAYS, "x": {"field": "/at", "bucket": "month"}}
    renewals = _noted(months, _dated("2026-11-20", "2027-02-01"))
    assert (renewals.data, renewals.future) == ({"points": [
        {"x": "2026-11-01", "y": 1}, {"x": "2026-12-01", "y": 0}, {"x": "2027-01-01", "y": 0},
        {"x": "2027-02-01", "y": 1}]}, 0)
    today = _noted(DAYS, _dated("2026-12-10T15:30:00Z", "2026-12-10T15:30:01Z"))
    assert (today.data, today.future) == ({"points": [{"x": "2026-12-10", "y": 2}]}, 0)


def test_a_grids_dated_columns_leave_out_rows_that_would_push_the_real_ones_off():
    grid = {"kind": "grid", "rows": "/rows", "x": {"field": "/at", "bucket": "day"}, "group": {"field": "/n"},
            "y": {"agg": "count"}}
    noted = _noted(grid, _dated("2026-12-09", "2026-12-10T09:00:00Z", "2099-01-01"))
    assert noted.future == 1
    assert {point["x"] for point in noted.data["points"]} == {"2026-12-09", "2026-12-10"}


def test_a_compare_ends_at_now_by_itself_and_a_trend_keeps_rows_ahead():
    answer = _dated("2026-12-09T10:00:00Z", "2026-12-10T18:00:00Z", "2027-03-01", "not a date")
    compared = _noted({"kind": "count", "rows": "/rows", "compare": {"field": "/at", "bucket": "week"}}, answer)
    assert (compared.data, compared.future) == ({"value": 1, "previous": 0, "change": 1}, 0)
    trended = _noted({"kind": "sum", "rows": "/rows", "field": "/n", "trend": {"field": "/at", "bucket": "day"}},
                     answer)
    # The figure counts every row; the trend's days end with today's, which holds the row at 18:00.
    assert (trended.data["value"], trended.data["trend"][-2:], trended.future) == (
        4, [{"x": "2026-12-09", "y": 1}, {"x": "2026-12-10", "y": 1}], 0)


def test_a_shape_that_buckets_nothing_by_time_keeps_future_rows():
    answer = _dated("2099-01-01", "2026-12-09")
    assert _noted({"kind": "count", "rows": "/rows"}, answer) == Shaped({"value": 2}, 0, 0)
    keyed = {"kind": "series", "rows": "/rows", "x": {"field": "/at"}, "y": {"agg": "count"}}
    assert _noted(keyed, answer).future == 0


# --------------------------------------------------------------------------- like with like


WEEKS = {"kind": "count", "rows": "/rows", "compare": {"field": "/at", "bucket": "week"}}


def test_monday_at_nine_compares_with_last_monday_from_midnight_to_nine():
    answer = _dated("2026-12-07T08:30:00Z", "2026-12-07T09:00:00Z",        # this week, to now: both
                    "2026-11-30T00:00:00Z", "2026-11-30T09:00:00Z",        # last week, to the same time: both
                    "2026-11-30T09:00:01Z", "2026-12-02T12:00:00Z", "2026-12-06T23:00:00Z")  # past it: none
    assert apply_shape(WEEKS, answer, now=MONDAY_NINE) == {"value": 2, "previous": 2, "change": 0}


def test_a_long_month_compares_with_the_whole_of_a_short_one_and_no_more():
    march_end = datetime(2027, 3, 31, 12, tzinfo=timezone.utc)
    months = {**WEEKS, "compare": {"field": "/at", "bucket": "month"}}
    answer = _dated("2027-02-01T00:00:00Z", "2027-02-28T23:00:00Z", "2027-03-01T00:00:00Z", "2027-03-31T11:00:00Z")
    assert apply_shape(months, answer, now=march_end) == {"value": 2, "previous": 2, "change": 0}


def test_a_day_compares_the_same_hours_of_yesterday():
    days = {**WEEKS, "compare": {"field": "/at", "bucket": "day"}}
    answer = _dated("2026-12-10T08:00:00Z", "2026-12-09T15:00:00Z", "2026-12-09T16:00:00Z", "2026-12-09T23:59:00Z")
    assert apply_shape(days, answer, now=NOW) == {"value": 1, "previous": 1, "change": 0}


# --------------------------------------------------------------------------- a NUL in a value


def test_a_value_loses_its_nul_characters_as_a_key_and_a_cell_do():
    assert apply_shape({"kind": "value", "field": "/note"}, {"note": "a\x00b\x00"}, now=NOW) == {"value": "ab"}
    assert _noted({"kind": "value", "field": "/note"}, {"note": "\x00"}) == Shaped({"value": ""}, 0, 0)
