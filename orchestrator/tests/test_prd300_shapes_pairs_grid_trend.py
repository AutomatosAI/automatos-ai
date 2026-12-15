"""PRD-300 more chart kinds (14 Dec 2026): the ``pairs`` and ``grid`` shapes and a figure's ``trend``. Pure, no
database.

Every expected value is worked out by hand from the rows below. The clock is Thursday 2026-12-10 15:30 UTC.

* The keys: a pairs' x and y take a field alone (a bucket or an agg is refused by name); a grid needs a group, and
  its buckets may be weekday or hour_of_day, never hour_of_day on its group; a trend is {field, bucket} with a dated
  bucket, and only a count, sum, avg, min or max takes one; a series never takes a cyclic bucket.
* pairs: a row without two numbers is skipped, the first 500 points are kept, ``total`` counts them all, a label is
  cut to 64 characters.
* grid: an empty cell is 0 for a count or a sum and left out for an avg; the newest 31 dated columns, every hour of
  the day in order, the last 31 keyed columns; the 12 largest groups; ``total`` is how many groups there are.
* trend: 12 buckets ending with the one that holds now, 0 for a count of none, nothing for an avg of none; beside
  ``compare`` too.
* The outline of the shaped data shows the new keys, and 500 named points stay under the 64 KiB cap: where long
  multibyte labels would not, pairs keeps the points that fit (``total`` unchanged), and a grid's keys are cut to
  64 characters.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest

from services.dashboards.shapes.apply import apply_shape, shaped_keys
from services.dashboards.shapes.check import checked_shape
from services.dashboards.shapes.check_parts import GROUP_BY_HOUR
from services.dashboards.shapes.errors import ShapeRefused
from services.dashboards.shapes.outline import outline_of
from services.dashboards.shapes.size import SHAPED_MAX_BYTES, shaped_size

NOW = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
WHERE = "the feed 'tickets'"

CUSTOMERS: List[Dict[str, Any]] = [
    {"orders": 12, "spent": "340.5", "name": "Corner shop"},
    {"orders": "3", "spent": 20},                       # no name: no label
    {"orders": "n/a", "spent": 5, "name": "Skipped"},   # x is not a number
    {"orders": 4, "name": "Skipped too"},               # no y
    {"orders": True, "spent": 1},                       # true is not a number
]
TICKETS: List[Dict[str, Any]] = [
    {"at": "2026-12-07T09:10:00Z", "status": "open", "amount": 5},     # Monday 09:00
    {"at": "2026-12-07T09:50:00Z", "status": "open", "amount": 3},     # Monday 09:00
    {"at": "2026-12-09T14:00:00Z", "status": "closed", "amount": 2},   # Wednesday 14:00
    {"at": "2026-12-09T14:30:00Z", "status": "open"},                  # Wednesday 14:00, no amount
    {"status": "open", "amount": 9},                                    # no date: in no column
]
PAIRS = {"kind": "pairs", "rows": "/customers", "x": {"field": "/orders"}, "y": {"field": "/spent"},
         "label": "/name"}
BY_DAY_AND_STATUS = {"kind": "grid", "rows": "/tickets", "x": {"field": "/at", "bucket": "day"},
                     "group": {"field": "/status"}, "y": {"agg": "count"}}


def _apply(shape, answer):
    return apply_shape(shape, answer, now=NOW)


def _refused(shape):
    with pytest.raises(ShapeRefused) as refused:
        checked_shape(shape, where=WHERE)
    return refused.value.message


# ── the keys ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("part, value, key", [
    ("x", {"field": "/orders", "bucket": "day"}, "bucket"), ("y", {"agg": "sum", "field": "/spent"}, "agg")])
def test_a_pairs_axis_takes_a_field_alone(part, value, key):
    assert _refused({**PAIRS, part: value}) == (
        f"{WHERE}: the shape's \"{part}\" has the key \"{key}\", which it does not take: it takes field.")


def test_the_shapes_are_checked_into_new_dicts_in_their_keys_order():
    assert list(checked_shape(PAIRS, where=WHERE)) == ["kind", "rows", "x", "y", "label"]
    grid = {"y": {"agg": "count"}, "group": {"field": "/status"}, "x": {"field": "/at"}, "rows": "/t", "kind": "grid"}
    assert list(checked_shape(grid, where=WHERE)) == ["kind", "rows", "x", "group", "y"]
    count = {"kind": "count", "rows": "/t", "trend": {"field": "/at", "bucket": "week"}}
    assert checked_shape(count, where=WHERE) == count


def test_a_grid_needs_its_group_and_a_label_must_be_a_pointer():
    no_group = {key: value for key, value in BY_DAY_AND_STATUS.items() if key != "group"}

    assert _refused(no_group) == f"{WHERE}: the grid shape has no \"group\": it needs kind, rows, x, group and y."
    assert "the shape's \"label\"" in _refused({**PAIRS, "label": "name"})


@pytest.mark.parametrize("x, group", [
    ({"field": "/at", "bucket": "hour_of_day"}, {"field": "/at", "bucket": "weekday"}),
    ({"field": "/at", "bucket": "weekday"}, {"field": "/status"}),
    ({"field": "/at", "bucket": "month"}, {"field": "/at", "bucket": "week"})])
def test_a_grids_buckets_may_be_cyclic(x, group):
    checked_shape({**BY_DAY_AND_STATUS, "x": x, "group": group}, where=WHERE)


def test_a_grid_is_never_grouped_by_the_hour_of_the_day():
    shape = {**BY_DAY_AND_STATUS, "group": {"field": "/at", "bucket": "hour_of_day"}}

    assert _refused(shape) == GROUP_BY_HOUR.format(where=WHERE)


def test_a_series_never_takes_a_cyclic_bucket():
    series = {"kind": "series", "rows": "/t", "x": {"field": "/at", "bucket": "weekday"}, "y": {"agg": "count"}}

    assert "the bucket of the shape's \"x\"" in _refused(series)


@pytest.mark.parametrize("shape, words", [
    ({"kind": "count", "rows": "/t", "trend": {"field": "/at", "bucket": "weekday"}}, "the bucket of the shape's"),
    ({"kind": "count", "rows": "/t", "trend": {"field": "/at"}}, "has no \"bucket\""),
    ({"kind": "series", "rows": "/t", "x": {"field": "/at"}, "y": {"agg": "count"},
      "trend": {"field": "/at", "bucket": "day"}}, "has the key \"trend\""),
    ({"kind": "value", "field": "/v", "trend": {"field": "/at", "bucket": "day"}}, "has the key \"trend\"")])
def test_a_trend_is_a_dated_bucket_on_a_number_shape_only(shape, words):
    assert words in _refused(shape)


# ── pairs ─────────────────────────────────────────────────────────────────────

def test_pairs_keeps_each_row_of_two_numbers_and_counts_them():
    given = copy.deepcopy(CUSTOMERS)

    data = _apply(PAIRS, {"customers": CUSTOMERS})

    assert data == {"points": [{"x": 12, "y": 340.5, "label": "Corner shop"}, {"x": 3, "y": 20}], "total": 2}
    assert CUSTOMERS == given


def test_pairs_keeps_the_first_500_and_cuts_a_label_to_64_characters():
    rows = [{"orders": n, "spent": n * 2, "name": "z" * 100} for n in range(600)]

    data = _apply(PAIRS, {"customers": rows})

    assert len(data["points"]) == 500 and data["total"] == 600
    assert data["points"][0] == {"x": 0, "y": 0, "label": "z" * 64} and data["points"][-1]["x"] == 499


def test_500_named_points_stay_under_the_size_cap():
    rows = [{"orders": 100000 + n, "spent": 999999.5, "name": f"{n:03d}" + "x" * 61} for n in range(600)]

    assert len(_apply(PAIRS, {"customers": rows})["points"]) == 500


def test_500_points_with_long_multibyte_labels_are_cut_to_fit_the_cap_not_refused():
    rows = [{"orders": n, "spent": n + 0.5, "name": "\u65e5" * 80} for n in range(600)]   # 3 bytes a character

    data = _apply(PAIRS, {"customers": rows})

    kept = len(data["points"])
    assert 0 < kept < 500 and data["total"] == 600                     # "Showing N of 600" stays true
    assert data["points"] == [{"x": n, "y": n + 0.5, "label": "\u65e5" * 64} for n in range(kept)]
    assert shaped_size(data) <= SHAPED_MAX_BYTES
    one_more = {"points": [*data["points"], {"x": kept, "y": kept + 0.5, "label": "\u65e5" * 64}], "total": 600}
    assert shaped_size(one_more) > SHAPED_MAX_BYTES                    # as many as fit, no fewer


# ── grid ──────────────────────────────────────────────────────────────────────

def test_a_grids_keys_are_cut_to_64_characters():
    rows = [{"page": "p" * 200 + str(n), "team": "t" * 300, "views": n} for n in range(3)]
    shape = {"kind": "grid", "rows": "/visits", "x": {"field": "/page"}, "group": {"field": "/team"},
             "y": {"agg": "sum", "field": "/views"}}

    data = _apply(shape, {"visits": rows})

    # The three pages agree in their first 64 characters, so cut they are one column: 0 + 1 + 2 views.
    assert data == {"points": [{"x": "p" * 64, "group": "t" * 64, "y": 3}], "total": 1}


def test_a_grid_counts_each_column_and_row_and_fills_an_empty_cell_with_0():
    data = _apply(BY_DAY_AND_STATUS, {"tickets": TICKETS})

    assert data == {"points": [
        {"x": "2026-12-07", "group": "open", "y": 2}, {"x": "2026-12-07", "group": "closed", "y": 0},
        {"x": "2026-12-08", "group": "open", "y": 0}, {"x": "2026-12-08", "group": "closed", "y": 0},
        {"x": "2026-12-09", "group": "open", "y": 1}, {"x": "2026-12-09", "group": "closed", "y": 1},
    ], "total": 2}


def test_an_average_leaves_an_empty_cell_out():
    shape = {**BY_DAY_AND_STATUS, "y": {"agg": "avg", "field": "/amount"}}

    assert _apply(shape, {"tickets": TICKETS})["points"] == [
        {"x": "2026-12-07", "group": "open", "y": 4.0}, {"x": "2026-12-09", "group": "closed", "y": 2.0}]


def test_a_week_by_hours_has_every_hour_in_order_and_its_days_in_the_weeks_order():
    shape = {**BY_DAY_AND_STATUS, "x": {"field": "/at", "bucket": "hour_of_day"},
             "group": {"field": "/at", "bucket": "weekday"}}

    points = _apply(shape, {"tickets": TICKETS})["points"]

    assert len(points) == 48 and points[0] == {"x": "00:00", "group": "Mon", "y": 0}
    assert points[1] == {"x": "00:00", "group": "Wed", "y": 0} and points[-1]["x"] == "23:00"
    assert {"x": "09:00", "group": "Mon", "y": 2} in points and {"x": "14:00", "group": "Wed", "y": 2} in points


def test_the_newest_31_days_and_the_12_largest_groups_are_kept():
    start = datetime(2026, 10, 1, 12, tzinfo=timezone.utc)
    rows = [{"at": (start + timedelta(days=day)).isoformat(), "status": f"s{group:02d}"}
            for day in range(40) for group in range(15) if day % 15 <= group]

    data = _apply(BY_DAY_AND_STATUS, {"tickets": rows})

    columns = sorted({point["x"] for point in data["points"]})
    groups = {point["group"] for point in data["points"]}
    assert len(columns) == 31 and columns[-1] == "2026-11-09" and columns[0] == "2026-10-10"
    assert groups == {f"s{group:02d}" for group in range(3, 15)} and data["total"] == 15


def test_keyed_columns_keep_the_last_31_in_natural_order():
    rows = [{"region": f"r{n:02d}", "status": "open"} for n in range(35)]
    shape = {**BY_DAY_AND_STATUS, "x": {"field": "/region"}}

    columns = [point["x"] for point in _apply(shape, {"tickets": rows})["points"]]

    assert columns == [f"r{n:02d}" for n in range(4, 35)]


def test_a_grid_with_no_cell_is_empty():
    assert _apply(BY_DAY_AND_STATUS, {"tickets": [{"status": "open"}]}) == {"points": [], "total": 0}


# ── trend ─────────────────────────────────────────────────────────────────────

def _days(values):
    first = datetime(2026, 11, 29, tzinfo=timezone.utc)
    return [{"x": (first + timedelta(days=n)).strftime("%Y-%m-%d"), "y": value} for n, value in enumerate(values)]


def test_a_count_with_a_trend_gives_12_days_ending_today():
    shape = {"kind": "count", "rows": "/tickets", "trend": {"field": "/at", "bucket": "day"}}

    data = _apply(shape, {"tickets": TICKETS})

    assert data == {"value": 5, "trend": _days([0] * 8 + [2, 0, 2, 0])}     # Monday 7th: 2; Wednesday 9th: 2


def test_an_average_with_a_trend_is_nothing_where_a_day_has_none():
    shape = {"kind": "avg", "rows": "/tickets", "field": "/amount", "trend": {"field": "/at", "bucket": "day"}}

    trend = _apply(shape, {"tickets": TICKETS})["trend"]

    assert trend == _days([None] * 8 + [4.0, None, 2.0, None])


def test_a_trend_stands_beside_compare():
    shape = {"kind": "count", "rows": "/tickets", "compare": {"field": "/at", "bucket": "week"},
             "trend": {"field": "/at", "bucket": "week"}}

    data = _apply(shape, {"tickets": TICKETS})

    assert (data["value"], data["previous"], data["change"]) == (4, 0, 4)
    assert len(data["trend"]) == 12 and data["trend"][-1] == {"x": "2026-12-07", "y": 4}


# ── what Auto sees ────────────────────────────────────────────────────────────

def test_the_outline_of_the_shaped_data_shows_the_new_keys():
    pairs = _apply(PAIRS, {"customers": CUSTOMERS})
    grid = _apply(BY_DAY_AND_STATUS, {"tickets": TICKETS})
    trend_shape = {"kind": "count", "rows": "/tickets", "trend": {"field": "/at", "bucket": "day"}}
    trend = _apply(trend_shape, {"tickets": TICKETS})

    assert outline_of(pairs, shaped_keys(PAIRS)) == {
        "points": {"list": 2, "first": {"x": "number", "y": "number", "label": "text"}}, "total": "number"}
    assert outline_of(grid, shaped_keys(BY_DAY_AND_STATUS)) == {
        "points": {"list": 6, "first": {"x": "text", "group": "text", "y": "number"}}, "total": "number"}
    assert outline_of(trend, shaped_keys(trend_shape)) == {
        "value": "number", "trend": {"list": 12, "first": {"x": "text", "y": "number"}}}
