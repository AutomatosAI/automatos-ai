"""PRD-300 Wave 2 (US-201): ``feeds/describe.py``, what a feed asks for and what it shows, in sentences.

* ``asks``: one sentence for each parameter the definition gives, in its order; a time word in words (each of the
  four, an offset either way, written as a date or as seconds); a named read's period and range as days; a
  module feed's ``where`` filters; nothing for a feed that gives no parameter.
* ``shows``: one sentence for each shape kind, with its ``where`` tests and its comparison; a field as written,
  without the leading "/". More chart kinds (14 Dec 2026): a pairs shape, a grid shape (a cyclic bucket in words)
  and a number shape's trend.

Pure: no database.
"""
from __future__ import annotations

import pytest

from services.dashboards.feeds.definition import checked_feed
from services.dashboards.feeds.describe import (
    NOW_SAID, START_OF_DAY_SAID, START_OF_MONTH_SAID, START_OF_WEEK_SAID, UNCHECKED_SHOWS, VALUE_MAX_CHARS, asks_of,
    describe, shows_of, unchecked_describe,
)

APP, ACTION = "SHOP", "SHOP_LIST_ORDERS"
COUNT = {"kind": "count", "rows": "/orders"}
COLUMNS = [{"key": "name", "field": "/name"}, {"key": "total", "field": "/total_price"},
           {"key": "status", "field": "/status"}]


def _tool(shape=None, params=None):
    source = {"kind": "tool", "app": APP, "action": ACTION}
    if params is not None:
        source["params"] = params
    return checked_feed("orders", {"source": source, "shape": shape or dict(COUNT)})


def _read(read, params=None):
    source = {"kind": "automatos", "read": read}
    if params is not None:
        source["params"] = params
    return checked_feed("board", {"source": source, "shape": {"kind": "value", "field": "/total_tasks"}})


def _module(where=None):
    source = {"kind": "module", "module": "acme.incidents", "type": "incident"}
    if where is not None:
        source["where"] = where
    return checked_feed("incidents", {"source": source, "shape": {"kind": "count", "rows": "/records"}})


# --------------------------------------------------------------------------- shows: each shape


@pytest.mark.parametrize("shape,said", [
    (COUNT, "How many orders."),
    ({"kind": "count", "rows": ""}, "How many rows."),
    ({"kind": "sum", "rows": "/orders", "field": "/total_price"}, "The sum of total_price."),
    ({"kind": "avg", "rows": "/orders", "field": "/total_price"}, "The average of total_price."),
    ({"kind": "min", "rows": "/orders", "field": "/total_price"}, "The smallest total_price."),
    ({"kind": "max", "rows": "/orders", "field": "/total_price"}, "The largest total_price."),
    ({"kind": "value", "field": "/total_tasks"}, "The value of total_tasks."),
    ({"kind": "series", "rows": "/orders", "x": {"field": "/created_at", "bucket": "day"},
      "y": {"agg": "sum", "field": "/total_price"}}, "The sum of total_price by day of created_at."),
    ({"kind": "series", "rows": "/orders", "x": {"field": "/status"}, "y": {"agg": "count"}},
     "How many orders for each status."),
    ({"kind": "top", "rows": "/line_items", "by": "/title", "y": {"agg": "sum", "field": "/quantity"}, "limit": 5},
     "The 5 largest by the sum of quantity, one for each title."),
    ({"kind": "table", "rows": "/orders", "columns": COLUMNS, "limit": 10}, "A table of 3 columns, 10 rows at most."),
    ({"kind": "table", "rows": "/orders", "columns": COLUMNS[:1], "limit": 5}, "A table of 1 column, 5 rows at most."),
    ({"kind": "table", "rows": "/orders", "columns": COLUMNS, "limit": 10, "sort": {"by": "total", "order": "desc"}},
     "A table of 3 columns, 10 rows at most, largest total first."),
    ({"kind": "table", "rows": "/orders", "columns": COLUMNS, "limit": 10, "sort": {"by": "name", "order": "asc"}},
     "A table of 3 columns, 10 rows at most, smallest name first."),
])
def test_each_shape_says_what_it_shows(shape, said):
    assert shows_of(_tool(shape)) == said


def test_a_nested_field_is_shown_as_written_without_the_leading_slash():
    shape = {"kind": "sum", "rows": "/data/orders", "field": "/money/total"}
    assert shows_of(_tool(shape)) == "The sum of money/total."


def test_the_where_tests_are_said_one_after_another():
    shape = {**COUNT, "where": [{"field": "/status", "is": "paid"},
                                {"field": "/created_at", "after": {"time": "start_of_week"}},
                                {"field": "/created_at", "before": {"time": "start_of_month", "offset_days": -1}},
                                {"field": "/test", "is": False}]}
    assert shows_of(_tool(shape)) == (
        f"How many orders, where status is paid and created_at is on or after {START_OF_WEEK_SAID} and "
        f"created_at is before 1 day before {START_OF_MONTH_SAID} and test is false.")


@pytest.mark.parametrize("bucket", ["hour", "day", "week", "month"])
def test_a_comparison_says_the_period_against_the_one_before(bucket):
    shape = {"kind": "sum", "rows": "/orders", "field": "/total_price",
             "compare": {"field": "/created_at", "bucket": bucket}}
    assert shows_of(_tool(shape)) == (
        f"The sum of total_price, this {bucket} so far against the same stretch of the {bucket} before, "
        f"by created_at.")


def test_where_and_compare_together():
    shape = {**COUNT, "where": [{"field": "/status", "is": "paid"}],
             "compare": {"field": "/created_at", "bucket": "week"}}
    assert shows_of(_tool(shape)) == (
        "How many orders, where status is paid, this week so far against the same stretch of the week before, "
        "by created_at.")


# --------------------------------------------------------------------------- asks: time words and parameters


@pytest.mark.parametrize("word,said", [
    ({"time": "now"}, NOW_SAID),
    ({"time": "start_of_day"}, START_OF_DAY_SAID),
    ({"time": "start_of_week"}, START_OF_WEEK_SAID),
    ({"time": "start_of_month"}, START_OF_MONTH_SAID),
    ({"time": "start_of_week", "offset_days": -7}, f"7 days before {START_OF_WEEK_SAID}"),
    ({"time": "start_of_day", "offset_days": 1}, f"1 day after {START_OF_DAY_SAID}"),
    ({"time": "start_of_month", "as": "date"}, f"{START_OF_MONTH_SAID}, written as a date"),
    ({"time": "now", "as": "unix"}, f"{NOW_SAID}, written as seconds since 1970"),
    ({"time": "now", "as": "iso"}, NOW_SAID),
])
def test_a_time_word_parameter_is_said_in_words(word, said):
    assert asks_of(_tool(params={"created_at_min": word})) == [f"created_at_min is {said}."]


def test_each_moment_says_it_is_utc_and_a_week_starts_on_monday():
    assert NOW_SAID == "the moment it runs"
    assert START_OF_DAY_SAID == "the start of today (00:00 UTC)"
    assert START_OF_WEEK_SAID == "the start of this week (Monday, 00:00 UTC)"
    assert START_OF_MONTH_SAID == "the start of this month (the 1st, 00:00 UTC)"


def test_each_parameter_is_one_sentence_in_its_order():
    params = {"created_at_min": {"time": "start_of_week"}, "status": "any", "limit": 50,
              "filter": {"since": {"time": "now"}}}
    assert asks_of(_tool(params=params)) == [
        f"created_at_min is {START_OF_WEEK_SAID}.", "status is any.", "limit is 50.",
        f'filter is {{"since": "{NOW_SAID}"}}.']


def test_a_long_value_is_cut_to_its_most():
    (sentence,) = asks_of(_tool(params={"query": "x" * 200}))
    value = sentence[len("query is "):-1]
    assert len(value) == VALUE_MAX_CHARS and value.endswith("...")


@pytest.mark.parametrize("params,said", [
    ({"period": "7d"}, ["period is the last 7 days."]),
    ({"period": "1d"}, ["period is today."]),
    ({"period": "90d"}, ["period is the last 90 days."]),
])
def test_a_named_reads_period_is_said_as_days(params, said):
    assert asks_of(_read("board.stats", params)) == said


def test_the_schedules_range_is_said_as_the_days_ahead():
    feed = checked_feed("plan", {"source": {"kind": "automatos", "read": "schedule", "params": {"range": "14d"}},
                                 "shape": {"kind": "count", "rows": "/scheduled"}})
    assert asks_of(feed) == ["range is the next 14 days."]


def test_a_module_feeds_filters_are_what_it_asks_for():
    assert asks_of(_module({"status": "open", "urgent": True})) == ["status is open.", "urgent is true."]


@pytest.mark.parametrize("feed", [_tool(), _read("needs_you"), _module()], ids=["tool", "automatos", "module"])
def test_a_feed_that_gives_no_parameter_asks_for_nothing(feed):
    assert asks_of(feed) == []


# --------------------------------------------------------------------------- the whole


def test_describe_answers_both_as_new_plain_data():
    feed = _tool(params={"created_at_min": {"time": "start_of_week"}})
    first, second = describe(feed), describe(feed)
    assert first == {"asks": [f"created_at_min is {START_OF_WEEK_SAID}."], "shows": "How many orders."}
    assert first is not second and first["asks"] is not second["asks"]


def test_a_definition_that_no_longer_passes_its_check_shows_nothing():
    assert unchecked_describe() == {"asks": [], "shows": UNCHECKED_SHOWS}
    assert "—" not in UNCHECKED_SHOWS


# ── more chart kinds (14 Dec 2026): pairs, grid and a trend ──────────────────

@pytest.mark.parametrize("shape,said", [
    ({"kind": "pairs", "rows": "/customers", "x": {"field": "/orders"}, "y": {"field": "/spent"}, "label": "/name"},
     "Each row as a point, orders against spent."),
    ({"kind": "grid", "rows": "/tickets", "x": {"field": "/opened_at", "bucket": "day"}, "group": {"field": "/status"},
      "y": {"agg": "count"}}, "How many tickets for each day of opened_at and status."),
    ({"kind": "grid", "rows": "/tickets", "x": {"field": "/opened_at", "bucket": "hour_of_day"},
      "group": {"field": "/opened_at", "bucket": "weekday"}, "y": {"agg": "avg", "field": "/wait"}},
     "The average of wait for each hour of the day of opened_at and day of the week of opened_at."),
    ({**COUNT, "trend": {"field": "/created_at", "bucket": "week"}},
     "How many orders, with its course over the last 12 weeks of created_at."),
    ({"kind": "sum", "rows": "/orders", "field": "/total_price", "compare": {"field": "/created_at", "bucket": "day"},
      "trend": {"field": "/created_at", "bucket": "day"}},
     "The sum of total_price, this day so far against the same stretch of the day before, by created_at, with its "
     "course over the last 12 days of created_at."),
])
def test_pairs_grid_and_trend_say_what_they_show(shape, said):
    assert shows_of(_tool(shape)) == said
