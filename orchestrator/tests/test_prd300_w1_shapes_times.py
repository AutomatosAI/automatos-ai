"""PRD-300 W1 US-105: time words (``services.dashboards.shapes.times``). Pure, no database, no clock read.

Pinned, for fixed clocks and with every expected value worked out by hand:

* each time word resolves in each ``as`` (ISO by default), with offsets, on a Thursday, a Monday and a Sunday, on the
  first and the last day of a month and across a year's end, always in UTC;
* a parameter object that is not a time word is left alone, at any depth; one meant as a time word but wrong is
  refused with a sentence that names the parameter; the parameters given are never changed.

2026-12-10 is a Thursday, so its week started on Monday 2026-12-07. 2026-01-01 is 20,454 days after 1970-01-01
(56 years, 14 of them leap years), so 2026-12-10 is day 20,797 and its midnight is 1,796,860,800 seconds.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone

import pytest

from services.dashboards.shapes.errors import ShapeRefused
from services.dashboards.shapes.times import (
    TIME_FORMATS, TIME_WORDS, checked_params, checked_time_word, meant_as_time_word, resolve_time_word,
    resolved_params,
)

UTC = timezone.utc
THURSDAY = datetime(2026, 12, 10, 15, 30, tzinfo=UTC)
MONDAY = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
SUNDAY = datetime(2026, 12, 13, 23, 59, 59, tzinfo=UTC)
FIRST_OF_MONTH = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)          # a Tuesday
LAST_OF_MONTH = datetime(2026, 11, 30, 22, 0, tzinfo=UTC)         # a Monday
LAST_OF_YEAR = datetime(2026, 12, 31, 23, 0, tzinfo=UTC)          # a Thursday
WHERE = "the feed 'orders_week'"


def test_the_words_and_formats_are_the_closed_lists_of_the_prd():
    assert TIME_WORDS == ("now", "start_of_day", "start_of_week", "start_of_month")
    assert TIME_FORMATS == ("iso", "date", "unix")


@pytest.mark.parametrize("time, iso, date, unix", [
    ("now", "2026-12-10T15:30:00Z", "2026-12-10", 1796916600),
    ("start_of_day", "2026-12-10T00:00:00Z", "2026-12-10", 1796860800),
    ("start_of_week", "2026-12-07T00:00:00Z", "2026-12-07", 1796601600),
    ("start_of_month", "2026-12-01T00:00:00Z", "2026-12-01", 1796083200),
])
def test_each_word_resolves_in_each_format_on_a_thursday(time, iso, date, unix):
    assert resolve_time_word({"time": time}, THURSDAY) == iso
    assert resolve_time_word({"time": time, "as": "iso"}, THURSDAY) == iso
    assert resolve_time_word({"time": time, "as": "date"}, THURSDAY) == date
    assert resolve_time_word({"time": time, "as": "unix"}, THURSDAY) == unix
    assert type(resolve_time_word({"time": time, "as": "unix"}, THURSDAY)) is int


@pytest.mark.parametrize("word, expected", [
    ({"time": "start_of_week", "offset_days": -7}, "2026-11-30T00:00:00Z"),
    ({"time": "start_of_day", "offset_days": -13, "as": "date"}, "2026-11-27"),
    ({"time": "start_of_month", "offset_days": -1, "as": "date"}, "2026-11-30"),
    ({"time": "now", "offset_days": 1}, "2026-12-11T15:30:00Z"),
    ({"time": "start_of_day", "offset_days": -1, "as": "unix"}, 1796774400),
    ({"time": "start_of_day", "offset_days": 0}, "2026-12-10T00:00:00Z"),
    ({"time": "start_of_month", "offset_days": 3660, "as": "date"}, "2036-12-08"),
])
def test_offsets_are_whole_days_added_after_the_start(word, expected):
    assert resolve_time_word(word, THURSDAY) == expected


@pytest.mark.parametrize("now, week, month", [
    (MONDAY, "2026-12-07", "2026-12-01"),
    (SUNDAY, "2026-12-07", "2026-12-01"),
    (FIRST_OF_MONTH, "2026-11-30", "2026-12-01"),
    (LAST_OF_MONTH, "2026-11-30", "2026-11-01"),
    (LAST_OF_YEAR, "2026-12-28", "2026-12-01"),
])
def test_a_week_starts_on_monday_and_a_month_on_its_first_day(now, week, month):
    assert resolve_time_word({"time": "start_of_week", "as": "date"}, now) == week
    assert resolve_time_word({"time": "start_of_month", "as": "date"}, now) == month


def test_the_day_after_the_last_of_a_month_and_of_a_year():
    assert resolve_time_word({"time": "start_of_day", "offset_days": 1}, LAST_OF_MONTH) == "2026-12-01T00:00:00Z"
    assert resolve_time_word({"time": "start_of_day", "offset_days": 1, "as": "date"}, LAST_OF_YEAR) == "2027-01-01"
    assert resolve_time_word({"time": "start_of_week", "offset_days": 7, "as": "date"}, LAST_OF_YEAR) == "2027-01-04"


def test_a_clock_in_another_zone_is_read_in_utc():
    # 02:00 on the 11th at UTC+5 is 21:00 on the 10th in UTC.
    east = datetime(2026, 12, 11, 2, 0, tzinfo=timezone(timedelta(hours=5)))
    assert resolve_time_word({"time": "start_of_day", "as": "date"}, east) == "2026-12-10"
    assert resolve_time_word({"time": "now"}, east) == "2026-12-10T21:00:00Z"
    assert resolve_time_word({"time": "now"}, datetime(2026, 12, 10, 15, 30)) == "2026-12-10T15:30:00Z"


# --------------------------------------------------------------------------- what is meant as a time word


def test_meant_as_a_time_word_is_a_dict_with_time_and_no_other_key():
    assert meant_as_time_word({"time": "now"})
    assert meant_as_time_word({"time": "soon", "offset_days": "x", "as": "rfc"})
    assert not meant_as_time_word({"time": "now", "zone": "UTC"})
    assert not meant_as_time_word({"offset_days": 1})
    assert not meant_as_time_word("start_of_week")
    assert not meant_as_time_word(["time"])


@pytest.mark.parametrize("word, message", [
    ({"time": "yesterday"},
     "x: the time word's \"time\" is \"yesterday\", which is not one of now, start_of_day, start_of_week and "
     "start_of_month."),
    ({"time": "now", "offset_days": 3661},
     "x: the time word's \"offset_days\" is 3661: it is a whole number of days from -3660 to 3660."),
    ({"time": "now", "offset_days": 1.5},
     "x: the time word's \"offset_days\" is 1.5: it is a whole number of days from -3660 to 3660."),
    ({"time": "now", "offset_days": True},
     "x: the time word's \"offset_days\" is a boolean: it is a whole number of days from -3660 to 3660."),
    ({"time": "now", "as": "rfc"},
     "x: the time word's \"as\" is \"rfc\", which is not one of iso, date and unix."),
    ({"time": "now", "zone": "UTC"},
     "x: the time word has the key \"zone\", which a time word does not have: it has \"time\" and, optionally, "
     "\"offset_days\" and \"as\"."),
    ({"offset_days": 1},
     "x: the time word has no \"time\": give one of now, start_of_day, start_of_week and start_of_month."),
])
def test_a_time_word_that_is_wrong_is_refused_with_its_sentence(word, message):
    with pytest.raises(ShapeRefused) as refused:
        checked_time_word(word, where="x")
    assert refused.value.message == message


def test_resolving_a_wrong_time_word_is_refused_not_guessed():
    with pytest.raises(ShapeRefused):
        resolve_time_word({"time": "start_of_year"}, THURSDAY)


# --------------------------------------------------------------------------- a feed's parameters


def test_parameters_that_are_not_time_words_are_left_alone_at_any_depth():
    params = {"status": "any", "limit": 50, "range": {"time": "tomorrow", "zone": "UTC"},
              "since": {"from": "2026-01-01"}, "tags": ["a", {"time_zone": "UTC"}], "on": True, "none": None}
    before = copy.deepcopy(params)

    assert checked_params(params, where=WHERE) == before
    assert resolved_params(params, THURSDAY) == before
    assert params == before


def test_parameters_with_time_words_are_checked_and_resolved_at_any_depth():
    params = {"created_at_min": {"time": "start_of_week", "offset_days": -7}, "status": "any", "limit": 50,
              "nested": {"items": [{"time": "now", "as": "unix"}, 3]}}
    before = copy.deepcopy(params)

    checked = checked_params(params, where=WHERE)
    resolved = resolved_params(checked, THURSDAY)

    assert checked == before
    assert resolved == {"created_at_min": "2026-11-30T00:00:00Z", "status": "any", "limit": 50,
                        "nested": {"items": [1796916600, 3]}}
    assert params == before


def test_no_parameters_are_an_empty_object():
    assert checked_params(None, where=WHERE) == {}


def test_parameters_that_are_not_an_object_are_refused():
    with pytest.raises(ShapeRefused) as refused:
        checked_params(["limit", 50], where=WHERE)
    assert refused.value.message == (
        "the feed 'orders_week': the parameters are a list: a feed's parameters are an object of names and values.")


def test_a_parameter_meant_as_a_time_word_but_wrong_is_refused_naming_it():
    with pytest.raises(ShapeRefused) as refused:
        checked_params({"filter": {"since": {"time": "tomorrow"}}}, where=WHERE)
    assert refused.value.message == (
        "the feed 'orders_week', the parameter \"filter.since\": the time word's \"time\" is \"tomorrow\", which is "
        "not one of now, start_of_day, start_of_week and start_of_month.")

    with pytest.raises(ShapeRefused) as refused:
        checked_params({"ranges": [{"time": "now", "offset_days": 9999}]}, where=WHERE)
    assert refused.value.message == (
        "the feed 'orders_week', the parameter \"ranges[0]\": the time word's \"offset_days\" is 9999: it is a whole "
        "number of days from -3660 to 3660.")


def test_parameters_nested_too_deep_are_refused():
    deep: object = "x"
    for _ in range(20):
        deep = {"a": deep}
    with pytest.raises(ShapeRefused) as refused:
        checked_params({"p": deep}, where=WHERE)
    assert refused.value.message == (
        "the feed 'orders_week': the parameters are nested more than 16 levels deep: keep a feed's parameters to "
        "the few the action takes.")
