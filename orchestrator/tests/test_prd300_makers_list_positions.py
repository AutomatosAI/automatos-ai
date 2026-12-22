"""PRD-300 §5.4, §5.6 (22 Dec 2026): the list positions a server key's or an agent's shape may name
(``shapes.positions``).

Every pointer of a checked shape is read; a list position other than 0 is refused with a sentence that names the
feed, the pointer and the position; the start of a list, a key and a whole list read through ``rows`` pass.
"""
from __future__ import annotations

import pytest

from services.dashboards.checks import check_makers_positions
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.shapes.check import checked_shape
from services.dashboards.shapes.positions import (
    PAST_THE_START, makers_position_problem, pointers_of, position_past_the_start,
)
from services.module_host.module_pages import UNFIT, PageProblem

WHERE = "the feed 'visits'"
SOURCE = {"kind": "tool", "app": "ACME", "action": "ACME_RUN_REPORT"}


def _shape(value):
    return checked_shape(value, where=WHERE)


@pytest.mark.parametrize("pointer, position", [
    ("", None), ("/rows", None), ("/rows/0/value", None), ("/rows/0/items/0", None), ("/data/name", None),
    ("/rows/1", "1"), ("/rows/0/items/12/value", "12"), ("/2024", "2024"), ("/rows/01", None), ("/rows/-1", None),
])
def test_a_position_past_the_start_is_the_first_index_that_is_not_zero(pointer, position):
    assert position_past_the_start(pointer) == position


def test_every_pointer_of_a_checked_shape_is_read():
    table = _shape({"kind": "table", "rows": "/r", "limit": 5,
                    "columns": [{"key": "a", "field": "/a"}, {"key": "b", "field": "/b"}],
                    "where": [{"field": "/w", "is": "x"}]})
    grid = _shape({"kind": "grid", "rows": "/r", "x": {"field": "/x"}, "group": {"field": "/g"},
                   "y": {"agg": "sum", "field": "/y"}})
    count = _shape({"kind": "count", "rows": "/r", "compare": {"field": "/c", "bucket": "week"},
                    "trend": {"field": "/t", "bucket": "day"}})
    top = _shape({"kind": "top", "rows": "/r", "by": "/by", "y": {"agg": "count"}, "limit": 3})

    assert list(pointers_of(table)) == ["/r", "/a", "/b", "/w"]
    assert list(pointers_of(grid)) == ["/r", "/x", "/g", "/y"]
    assert list(pointers_of(count)) == ["/r", "/c", "/t"]
    assert list(pointers_of(top)) == ["/r", "/by"]


@pytest.mark.parametrize("shape, pointer, position", [
    ({"kind": "value", "field": "/rows/4/total"}, "/rows/4/total", "4"),
    ({"kind": "sum", "rows": "/pages/2/rows", "field": "/n"}, "/pages/2/rows", "2"),
    ({"kind": "series", "rows": "/r", "x": {"field": "/d"}, "y": {"agg": "sum", "field": "/m/3"}}, "/m/3", "3"),
    ({"kind": "table", "rows": "/r", "limit": 5, "columns": [{"key": "a", "field": "/a/0"},
                                                             {"key": "b", "field": "/b/7"}]}, "/b/7", "7"),
])
def test_a_shape_naming_a_position_past_the_start_is_refused_with_its_sentence(shape, pointer, position):
    assert makers_position_problem(_shape(shape), WHERE) == PAST_THE_START.format(
        where=WHERE, pointer=pointer, position=position)


@pytest.mark.parametrize("shape", [
    {"kind": "value", "field": "/rows/0/total"},
    {"kind": "sum", "rows": "/rows", "field": "/metricValues/0/value"},
    {"kind": "count", "rows": ""},
])
def test_the_start_of_a_list_and_a_whole_list_pass(shape):
    assert makers_position_problem(_shape(shape), WHERE) is None


def test_the_save_check_refuses_the_first_feed_that_names_a_position_past_the_start():
    fine = checked_feed("orders", {"source": SOURCE, "shape": {"kind": "value", "field": "/rows/0/n"}})
    past = checked_feed("visits", {"source": SOURCE, "shape": {"kind": "value", "field": "/rows/1/n"}})

    check_makers_positions((fine,))
    with pytest.raises(PageProblem) as refused:
        check_makers_positions((fine, past))

    assert refused.value.status == UNFIT
    assert refused.value.message == PAST_THE_START.format(where=WHERE, pointer="/rows/1/n", position="1")
