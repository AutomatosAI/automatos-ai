"""PRD-300 more chart kinds (14 Dec 2026): what each kind takes, checked on the page alone (``chart_rules.py``).
Pure, no database.

* Each kind's number of series is in its range, refused with one sentence that names the kind and what it takes; a
  stacked kind also takes one series.
* A scatter's written x is a number; a heatmap's written points, and a one-series stacked chart's, carry a group.
* The four first kinds never meet a new rule: their written points carry no group and their x may be text.
* A module's page takes written series, so the same rules hold there.
"""
from __future__ import annotations

import pytest

from services.a2ui_pages.catalogue import DASHBOARD
from services.a2ui_pages.chart_kinds import CHART_KIND_RULES, FIRST_KINDS, agreeing, rule_of, series_words
from services.a2ui_pages.chart_rules import NEEDS_GROUP, SCATTER_X_TEXT, SERIES_FOR_KIND
from services.a2ui_pages.document import PageRefused, checked_page
from tests import helpers_prd300_a2ui as h

CHART_ID = "by_day"
LABEL = '"by_day"'


def _points(count=3, **extra):
    return [{"x": f"Mon{n}", "y": n, **extra} for n in range(count)]


def _chart(kind, series):
    document = h.dashboard()
    chart = h.component(document, CHART_ID)
    chart["kind"], chart["series"] = kind, series
    return document


def _series(count, **extra):
    return [{"label": f"S{n}", "points": _points(**extra)} for n in range(count)]


def _check(document):
    return checked_page(document, kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)


def _refusal(document):
    with pytest.raises(PageRefused) as refused:
        _check(document)
    assert refused.value.code == "shape"
    return refused.value.message


def _counts_outside(rule):
    return [count for count in range(1, 6) if not rule.takes(count)]


@pytest.mark.parametrize("rule, count", [(rule, count) for rule in CHART_KIND_RULES for count in _counts_outside(rule)])
def test_a_number_of_series_a_kind_does_not_take_is_refused_naming_the_kind(rule, count):
    extra = {"group": "a"} if rule.data == "grid" else {}
    numbers = [{"label": f"S{n}", "points": [{"x": n, "y": n, **extra}]} for n in range(count)]

    assert _refusal(_chart(rule.name, numbers)) == SERIES_FOR_KIND.format(
        where=h.WHERE, label=LABEL, said=rule.said, verb=agreeing(rule, "takes"), count=count,
        takes=series_words(rule))


def test_a_pie_with_two_series_says_what_a_pie_takes():
    assert _refusal(_chart("pie", _series(2))) == (
        "the document: the component \"by_day\" is a pie with 2 series: a pie takes one series.")


def test_a_kind_named_as_many_things_takes_a_verb_that_agrees():
    assert _refusal(_chart("bar-line", _series(1))) == (
        "the document: the component \"by_day\" is bars and a line with 1 series: bars and a line take 2 to 5 "
        "series.")
    assert [agreeing(rule_of(kind), "takes") for kind in ("bar", "bar-stacked", "pie", "area")] == [
        "take", "take", "takes", "takes"]


@pytest.mark.parametrize("kind", ["bar-stacked", "area-stacked"])
def test_a_stacked_kind_takes_one_series_whose_points_carry_a_group(kind):
    _check(_chart(kind, _series(1, group="Refunds")))
    _check(_chart(kind, _series(3)))


@pytest.mark.parametrize("kind", ["bar-stacked", "area-stacked", "heatmap"])
def test_one_series_with_a_point_without_a_group_is_refused(kind):
    said = rule_of(kind).said

    assert _refusal(_chart(kind, _series(1))) == NEEDS_GROUP.format(where=h.WHERE, label=LABEL, i=0, j=0, said=said,
                                                                     verb=agreeing(rule_of(kind), "takes"))


def test_a_heatmap_whose_points_carry_a_group_passes():
    _check(_chart("heatmap", [{"label": "Orders", "points": [{"x": "Mon", "y": 4, "group": "09:00"},
                                                            {"x": "Tue", "y": 0, "group": "10:00"}]}]))


def test_a_scatter_plots_two_numbers_and_its_points_may_be_named():
    _check(_chart("scatter", [{"label": "Customers", "points": [{"x": 12, "y": 340, "label": "Corner shop"},
                                                               {"x": 3.5, "y": 20}]}]))

    message = _refusal(_chart("scatter", [{"label": "Customers", "points": [{"x": 1, "y": 2}, {"x": "12", "y": 3}]}]))
    assert message == SCATTER_X_TEXT.format(where=h.WHERE, label=LABEL, i=0, j=1)


@pytest.mark.parametrize("kind", FIRST_KINDS)
def test_the_first_kinds_meet_no_new_rule_on_their_points(kind):
    _check(_chart(kind, _series(5)))
    _check(_chart(kind, _series(2, group="ignored", label="ignored")))


@pytest.mark.parametrize("kind", ["pie", "donut", "treemap", "funnel", "bar-horizontal", "radar"])
def test_a_kind_of_points_passes_with_written_points(kind):
    _check(_chart(kind, _series(1)))


def test_a_bound_series_is_left_to_the_feeds_check():
    bound = [{"label": "Orders", "points": {"@path": "/feeds/orders_by_day/data/points"}}]

    _check(_chart("heatmap", bound))
    _check(_chart("scatter", bound))
