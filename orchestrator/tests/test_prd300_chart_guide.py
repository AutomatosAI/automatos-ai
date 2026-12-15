"""PRD-300 more chart kinds (14 Dec 2026): the guide's ``charts`` part
(``modules/tools/discovery/dashboard_guide_charts.py``). Pure, no database.

* It names every kind once, in the contract's order, each with when it fits, its series range and its shape, read
  from the kinds' rules.
* It says one scale (each measure its own tile), the pairs and grid shapes with their limits and the cyclic buckets,
  a figure's trend from its own feed and a target's ring; its two examples pass the shape check.
* The index names the part, and the read tool takes it. (That it reaches the model whole is measured for every part
  in ``test_prd300_auto_reads_the_whole_guide.py``.)
* A telemetry feed (15 Dec 2026): the opening no longer says every chart binds .../data/points "whatever the shape";
  while live telemetry is on the part ends with where each of its shapes' data is, a Chart's entry per series, the
  kinds a time on x fits, the two sets of table columns and the log presentation, that a log query takes a table
  shape and a series a metric query, every name and number read from the code; with it off it says nothing of telemetry.
"""
from __future__ import annotations

import pytest

from config import config
from modules.tools.discovery import dashboard_guide_telemetry as telemetry
from modules.tools.discovery.actions_dashboards import GUIDE_PARTS
from modules.tools.discovery.dashboard_guide_charts import (
    CHARTS_SAY, COLOUR_RULE, GRID_EXAMPLE, KEYED_KINDS, KIND_FITS, ONE_AXIS_RULE, PAIRS_EXAMPLE, chart_lines,
)
from modules.tools.discovery.dashboard_guide_parts import CHARTS_PART, GUIDE_INDEX, part_lines
from services.a2ui_pages.chart_kinds import (
    CHART_KIND_RULES, CHART_KINDS, GRID_COLUMNS_MAX, GRID_GROUPS_MAX, PAIRS_MAX, TREND_POINTS, series_words,
)
from services.a2ui_pages.catalogue import SERIES_MAX
from services.dashboards.shapes.buckets import CYCLIC_BUCKETS
from services.dashboards.shapes.check import checked_shape
from services.dashboards.telemetry.shaped import LOG_COLUMNS, METRIC_COLUMNS, TELEMETRY_CHART_KINDS

KIND_LINES = slice(1, 1 + len(CHART_KINDS))


def test_the_charts_part_is_its_own_part_named_in_the_index():
    assert CHARTS_PART == "charts" and CHARTS_PART in GUIDE_PARTS
    assert part_lines(CHARTS_PART) == chart_lines()
    assert f"\"{CHARTS_PART}\"" in GUIDE_INDEX[0] and any(line.startswith("charts: ") for line in GUIDE_INDEX)


def test_each_kind_has_one_line_in_the_contracts_order_with_its_series_range():
    lines = chart_lines()[KIND_LINES]

    assert [line.split(":", 1)[0] for line in lines] == list(CHART_KINDS)
    for rule, line in zip(CHART_KIND_RULES, lines):
        assert KIND_FITS[rule.name] in line and series_words(rule).capitalize() in line, rule.name
    assert set(KIND_FITS) == set(CHART_KINDS)


@pytest.mark.parametrize("kind, shape", [
    ("scatter", "pairs shape"), ("heatmap", "grid shape"), ("bar-stacked", "one series from a grid shape"),
    ("area-stacked", "one series from a grid shape"), ("pie", "series shape keyed by a field"),
    ("bar", "series shape"), ("bar-line", "series shape")])
def test_each_kind_line_names_the_shape_that_feeds_it(kind, shape):
    line = next(line for line in chart_lines()[KIND_LINES] if line.startswith(f"{kind}: "))

    assert shape in line


def test_it_says_one_scale_and_each_measure_its_own_tile():
    assert ONE_AXIS_RULE in chart_lines() and COLOUR_RULE in chart_lines()
    assert "one scale" in ONE_AXIS_RULE and "own tile" in ONE_AXIS_RULE
    assert all(kind in ONE_AXIS_RULE for kind in ("bar-line", "radar"))


def test_it_says_the_pairs_and_grid_shapes_with_their_limits_trend_and_ring():
    text = " ".join(chart_lines())

    assert f"the first {PAIRS_MAX} kept" in text
    assert f"the newest {GRID_COLUMNS_MAX} columns and the {GRID_GROUPS_MAX} largest rows kept" in text
    assert all(bucket in text for bucket in CYCLIC_BUCKETS)
    assert f"the last {TREND_POINTS} buckets ending now" in text and "Stat's own feed" in text
    assert "ring: true" in text and "platform_change_dashboard" in text and "platform_show_dashboard_tile" in text


@pytest.mark.parametrize("example", [PAIRS_EXAMPLE, GRID_EXAMPLE], ids=["pairs", "grid"])
def test_each_example_passes_the_shape_check(example):
    assert checked_shape(dict(example), where="the example")["kind"] == example["kind"]


def test_the_lines_are_new_on_every_call():
    first = chart_lines()
    first.clear()

    assert chart_lines()


# ── a telemetry feed (15 Dec 2026) ───────────────────────────────────────────

@pytest.fixture
def telemetry_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)


@pytest.fixture
def telemetry_off(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)


def test_the_opening_no_longer_says_every_chart_binds_data_points_whatever_the_shape():
    assert "whatever the shape" not in CHARTS_SAY
    assert "/data/points of a series, pairs or grid shape" in CHARTS_SAY


def test_with_telemetry_off_the_part_says_nothing_of_it(telemetry_off):
    text = " ".join(chart_lines())

    assert "telemetry" not in text and "series/0/points" not in text


def test_with_telemetry_on_the_part_ends_with_where_its_data_is(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)
    off = chart_lines()
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    added = telemetry.chart_lines(KEYED_KINDS)

    assert chart_lines() == off + added
    assert added[0] == telemetry.TELEMETRY_BINDING
    for words in (".../data/value", ".../data/series/<n>/points", "never at .../data/points", ".../data/rows",
                  ".../data/total"):
        assert words in telemetry.TELEMETRY_BINDING, words


def test_the_telemetry_lines_name_each_series_the_kinds_and_the_columns_from_the_code(telemetry_on):
    chart, table = telemetry.chart_lines(KEYED_KINDS)[1:]

    assert "series/0/points, series/1/points, at most " + str(SERIES_MAX) in chart
    assert all(kind in chart for kind in TELEMETRY_CHART_KINDS + KEYED_KINDS)
    assert "never " + ", ".join(KEYED_KINDS[:-1]) + " or " + KEYED_KINDS[-1] in chart
    assert set(TELEMETRY_CHART_KINDS) <= set(CHART_KINDS[:4])
    assert all(column in table for column in LOG_COLUMNS + METRIC_COLUMNS)
    assert 'presentation: "log"' in table and "starts with {" in table
    assert "A log query takes a table shape" in table and "a series needs a metric query" in table
