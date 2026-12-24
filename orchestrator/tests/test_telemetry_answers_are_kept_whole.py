"""What a dashboard keeps of a telemetry source's answer, and what it says when it cannot keep all of it.

* A chart keeps the newest sample of its range, also when the answer holds one sample more than a chart takes.
* An alert on a chart watches every series its query answers, also those the chart is not given.
* A PromQL query that answers one number (``scalar(...)``) is a value, or a table of one row.
* A metric table says how many series the query answered in all; a table of log lines that stopped at its limit says
  there may be more.

Pure: the answers are written here as the source sends them.
"""
from __future__ import annotations

import math
from uuid import uuid4

import pytest

from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.telemetry import adapters, runner
from services.dashboards.telemetry.threshold_alerts import extract_observed_value

T0 = 1766394000
TENANT = "namespace"


def _matrix(*series):
    """A range answer: one series for each list of samples, oldest first."""
    return {"data": {"resultType": "matrix", "result": [
        {"metric": {"pod": f"p{at}"}, "values": [[T0 + n, str(sample)] for n, sample in enumerate(samples)]}
        for at, samples in enumerate(series)]}}


def _vector(count):
    return {"data": {"resultType": "vector", "result": [
        {"metric": {"pod": f"p{at}"}, "value": [T0, str(at)]} for at in range(count)]}}


def _as_prometheus(payload):
    return adapters._shape_prometheus_range(payload, TENANT)


def _as_loki(payload):
    return adapters._shape_loki_payload(payload, "series", TENANT, 50)


# --------------------------------------------------------------------------- the newest sample


@pytest.mark.parametrize("shaped", [_as_prometheus, _as_loki])
@pytest.mark.parametrize("range_seconds", [1800, 3600, 21600, 86400, 604800])
def test_a_range_keeps_its_newest_sample(shaped, range_seconds):
    _range, step, _limit = adapters.clamp_query_bounds(range_seconds)
    samples = range_seconds // step + 1  # a source answers both ends of the range
    assert samples == adapters.MAX_CHART_POINTS + 1

    data = shaped(_matrix(range(samples)))

    points = data["series"][0]["points"]
    assert len(points) == adapters.MAX_CHART_POINTS
    assert (points[0]["y"], points[-1]["y"]) == (1.0, float(samples - 1))
    assert extract_observed_value(data, op="gt") == samples - 1


# --------------------------------------------------------------------------- every series


@pytest.mark.parametrize("shaped", [_as_prometheus, _as_loki])
def test_an_alert_watches_a_series_the_chart_is_not_given(shaped):
    calm = [[5, 1]] * 25
    data = shaped(_matrix(*calm, [1, 99, "NaN"], [1, 0.5]))

    assert len(data["series"]) == adapters.MAX_SERIES_KEPT
    assert extract_observed_value(data, op="gt") == 99.0
    assert extract_observed_value(data, op="lt") == 0.5


def test_an_infinite_newest_sample_of_a_series_not_drawn_is_watched_too():
    data = _as_prometheus(_matrix(*[[1]] * 25, [1, "+Inf"], [1, "NaN"]))

    assert extract_observed_value(data, op="gt") == math.inf
    assert extract_observed_value(data, op="lt") == 1.0


def test_a_chart_given_every_series_carries_nothing_more():
    data = _as_prometheus(_matrix(*[[1, 2]] * adapters.MAX_SERIES_KEPT))

    assert set(data) == {"series"} and len(data["series"]) == adapters.MAX_SERIES_KEPT


# --------------------------------------------------------------------------- one number


def _scalar(sample, result_type="scalar"):
    return {"data": {"resultType": result_type, "result": [T0, sample]}}


@pytest.mark.parametrize("payload, value", [
    (_scalar("4"), 4.0), (_scalar("NaN"), None), (_scalar("up", "string"), None),
])
def test_a_query_that_answers_one_sample_is_a_value_and_a_table_of_one_row(payload, value):
    assert adapters._shape_prometheus_instant(payload, "value", TENANT) == {"value": value}

    table = adapters._shape_prometheus_instant(payload, "table", TENANT)
    assert [row["value"] for row in table["rows"]] == [value] and table["total"] == 1


# --------------------------------------------------------------------------- how many there are in all


def test_a_metric_table_says_how_many_series_were_answered_in_all():
    instant = adapters._shape_prometheus_instant(_vector(250), "table", TENANT)
    assert (len(instant["rows"]), instant["total"]) == (adapters.MAX_LOG_LIMIT, 250)

    ranged = adapters._shape_loki_payload(_matrix(*[[1]] * 250), "table", TENANT, 50)
    assert (len(ranged["rows"]), ranged["total"]) == (adapters.MAX_LOG_LIMIT, 250)


def _table_feed(query, **extra):
    source = {"kind": "datasource", "connection_id": str(uuid4()), "engine": "loki", "query": query}
    return checked_feed("errors", {"source": {**source, **extra}, "shape": {"kind": "table"}})


def _rows(count):
    return {"rows": [{"message": f"line {at}"} for at in range(count)], "total": count}


@pytest.mark.parametrize("extra, count, said", [
    ({}, 50, "Only the newest 50 lines were read: there may be more."),
    ({"limit": 10}, 10, "Only the newest 10 lines were read: there may be more."),
    ({"limit": 1}, 1, "Only the newest line was read: there may be more."),
    ({}, 49, None), ({"limit": 1}, 0, None), ({}, 0, None),
])
def test_a_table_of_log_lines_that_stopped_at_its_limit_says_there_may_be_more(extra, count, said):
    outcome = runner._good_outcome(_table_feed('{app="shop"}', **extra), _rows(count), 5, None)

    assert (outcome.status, outcome.error) == (STATUS_OK if said is None else STATUS_PARTIAL, said)
    assert outcome.data == _rows(count)


def test_a_metric_table_never_says_there_may_be_more():
    feed = _table_feed('sum by (pod) (count_over_time({app="shop"}[5m]))')

    assert runner._good_outcome(feed, _rows(50), 5, None).status == STATUS_OK
