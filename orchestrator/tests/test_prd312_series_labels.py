"""PRD-312 US-312-07: what a telemetry chart's legend says, read over the whole answer (``series_labels``).

* A label every series shares is left out; a workload's name stands alone; two series never share one label while
  something tells them apart.
* Dashboards and chat tiles ask for the short labels (``runner``); the agents' own reads keep every label.
* D7 is untouched: where an agent may not read the data, a tile says ``Series 1..N`` whatever the labels are.

PURE: no database, model or socket.
"""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace as NS

import pytest

from modules.tools.discovery.dashboard_tile import telemetry_series_labels
from services.dashboards.telemetry import adapters, runner
from services.dashboards.telemetry.series_labels import full_labels, short_labels

TENANT = "namespace"
SCRAPED = {"__name__": "kube_pod_container_status_restarts_total", TENANT: "shop", "job": "kube-state-metrics",
           "instance": "kube-state-metrics.platform.svc:8080"}


def _metric(**labels: str) -> dict:
    return {**SCRAPED, **labels}


def test_the_labels_every_series_shares_are_left_out_and_a_workload_is_named_alone():
    metrics = [_metric(container="payments-worker"), _metric(container="checkout-api")]
    assert short_labels(metrics, TENANT) == ["payments-worker", "checkout-api"]


@pytest.mark.parametrize("metrics, expected", [
    # a deployment reads better than its pod's hashed name
    ([_metric(deployment="api", pod="api-7f9-x1"), _metric(deployment="web", pod="web-5c2-k8")], ["api", "web"]),
    # the container is the same on two pods: the pod tells them apart
    ([_metric(container="api", pod="api-1"), _metric(container="api", pod="api-2")], ["api-1", "api-2"]),
    # no single label is enough: both that differ are said
    ([_metric(container="api", code="200"), _metric(container="api", code="500"), _metric(container="web", code="200")],
     ["api, code=200", "api, code=500", "web, code=200"]),
    # no workload at all: what differs, spelled out
    ([{TENANT: "shop", "code": "200"}, {TENANT: "shop", "code": "500"}], ["code=200", "code=500"]),
    # only the metric's name differs
    ([{"__name__": "up", TENANT: "a"}, {"__name__": "down", TENANT: "a"}], ["up", "down"]),
])
def test_two_series_are_told_apart_by_the_least_that_does_it(metrics, expected):
    assert short_labels(metrics, TENANT) == expected


def test_one_series_is_named_by_its_workload_or_by_every_label_it_has():
    assert short_labels([_metric(container="payments-worker")], TENANT) == ["payments-worker"]
    assert short_labels([{TENANT: "shop", "code": "500", "job": "api"}], TENANT) == ["code=500, job=api"]
    assert short_labels([{TENANT: "shop"}], TENANT) == ["series"]
    assert short_labels([], TENANT) == []


def test_series_that_nothing_tells_apart_keep_their_full_labels():
    same = [_metric(container="api"), _metric(container="api")]
    assert short_labels(same, TENANT) == full_labels(same, TENANT)


def test_the_locked_tenant_label_is_never_shown():
    metrics = [{TENANT: "shop", "code": "200"}, {TENANT: "billing", "code": "200"}]
    said = " ".join([*short_labels(metrics, TENANT), *full_labels(metrics, TENANT)])
    assert "shop" not in said and "billing" not in said


def _range_payload(*metrics: dict) -> dict:
    return {"status": "success", "data": {"resultType": "matrix", "result": [
        {"metric": metric, "values": [[1_760_000_000, "1"]]} for metric in metrics]}}


def _asked(monkeypatch, **labeller) -> list:
    async def _answer(*_args, **_kwargs):
        return _range_payload(_metric(container="api", reason="CrashLoopBackOff"),
                              _metric(container="web", reason="CrashLoopBackOff"))

    monkeypatch.setattr(adapters, "telemetry_get_json_async", _answer)
    monkeypatch.setattr(adapters, "build_auth_headers", lambda *_a, **_k: {})
    target = NS(engine="prometheus", tenant_label=TENANT, tenant_values=("shop",), auth_mode="none", credential=None,
                workspace_id="ws-1", base_url="https://prom.example.com")
    data, _query = asyncio.run(adapters.query_datasource_async(target, query="up", shape_kind="series", **labeller))
    return [series["label"] for series in data["series"]]


def test_an_agents_read_keeps_the_label_every_series_shares(monkeypatch):
    """``reason=CrashLoopBackOff`` on every row is the answer a specialist asked for."""
    assert all("reason=CrashLoopBackOff" in label for label in _asked(monkeypatch))
    assert _asked(monkeypatch, labeller=short_labels) == ["api", "web"]


def test_only_what_a_person_looks_at_asks_for_the_short_labels():
    from modules.tools.telemetry import handlers

    assert "labeller=short_labels" in inspect.getsource(runner.run_datasource_feed)
    assert "short_labels" not in inspect.getsource(handlers)


def test_a_tile_an_agent_may_not_read_still_says_neutral_names():
    raw = [{"label": label, "points": []} for label in ("payments-worker", "checkout-api")]
    assert telemetry_series_labels(raw, allow_real_labels=True, fallback_label="x") == ("payments-worker", "checkout-api")
    assert telemetry_series_labels(raw, allow_real_labels=False, fallback_label="x") == ("Series 1", "Series 2")
