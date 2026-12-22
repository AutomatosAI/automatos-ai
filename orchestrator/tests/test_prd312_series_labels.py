"""PRD-312 US-312-07: short series labels for dashboards/chat tiles, full labels kept for agents."""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace as NS

import pytest

from modules.tools.discovery.dashboard_tile import telemetry_series_labels
from services.dashboards.telemetry import adapters, runner
from services.dashboards.telemetry.series_labels import full_labels, short_labels

TENANT = "namespace"
SCRAPED = {
    "__name__": "kube_pod_container_status_restarts_total",
    TENANT: "shop",
    "job": "kube-state-metrics",
    "instance": "kube-state-metrics.platform.svc:8080",
}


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
    # standard K8s metric with service + app + container + hashed pod + code: pick ONE clean workload label + code
    ([
        _metric(service="checkout", app="checkout", container="checkout", pod="checkout-7f9b8c9d4-x1k2z", code="200"),
        _metric(service="checkout", app="checkout", container="checkout", pod="checkout-7f9b8c9d4-x1k2z", code="500"),
        _metric(service="payments", app="payments", container="payments", pod="payments-5c2d1a8b7-m9q4w", code="200"),
    ], ["checkout, code=200", "checkout, code=500", "payments, code=200"]),
    # heterogeneous workloads (deployment vs statefulset): falls through cleanly to named
    ([_metric(deployment="api"), _metric(statefulset="db")], ["api", "db"]),
    # no workload at all: what differs, spelled out
    ([{TENANT: "shop", "code": "200"}, {TENANT: "shop", "code": "500"}], ["code=200", "code=500"]),
    # only the metric's name differs
    ([{"__name__": "up", TENANT: "a"}, {"__name__": "down", TENANT: "a"}], ["up", "down"]),
])
def test_two_series_are_told_apart_by_the_least_that_does_it(metrics, expected):
    assert short_labels(metrics, TENANT) == expected


def test_one_series_and_edge_values():
    assert short_labels([_metric(container="payments-worker")], TENANT) == ["payments-worker"]
    assert short_labels([{TENANT: "shop", "code": "500", "job": "api"}], TENANT) == ["code=500, job=api"]
    assert short_labels([{TENANT: "shop"}], TENANT) == ["series"]
    assert short_labels([], TENANT) == []
    # Whitespace-only __name__ and numeric 0 values handled cleanly.
    assert full_labels([{"__name__": "   "}], TENANT) == ["series"]
    assert short_labels([{"__name__": " "}, {"__name__": "  "}], TENANT) == ["series", "series"]
    assert short_labels([{TENANT: "shop", "exit_code": 0}, {TENANT: "shop", "exit_code": 1}], TENANT) == [
        "exit_code=0",
        "exit_code=1",
    ]


def test_series_that_nothing_tells_apart_keep_their_full_labels():
    same = [_metric(container="api"), _metric(container="api")]
    assert short_labels(same, TENANT) == full_labels(same, TENANT)


def test_the_locked_tenant_label_is_never_shown_even_when_workload_or_name():
    metrics = [{TENANT: "shop", "code": "200"}, {TENANT: "billing", "code": "200"}]
    said = " ".join([*short_labels(metrics, TENANT), *full_labels(metrics, TENANT)])
    assert "shop" not in said and "billing" not in said

    # Single series whose tenant_label is a workload key ("service") or "__name__".
    assert short_labels([{"service": "secret-tenant", "pod": "api-1"}], "service") == ["api-1"]
    assert "secret-tenant" not in full_labels([{"service": "secret-tenant", "pod": "api-1"}], "service")[0]
    assert full_labels([{"__name__": "secret-metric"}], "__name__") == ["series"]
    assert short_labels([{"__name__": "secret-metric"}], "__name__") == ["series"]


def _range_payload(*metrics: dict) -> dict:
    return {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [{"metric": metric, "values": [[1_760_000_000, "1"]]} for metric in metrics],
        },
    }


def _asked(monkeypatch, **labeller) -> list:
    async def _answer(*_args, **_kwargs):
        return _range_payload(
            _metric(container="api", reason="CrashLoopBackOff"),
            _metric(container="web", reason="CrashLoopBackOff"),
        )

    monkeypatch.setattr(adapters, "telemetry_get_json_async", _answer)
    monkeypatch.setattr(adapters, "build_auth_headers", lambda *_a, **_k: {})
    target = NS(
        engine="prometheus",
        tenant_label=TENANT,
        tenant_values=("shop",),
        auth_mode="none",
        credential=None,
        workspace_id="ws-1",
        base_url="https://prom.example.com",
    )
    data, _query = asyncio.run(adapters.query_datasource_async(target, query="up", shape_kind="series", **labeller))
    return [series["label"] for series in data["series"]]


def test_an_agents_read_keeps_the_label_every_series_shares(monkeypatch):
    """``reason=CrashLoopBackOff`` on every row is the answer a specialist asked for."""
    assert all("reason=CrashLoopBackOff" in label for label in _asked(monkeypatch))
    assert _asked(monkeypatch, labeller=short_labels) == ["api", "web"]


def test_query_datasource_defaults_to_full_labels_and_dashboard_runner_passes_short_labels(monkeypatch):
    sig = inspect.signature(adapters.query_datasource_async)
    assert sig.parameters["labeller"].default is full_labels

    seen: list = []

    async def _fake_materialize(_snap):
        return NS(engine="prometheus", tenant_label=TENANT, tenant_values=("shop",))

    async def _fake_query(_target, **kwargs):
        seen.append(kwargs.get("labeller"))
        return {"series": []}, "up"

    async def _fake_db_work(_fn, *_args):
        return None, NS()

    monkeypatch.setattr(runner, "materialize_target_async", _fake_materialize)
    monkeypatch.setattr(runner, "query_datasource_async", _fake_query)
    feed = NS(
        key="restarts",
        source={"kind": "datasource", "connection_id": "conn-1", "engine": "prometheus", "query": "up"},
        shape={"kind": "series"},
    )
    outcome = asyncio.run(runner.run_datasource_feed(feed, "ws-1", db_work=_fake_db_work))
    assert outcome.status == "ok"
    assert seen == [short_labels]


def test_a_tile_an_agent_may_not_read_still_says_neutral_names():
    raw = [{"label": label, "points": []} for label in ("payments-worker", "checkout-api")]
    assert telemetry_series_labels(raw, allow_real_labels=True, fallback_label="x") == ("payments-worker", "checkout-api")
    assert telemetry_series_labels(raw, allow_real_labels=False, fallback_label="x") == ("Series 1", "Series 2")
