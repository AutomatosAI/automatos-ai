"""PRD-309 Wave 2: a cluster datasource reads only the namespaces its workspace may read at the moment it runs.

* A namespace taken away after the datasource was saved is no longer read: its run is refused with a sentence,
  sync and async.
* A run whose namespaces are all still the workspace's goes on.
* When the proxy gives no answer nothing is read; a good answer is kept ``TELEMETRY_PROXY_NAMESPACES_CACHE_SECONDS``,
  then asked again.
* A namespace taken away clears the feed's stored figures, so its viewers no longer see them; a check that could
  not be made keeps the last figures, as any failed run does.

No network: the proxy's answer is replaced; the datasource is a detached snapshot.
"""
from __future__ import annotations

import asyncio
import json
import uuid

from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from config import config
from services.dashboards.feed_claims import store_outcome
from services.dashboards.telemetry import cluster_proxy, datasources, runner
from services.dashboards.telemetry.datasources import DatasourceSnapshot
from services.module_host.module_pages import PageProblem

WS = uuid.UUID("44444444-4444-4444-4444-444444444444")
PROXY = "http://telemetry-proxy.automatos.svc:8090"


@pytest.fixture
def proxy(tmp_path, monkeypatch):
    token = tmp_path / "proxy-token"
    token.write_text("tok-live", encoding="utf-8")
    monkeypatch.setattr(config, "TELEMETRY_PROXY_URL", PROXY)
    monkeypatch.setattr(config, "TELEMETRY_PROXY_AUTH_FILE", str(token))
    monkeypatch.setattr(config, "TELEMETRY_PROXY_TENANT_LABEL", "namespace")
    monkeypatch.setattr(config, "TELEMETRY_PROXY_ALLOWED_WORKSPACES", "")
    monkeypatch.setattr(config, "TELEMETRY_PROXY_NAMESPACES_CACHE_SECONDS", 60)
    monkeypatch.setattr(cluster_proxy, "_ANSWERED", {})


def _answers(monkeypatch, *allowed_each_time):
    """The proxy answers each list in turn (None: no answer); returns how many times it was asked."""
    asked = []

    def answer(workspace_id):
        allowed = allowed_each_time[min(len(asked), len(allowed_each_time) - 1)]
        asked.append(workspace_id)
        return cluster_proxy._defaults_payload("namespace", list(allowed or []))

    async def answer_async(workspace_id):
        return answer(workspace_id)

    monkeypatch.setattr(cluster_proxy, "get_cluster_proxy_defaults_sync", answer)
    monkeypatch.setattr(cluster_proxy, "get_cluster_proxy_defaults_async", answer_async)
    return asked


def _snapshot(values=("payments",)) -> DatasourceSnapshot:
    return DatasourceSnapshot(
        connection_id=str(uuid.uuid4()), workspace_id=WS, name="Cluster Prom", engine="prometheus", base_url=PROXY,
        auth_mode="cluster_proxy", credential_encrypted=None, bound_credential=None, tenant_label="namespace",
        tenant_values=tuple(values), allow_agent_read=False)


def test_a_namespace_taken_away_since_the_save_is_not_read(proxy, monkeypatch):
    _answers(monkeypatch, ["orders"])

    with pytest.raises(PageProblem) as refused:
        datasources.materialize_target_sync(_snapshot(("payments",)))
    assert refused.value.message == cluster_proxy.NAMESPACES_GONE

    with pytest.raises(PageProblem) as refused_async:
        asyncio.run(datasources.materialize_target_async(_snapshot(("orders", "payments"))))
    assert refused_async.value.message == cluster_proxy.NAMESPACES_GONE


def test_namespaces_still_the_workspaces_are_read(proxy, monkeypatch):
    _answers(monkeypatch, ["orders", "payments"])

    target = datasources.materialize_target_sync(_snapshot(("payments",)))
    assert (target.tenant_values, target.credential) == (("payments",), None)
    assert asyncio.run(datasources.materialize_target_async(_snapshot(("orders",)))).tenant_values == ("orders",)


def test_no_answer_from_the_proxy_reads_nothing_and_is_asked_again(proxy, monkeypatch):
    asked = _answers(monkeypatch, None, ["payments"])

    with pytest.raises(PageProblem) as refused:
        datasources.materialize_target_sync(_snapshot())
    assert refused.value.message == cluster_proxy.NAMESPACES_UNKNOWN

    datasources.materialize_target_sync(_snapshot())
    assert len(asked) == 2


def test_an_answer_is_kept_for_the_cache_seconds_then_asked_again(proxy, monkeypatch):
    asked = _answers(monkeypatch, ["payments"], ["orders"])
    clock = [1000.0]
    monkeypatch.setattr(cluster_proxy.time, "monotonic", lambda: clock[0])

    datasources.materialize_target_sync(_snapshot())
    clock[0] += 59
    datasources.materialize_target_sync(_snapshot())
    assert len(asked) == 1

    clock[0] += 2
    with pytest.raises(PageProblem) as refused:
        datasources.materialize_target_sync(_snapshot())
    assert refused.value.message == cluster_proxy.NAMESPACES_GONE and len(asked) == 2


def test_a_static_list_is_read_each_time(proxy, monkeypatch):
    monkeypatch.setattr(config, "TELEMETRY_PROXY_ALLOWED_WORKSPACES", json.dumps({str(WS): ["payments"]}))
    datasources.materialize_target_sync(_snapshot())

    monkeypatch.setattr(config, "TELEMETRY_PROXY_ALLOWED_WORKSPACES", json.dumps({str(WS): ["orders"]}))
    with pytest.raises(PageProblem) as refused:
        datasources.materialize_target_sync(_snapshot())
    assert refused.value.message == cluster_proxy.NAMESPACES_GONE


def _feed():
    return NS(key="pods", source={"kind": "datasource", "connection_id": "conn-1", "engine": "prometheus",
                                  "query": "up"}, shape={"kind": "value"})


def _stored_feed_after_a_run(monkeypatch, snapshot):
    """A feed with figures stored from an earlier run, after one more run of its datasource."""

    async def db_work(_fn, *_args):
        return None, snapshot

    monkeypatch.setattr(runner, "query_datasource_async", lambda *_a, **_k: pytest.fail("nothing is read"))
    outcome = asyncio.run(runner.run_datasource_feed(_feed(), WS, db_work=db_work))
    earlier = datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc)
    row = NS(data={"value": 7}, fetched_at=earlier, failures=0, error=None, status="ok", duration_ms=3, tried_at=earlier)
    store_outcome(row, outcome, datetime(2026, 12, 23, 9, 0, tzinfo=timezone.utc))
    return outcome, row


def test_a_namespace_taken_away_clears_the_feeds_stored_figures(proxy, monkeypatch):
    _answers(monkeypatch, ["orders"])

    outcome, row = _stored_feed_after_a_run(monkeypatch, _snapshot(("payments",)))

    assert outcome.clears_data is True and outcome.error == cluster_proxy.NAMESPACES_GONE
    assert (row.data, row.fetched_at, row.status) == (None, None, "unavailable")


def test_a_check_that_could_not_be_made_keeps_the_last_figures(proxy, monkeypatch):
    _answers(monkeypatch, None)

    outcome, row = _stored_feed_after_a_run(monkeypatch, _snapshot(("payments",)))

    assert outcome.clears_data is False and outcome.error == cluster_proxy.NAMESPACES_UNKNOWN
    assert row.data == {"value": 7} and row.fetched_at is not None and row.status == "unavailable"
