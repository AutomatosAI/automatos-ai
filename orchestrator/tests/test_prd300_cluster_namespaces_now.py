"""PRD-309 Wave 2: a cluster datasource reads only the namespaces its workspace may read at the moment it runs.

* A namespace taken away after the datasource was saved is no longer read: its run is refused with a sentence,
  sync and async.
* A run whose namespaces are all still the workspace's goes on.
* When the proxy gives no answer nothing is read; a good answer is kept ``TELEMETRY_PROXY_NAMESPACES_CACHE_SECONDS``,
  then asked again.
* A namespace taken away clears the feed's stored figures, so its viewers no longer see them; so does an answer that
  allows no namespace (an empty list from the proxy, the proxy refusing the workspace, a static list that no longer
  names it), also when the run is stored on the second try. Nobody answering, or a reply not in the proxy's shape,
  keeps the last figures, as any failed run does.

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
from services.dashboards.feed_claims import Claimed, store_outcome
from services.dashboards.feed_run import FeedOutcome
from services.dashboards.telemetry import cluster_proxy, datasources, runner, ticker
from services.dashboards.telemetry.http_client import TelemetryHttpError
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
        if allowed is None:
            return dict(cluster_proxy._UNAVAILABLE)
        return cluster_proxy._defaults_payload("namespace", list(allowed))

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


def test_an_answer_allowing_no_namespace_clears_the_stored_figures(proxy, monkeypatch):
    _answers(monkeypatch, [])

    outcome, row = _stored_feed_after_a_run(monkeypatch, _snapshot(("payments",)))

    assert outcome.error == cluster_proxy.NAMESPACES_GONE and (row.data, row.fetched_at) == (None, None)


def test_a_workspace_the_static_list_no_longer_names_has_its_figures_cleared(proxy, monkeypatch):
    other = str(uuid.uuid4())
    monkeypatch.setattr(config, "TELEMETRY_PROXY_ALLOWED_WORKSPACES", json.dumps({other: ["payments"]}))

    outcome, row = _stored_feed_after_a_run(monkeypatch, _snapshot(("payments",)))

    assert outcome.error == cluster_proxy.NAMESPACES_GONE and (row.data, row.fetched_at) == (None, None)


def _proxy_replies(monkeypatch, reply):
    """The proxy's namespaces request answers ``reply``, or raises it when it is an error."""
    def get_json(*_args, **_kwargs):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(cluster_proxy, "build_auth_headers", lambda *_a, **_k: {})
    monkeypatch.setattr(cluster_proxy, "telemetry_get_json_sync", get_json)


def test_the_proxy_refusing_the_workspace_is_an_answer_that_allows_nothing(proxy, monkeypatch):
    _proxy_replies(monkeypatch, TelemetryHttpError("Telemetry datasource returned HTTP 403", status_code=403))
    assert cluster_proxy.get_cluster_proxy_defaults_sync(WS)["answered"] is True

    with pytest.raises(cluster_proxy.NamespacesGone):
        datasources.materialize_target_sync(_snapshot())


def test_a_proxy_that_fails_or_answers_out_of_shape_gave_no_answer(proxy, monkeypatch):
    for reply in (TelemetryHttpError("Telemetry datasource returned HTTP 503", status_code=503), ["payments"],
                  {"tenant_label": "namespace"}):
        monkeypatch.setattr(cluster_proxy, "_ANSWERED", {})
        _proxy_replies(monkeypatch, reply)
        with pytest.raises(PageProblem) as refused:
            datasources.materialize_target_sync(_snapshot())
        assert refused.value.message == cluster_proxy.NAMESPACES_UNKNOWN
        assert not isinstance(refused.value, cluster_proxy.NamespacesGone)

    _proxy_replies(monkeypatch, {"tenant_label": "namespace", "allowed_namespaces": ["payments"]})
    monkeypatch.setattr(cluster_proxy, "_ANSWERED", {})
    datasources.materialize_target_sync(_snapshot())


def test_figures_are_cleared_when_the_run_is_stored_on_the_second_try(monkeypatch):
    earlier = datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc)
    row = NS(data={"value": 7}, fetched_at=earlier, failures=0, error=None, status="ok", duration_ms=3, tried_at=earlier)
    tries = []

    def settle(_db, _item, outcome, now, _expected):
        tries.append(outcome)
        if len(tries) == 1:
            raise RuntimeError("the first store could not be written")
        store_outcome(row, outcome, now)
        return True, None

    async def work(fn, *args):
        return fn(None, *args)

    async def run(*_args, **_kwargs):
        return FeedOutcome("unavailable", None, cluster_proxy.NAMESPACES_GONE, 4, clears_data=True)

    monkeypatch.setattr(ticker, "_settle_if_current", settle)
    monkeypatch.setattr(ticker, "_datasource_revision", lambda *_a: None)
    item = Claimed(dashboard_id=uuid.uuid4(), workspace_id=WS, feed=_feed())
    asyncio.run(ticker._execute_one_claimed(item, work, datetime(2026, 12, 23, tzinfo=timezone.utc), run,
                                            asyncio.Semaphore(1)))

    assert len(tries) == 2 and tries[1].clears_data is True
    assert (row.data, row.fetched_at) == (None, None)
