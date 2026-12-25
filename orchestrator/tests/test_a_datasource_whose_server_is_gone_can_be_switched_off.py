"""A telemetry datasource's address and namespaces are checked when a change makes it read somewhere new.

A server that was taken down, or a cluster namespace the workspace lost, never keeps a person from renaming the
datasource or switching it off, also when the form sends its unchanged fields again. A new address, auth mode or scope
is checked as before, and so is switching it on.

No network: the datasources are rows of an in-memory SQLite database (``test_prd300_datasource_credentials``' fixture),
and the address check is replaced.
"""
from __future__ import annotations

import json

import pytest

from config import config
from services.dashboards.telemetry import datasources
from services.dashboards.telemetry.datasources import NewDatasource, create_datasource, update_datasource
from services.dashboards.telemetry.http_client import TelemetryUrlRefused
from services.module_host.module_pages import UNFIT, PageProblem
from tests.test_prd300_datasource_credentials import _datasource, db  # noqa: F401
from tests.test_prd309_w2_tools_datasources import WS_A, _caller

GONE = "Could not resolve telemetry host"
PROXY = "http://telemetry-proxy.example.com:8090"


def _server_is_gone(monkeypatch):
    def refused(_url):
        raise TelemetryUrlRefused(GONE)

    monkeypatch.setattr(datasources, "resolve_telemetry_target", refused)


def _changed(session, made, patch):
    return update_datasource(session, _caller(WS_A), made["id"], patch)


@pytest.mark.parametrize("change", [{"is_enabled": False}, {"name": "Old Prom"}, {"min_interval_seconds": 3600}])
@pytest.mark.parametrize("resent", [(), ("base_url", "auth_mode", "tenant_label", "tenant_values")])
def test_it_can_be_renamed_and_switched_off(db, monkeypatch, change, resent):  # noqa: F811
    made = _datasource(db, credential="tok-inline")
    _server_is_gone(monkeypatch)

    updated = _changed(db, made, {**{field: made[field] for field in resent}, **change})

    assert all(updated[field] == value for field, value in change.items())
    assert updated["base_url"] == made["base_url"]


@pytest.mark.parametrize("change", [
    {"base_url": "https://prom.example.com/prometheus"}, {"auth_mode": "proxy_token"}, {"tenant_label": "team"},
    {"tenant_values": ["prod", "staging"]},
])
def test_a_change_of_what_it_reads_is_checked(db, monkeypatch, change):  # noqa: F811
    made = _datasource(db, credential="tok-inline")
    _server_is_gone(monkeypatch)

    with pytest.raises(PageProblem) as refused:
        _changed(db, made, change)

    assert (refused.value.status, refused.value.message) == (UNFIT, GONE)


def test_switching_it_on_again_is_checked(db, monkeypatch):  # noqa: F811
    made = _datasource(db, credential="tok-inline")
    _server_is_gone(monkeypatch)
    _changed(db, made, {"is_enabled": False})

    with pytest.raises(PageProblem) as refused:
        _changed(db, made, {"is_enabled": True})

    assert refused.value.message == GONE


def _namespaces(monkeypatch, *allowed):
    monkeypatch.setattr(config, "TELEMETRY_PROXY_ALLOWED_WORKSPACES", json.dumps({str(WS_A): list(allowed)}))


def test_a_cluster_datasource_whose_namespace_was_taken_away_can_be_switched_off_and_not_on(
        db, monkeypatch, tmp_path):  # noqa: F811
    token = tmp_path / "proxy-token"
    token.write_text("tok-live", encoding="utf-8")
    monkeypatch.setattr(config, "TELEMETRY_PROXY_URL", PROXY)
    monkeypatch.setattr(config, "TELEMETRY_PROXY_AUTH_FILE", str(token))
    monkeypatch.setattr(config, "TELEMETRY_PROXY_TENANT_LABEL", "namespace")
    _namespaces(monkeypatch, "payments")
    made = create_datasource(db, _caller(WS_A), NewDatasource(
        name="Cluster Prom", engine="prometheus", base_url=PROXY, tenant_label="namespace",
        tenant_values=["payments"], auth_mode="cluster_proxy"))
    _namespaces(monkeypatch, "orders")

    assert _changed(db, made, {"is_enabled": False, "name": "Cluster, off"})["is_enabled"] is False

    for refused_change in ({"is_enabled": True}, {"credential": "tok-own"}, {"credential_id": 7}):
        with pytest.raises(PageProblem) as refused:
            _changed(db, made, refused_change)
        assert refused.value.status == UNFIT
