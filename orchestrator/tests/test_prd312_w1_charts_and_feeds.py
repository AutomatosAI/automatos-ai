"""PRD-312 Wave 1 — Dashboard feed error hints & concise batch telemetry series labels."""
from __future__ import annotations

import pytest

from services.dashboards.feeds.definition import checked_feeds
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.telemetry.adapters import _shape_loki_payload, _shape_prometheus_range
from services.dashboards.telemetry.series_labels import short_labels


def test_unknown_kind_error_mentions_datasource():
    with pytest.raises(FeedRefused) as exc:
        checked_feeds({"m": {"source": {"kind": "prometheus"}, "shape": {"kind": "series"}}})
    assert "datasource" in exc.value.message


def test_unknown_feed_key_mentions_thresholds_and_alert():
    with pytest.raises(FeedRefused) as exc:
        checked_feeds({
            "m": {
                "source": {"kind": "automatos", "read": "board_stats"},
                "shape": {"kind": "number", "agg": "count"},
                "bogus": 1,
            }
        })
    assert "thresholds" in exc.value.message
    assert "alert" in exc.value.message


def test_datasource_id_typo_gives_explicit_connection_id_hint():
    with pytest.raises(FeedRefused) as exc:
        checked_feeds({
            "m": {
                "source": {
                    "kind": "datasource",
                    "datasource_id": "ab69f009-ea55-4cee-b68d-7e46ce8729d3",
                    "engine": "prometheus",
                    "query": "up",
                },
                "shape": {"kind": "series"},
            }
        })
    assert "connection_id" in exc.value.message
    assert "datasource_id" in exc.value.message


def test_batch_series_labels_prefers_concise_unique_service_name_and_hides_tenant():
    metrics = [
        {"__name__": "process_resident_memory_bytes", "service": "automatos-api", "job": "automatos-api", "instance": "automatos_backend:8000", "namespace": "local-demo"},
        {"__name__": "process_resident_memory_bytes", "service": "prometheus", "job": "prometheus", "instance": "localhost:9090", "namespace": "local-demo"},
    ]
    labels = short_labels(metrics, "namespace")
    assert labels == ["automatos-api", "prometheus"]
    assert all("local-demo" not in lbl for lbl in labels)


def test_batch_series_labels_disambiguates_when_preferred_key_collides():
    metrics = [
        {"__name__": "http_requests_total", "service": "api", "status": "200", "namespace": "prod"},
        {"__name__": "http_requests_total", "service": "api", "status": "500", "namespace": "prod"},
    ]
    labels = short_labels(metrics, "namespace")
    assert labels == ["status=200", "status=500"]
    assert all("prod" not in lbl for lbl in labels)


def test_shape_prometheus_range_uses_full_labels_by_default_and_short_labels_when_requested():
    payload = {
        "status": "success",
        "data": {
            "result": [
                {
                    "metric": {"__name__": "up", "service": "automatos-api", "instance": "automatos_backend:8000", "namespace": "local-demo"},
                    "values": [[1797896837, "1"]],
                }
            ]
        },
    }
    full = _shape_prometheus_range(payload, "namespace")
    assert "instance=automatos_backend:8000" in full["series"][0]["label"]
    assert "service=automatos-api" in full["series"][0]["label"]
    short = _shape_prometheus_range(payload, "namespace", labeller=short_labels)
    assert short["series"][0]["label"] == "automatos-api"


def test_batch_series_labels_respects_tenant_label_even_when_in_preferred_keys():
    metrics = [
        {"__name__": "http_requests_total", "service": "secret-tenant-a", "pod": "api-1"},
        {"__name__": "http_requests_total", "service": "secret-tenant-b", "pod": "api-2"},
    ]
    labels = short_labels(metrics, "service")
    assert labels == ["api-1", "api-2"]
    assert all("secret-tenant" not in lbl for lbl in labels)


def test_batch_series_labels_handles_empty_and_none_values():
    assert short_labels([], "namespace") == []
    metrics = [
        {"__name__": "up", "service": None, "job": "", "namespace": "prod"},
        {"__name__": "up", "service": None, "job": "", "namespace": "prod"},
    ]
    labels = short_labels(metrics, "namespace")
    assert len(labels) == 2
    assert all("prod" not in lbl for lbl in labels)


def test_loki_matrix_uses_short_labels_when_requested():
    payload = {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [
                {
                    "metric": {"app": "checkout", "namespace": "prod"},
                    "values": [[1797896837, "4"]],
                }
            ],
        },
    }
    shaped = _shape_loki_payload(payload, "series", "namespace", 50, labeller=short_labels)
    assert shaped["series"][0]["label"] == "checkout"
