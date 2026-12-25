"""The app's own middleware (``core/middleware``), driven over ASGI.

Each hands a stream's chunks on as they come and touches only the response's start. The headers,
the refusals, the numbers and the 500 are what the ``@app.middleware("http")`` functions gave.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from prometheus_client import REGISTRY

from core.middleware import api_stats, declared_body, response_headers
from core.middleware.request_metrics import RequestMetricsMiddleware
from core.middleware.unhandled_errors import UnhandledErrorMiddleware

START = {"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]}
CHUNKS = [{"type": "http.response.body", "body": b"one", "more_body": True},
          {"type": "http.response.body", "body": b"two", "more_body": True}]
END = {"type": "http.response.body", "body": b"", "more_body": False}


def _scope(path="/api/things", method="GET", **headers) -> dict:
    raw = [(name.replace("_", "-").encode(), value.encode()) for name, value in headers.items()]
    return {"type": "http", "method": method, "path": path, "root_path": "", "query_string": b"", "headers": raw}


def _app(*messages, error=None):
    async def app(scope, receive, send):
        for message in messages:
            await send(message)
        if error:
            raise error
    return app


def _run(app, scope=None, raises=None) -> list:
    sent = []

    async def send(message):
        sent.append(message)

    if raises:
        with pytest.raises(raises):
            asyncio.run(app(scope or _scope(), None, send))
    else:
        asyncio.run(app(scope or _scope(), None, send))
    return sent


LAYERS = [
    UnhandledErrorMiddleware,
    lambda app: api_stats.ApiStatsMiddleware(app, api_stats.new_stats()),
    lambda app: declared_body.DeclaredBodyLimitMiddleware(app, limit_for=lambda path: 10),
    response_headers.ResponseHeadersMiddleware,
    RequestMetricsMiddleware,
]


@pytest.mark.parametrize("layer", LAYERS)
def test_a_stream_s_chunks_are_handed_on_as_they_came(layer):
    sent = _run(layer(_app(START, *CHUNKS, END)))
    assert sent[1:] == [*CHUNKS, END] and sent[0]["status"] == 200


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("kind", ["websocket", "lifespan"])
def test_anything_but_an_http_request_goes_straight_through(layer, kind):
    handed = []

    async def app(scope, receive, send):
        handed.append((scope, receive, send))

    scope, receive, send = {"type": kind}, object(), object()
    asyncio.run(layer(app)(scope, receive, send))
    assert handed == [(scope, receive, send)]


# ---------------------------------------------------------------- an unhandled error


def test_an_error_before_the_answer_is_a_json_500():
    start, body = _run(UnhandledErrorMiddleware(_app(error=RuntimeError("no"))), _scope(x_request_id="req-1"))
    assert start["status"] == 500 and json.loads(body["body"])["request_id"] == "req-1"


def test_a_stream_that_fails_part_way_is_ended_and_the_error_goes_on():
    sent = _run(UnhandledErrorMiddleware(_app(START, CHUNKS[0], error=RuntimeError("no"))), raises=RuntimeError)
    assert sent == [START, CHUNKS[0], END]


def test_a_body_that_promised_a_length_is_not_ended_short():
    start = {**START, "headers": [(b"content-length", b"6")]}
    sent = _run(UnhandledErrorMiddleware(_app(start, CHUNKS[0], error=RuntimeError("no"))), raises=RuntimeError)
    assert sent == [start, CHUNKS[0]]


# ---------------------------------------------------------------- a declared body length


@pytest.mark.parametrize("length, status, detail", [
    ("11", 413, "Payload too large"), ("ten", 400, "Invalid Content-Length header"),
])
def test_a_body_too_large_by_its_header_is_refused_unread(length, status, detail):
    start, body = _run(declared_body.DeclaredBodyLimitMiddleware(_app(START, END), limit_for=lambda path: 10),
                       _scope(method="POST", content_length=length))
    assert start["status"] == status and json.loads(body["body"]) == {"detail": detail}


@pytest.mark.parametrize("headers", [{"content_length": "10"}, {}])
def test_a_body_within_the_limit_or_with_no_length_goes_on(headers):
    layer = declared_body.DeclaredBodyLimitMiddleware(_app(START, END), limit_for=lambda path: 10)
    assert _run(layer, _scope(method="POST", **headers)) == [START, END]


# ---------------------------------------------------------------- the headers


def _headers(monkeypatch, environment="development", *given) -> dict:
    monkeypatch.setattr(response_headers.config, "ENVIRONMENT", environment)
    message = {**START, "headers": list(given)}
    (start,) = _run(response_headers.ResponseHeadersMiddleware(_app(message)))
    assert message["headers"] == list(given)  # the app's own message is left as it was
    assert len(start["headers"]) == len(dict(start["headers"]))  # each header once
    return {name.decode(): value.decode() for name, value in start["headers"]}


def test_every_answer_carries_the_security_headers(monkeypatch):
    assert _headers(monkeypatch) == {
        "x-content-type-options": "nosniff", "x-frame-options": "DENY",
        "referrer-policy": "strict-origin-when-cross-origin", "permissions-policy": "camera=(), geolocation=()",
        "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
    }


def test_production_adds_strict_transport(monkeypatch):
    assert _headers(monkeypatch, "production")["strict-transport-security"] == (
        "max-age=63072000; includeSubDomains; preload")


def test_a_route_s_own_policy_is_kept(monkeypatch):
    given = _headers(monkeypatch, "development", (b"content-security-policy", b"sandbox"))
    assert given["content-security-policy"] == "default-src 'none'; sandbox; frame-ancestors 'none'"


def test_a_compressed_answer_says_it_varies_by_what_the_caller_reads(monkeypatch):
    """The widget's CORS layer puts its own Vary in place of the one compression set."""
    raw = [(b"content-encoding", b"gzip"), (b"vary", b"Origin")]
    monkeypatch.setattr(response_headers.config, "ENVIRONMENT", "development")
    said = [value for name, value in response_headers.with_response_headers(raw) if name == b"vary"]
    assert said == [b"Origin", b"Accept-Encoding"]

    once = [(b"content-encoding", b"gzip"), (b"vary", b"Accept-Encoding, Origin")]
    assert [v for n, v in response_headers.with_response_headers(once) if n == b"vary"] == [b"Accept-Encoding, Origin"]


# ---------------------------------------------------------------- the numbers


def test_an_error_nothing_answered_counts_as_a_500():
    table = api_stats.new_stats()
    _run(api_stats.ApiStatsMiddleware(_app(error=RuntimeError("no")), table), raises=RuntimeError)
    assert dict(table["GET unmatched"]["status_codes"]) == {500: 1} and table["GET unmatched"]["error_count"] == 1


@pytest.mark.parametrize("scope", [_scope("/docs"), _scope("/openapi.json"), _scope(method="OPTIONS")])
def test_the_docs_and_preflights_are_not_counted(scope):
    table = api_stats.new_stats()
    _run(api_stats.ApiStatsMiddleware(_app(START, END), table), scope)
    assert not table


def test_a_full_table_takes_no_new_endpoint_but_still_counts_the_ones_it_has():
    table = api_stats.new_stats()
    for n in range(api_stats.MAX_ENDPOINTS + 1):
        api_stats.record_call(table, f"GET /{n}", 1.0, 200)
    api_stats.record_call(table, "GET /new", 1.0, 200)
    api_stats.record_call(table, "GET /0", 3.0, 200)
    assert "GET /new" not in table and len(table) == api_stats.MAX_ENDPOINTS + 1
    assert (table["GET /0"]["call_count"], table["GET /0"]["avg_time"], table["GET /0"]["max_time"]) == (2, 2.0, 3.0)


def _sample(name, **labels) -> float:
    return REGISTRY.get_sample_value(name, {"method": "GET", **labels}) or 0.0


def _numbers(path, status) -> tuple:
    return (_sample("automatos_http_requests_total", endpoint=path, status_code=str(status)),
            _sample("automatos_http_request_duration_seconds_count", endpoint=path),
            _sample("automatos_http_requests_in_progress"))


def test_the_request_metrics_count_and_time_an_answer_once():
    path, before = "/metrics-answered", _sample("automatos_http_requests_in_progress")
    _run(RequestMetricsMiddleware(_app(START, *CHUNKS, END)), _scope(path))
    assert _numbers(path, 200) == (1, 1, before)


def test_the_request_metrics_count_a_request_that_raised_as_a_500_with_no_time():
    path, before = "/metrics-raised", _sample("automatos_http_requests_in_progress")
    _run(RequestMetricsMiddleware(_app(error=RuntimeError("no"))), _scope(path), raises=RuntimeError)
    assert _numbers(path, 500) == (1, 0, before)
