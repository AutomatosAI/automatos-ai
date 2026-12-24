"""What ``main.py`` wraps around every request, outermost first, and what that order gives.

* CORS is outside the limits: a browser on another origin can read their 413 and 429, and its
  preflight costs neither a count nor a body check. The preflight's answer is kept for two hours.
* The widget's CORS is outside the app's, whose headers it replaces on the paths it covers.
* Compression is next to the routes, inside everything that splits or counts a body.
"""
from __future__ import annotations

import asyncio

import pytest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware

import main
from core.middleware.declared_body import DeclaredBodyLimitMiddleware

MB = 1024 * 1024
ORIGIN = "https://app.example.com"


def _names() -> list:
    return [entry.cls.__name__ for entry in main.app.user_middleware]


@pytest.mark.parametrize("outer, inner", [
    ("ApiStatsMiddleware", "ResponseHeadersMiddleware"),
    ("ResponseHeadersMiddleware", "WidgetCORSMiddleware"),  # which replaces Vary
    ("WidgetCORSMiddleware", "CORSMiddleware"),
    ("CORSMiddleware", "DeclaredBodyLimitMiddleware"),
    ("CORSMiddleware", "CappedBodyMiddleware"),
    ("CORSMiddleware", "AppRateLimitMiddleware"),
    ("CORSMiddleware", "WidgetRateLimitMiddleware"),
    ("CORSMiddleware", "UnhandledErrorMiddleware"),
    ("AppRateLimitMiddleware", "GZipMiddleware"),
    ("GZipMiddleware", "UnhandledErrorMiddleware"),
])
def test_one_layer_is_outside_the_other(outer, inner):
    names = _names()
    assert names.count(outer) == names.count(inner) == 1
    assert names.index(outer) < names.index(inner)


def test_only_the_rate_limit_runs_the_app_in_a_task_of_its_own():
    """``BaseHTTPMiddleware`` does, and passes a stream through a queue. slowapi's middleware is one,
    and steps aside while no limit applies."""
    assert [entry.cls.__name__ for entry in main.app.user_middleware
            if issubclass(entry.cls, BaseHTTPMiddleware)] == ["AppRateLimitMiddleware"]
    assert _names().count("RequestMetricsMiddleware") == 1


def _cors_kwargs() -> dict:
    (cors,) = [entry for entry in main.app.user_middleware if entry.cls is CORSMiddleware]
    return {**cors.kwargs, "allow_origins": [ORIGIN]}


def _answer(app, scope: dict) -> tuple:
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app({"type": "http", "root_path": "", "query_string": b"", **scope}, receive, send))
    headers = {name.decode().lower(): value.decode() for name, value in sent[0]["headers"]}
    return sent[0]["status"], headers


async def _never_reached(scope, receive, send):
    raise AssertionError("the request went past the limit")


def test_a_preflight_s_answer_is_kept_for_two_hours():
    status, headers = _answer(CORSMiddleware(_never_reached, **_cors_kwargs()), {
        "method": "OPTIONS", "path": "/api/agents",
        "headers": [(b"origin", ORIGIN.encode()), (b"access-control-request-method", b"GET"),
                    (b"access-control-request-headers", b"authorization,x-workspace-id")]})
    assert status == 200 and headers["access-control-allow-origin"] == ORIGIN
    assert headers["access-control-max-age"] == "7200"


def test_a_browser_on_another_origin_can_read_that_its_upload_was_too_large():
    limited = DeclaredBodyLimitMiddleware(_never_reached, limit_for=main._body_limit_for)
    status, headers = _answer(CORSMiddleware(limited, **_cors_kwargs()), {
        "method": "POST", "path": "/api/agents",
        "headers": [(b"origin", ORIGIN.encode()), (b"content-length", str(11 * MB).encode())]})
    assert status == 413 and headers["access-control-allow-origin"] == ORIGIN


@pytest.mark.parametrize("path, megabytes", [
    ("/api/v1/cli-hosts/host-1/tasks/42/files", 50),  # a session's deliverable: what its host is told
    ("/api/v1/cli-hosts/host-1/tasks/42/files/more", 10),
    ("/api/v1/cli-hosts/host-1/tasks/42/events", 10),
    ("/api/documents/upload", 50),
    ("/api/agents", 10),
])
def test_a_path_s_body_limit(path, megabytes):
    assert main._body_limit_for(path) == megabytes * MB


def test_a_session_file_s_limit_is_the_one_its_host_is_told():
    from services import session_uploads

    assert main._body_limit_for("/api/v1/cli-hosts/host-1/tasks/42/files") == session_uploads.max_file_bytes()
