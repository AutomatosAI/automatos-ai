"""PRD-308 §5.2: a telemetry read on the single-operator install, and the answers it reads.

* The operator's ``WEB_ACCESS_DENY`` list holds on the local install's own path too: a denied host (or one under it)
  is refused before any address is looked up; a host that only looks like it is left alone.
* An answer sent encoded (gzip, br, ...) is refused before a byte of it is read, sync and async; an unencoded one,
  or one that names ``identity``, is read as before.

No network: the address lookup and the HTTP client are replaced.
"""
from __future__ import annotations

import asyncio
import socket

import httpx
import pytest

from config import config
from services.dashboards.telemetry import http_client
from services.dashboards.telemetry.http_client import TelemetryHttpError, TelemetryUrlRefused

LOCAL_URL = "http://127.0.0.1:9090"


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


def test_a_host_on_the_deny_list_is_refused_on_the_local_path(local, monkeypatch):
    looked_up = []
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", ("prom.example.com",))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: looked_up.append(a) or [])

    for url in ("http://prom.example.com:9090", "http://eu.prom.example.com:9090"):
        with pytest.raises(TelemetryUrlRefused, match="WEB_ACCESS_DENY"):
            http_client.resolve_telemetry_target(url)
        with pytest.raises(TelemetryUrlRefused, match="WEB_ACCESS_DENY"):
            asyncio.run(http_client.resolve_telemetry_target_async(url))
    assert looked_up == []


def test_a_host_that_only_looks_like_a_denied_one_still_resolves(local, monkeypatch):
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", ("prom.example.com",))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 9090))])

    target = http_client.resolve_telemetry_target("http://notprom.example.com:9090")

    assert target.ok and target.ip == "127.0.0.1"


class _Answer:
    """A streamed answer: its status, headers and chunks, recording whether a chunk was read."""

    def __init__(self, headers: dict, body: bytes = b'{"status": "success"}'):
        self.status_code = 200
        self.headers = httpx.Headers(headers)
        self._body = body
        self.read = False

    def iter_bytes(self):
        self.read = True
        yield self._body

    async def aiter_bytes(self):
        self.read = True
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _Client:
    def __init__(self, answer: _Answer):
        self._answer = answer

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, headers=kwargs.get("headers"), extensions=kwargs.get("extensions"))

    def stream(self, *args, **kwargs):
        return self._answer


def _served(monkeypatch, answer: _Answer) -> None:
    monkeypatch.setattr(httpx, "Client", lambda **kw: _Client(answer))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _Client(answer))


@pytest.mark.parametrize("encoding", ["gzip", "br", "deflate", "GZIP"])
def test_an_encoded_answer_is_refused_before_it_is_read(local, monkeypatch, encoding):
    answer = _Answer({"Content-Encoding": encoding})
    _served(monkeypatch, answer)

    with pytest.raises(TelemetryHttpError, match="encoded"):
        http_client.telemetry_get_json_sync(LOCAL_URL, "/api/v1/query", [])
    with pytest.raises(TelemetryHttpError, match="encoded"):
        asyncio.run(http_client.telemetry_get_json_async(LOCAL_URL, "/api/v1/query", []))
    assert answer.read is False


@pytest.mark.parametrize("headers", [{}, {"Content-Encoding": "identity"}])
def test_an_unencoded_answer_is_read(local, monkeypatch, headers):
    _served(monkeypatch, _Answer(headers))

    assert http_client.telemetry_get_json_sync(LOCAL_URL, "/api/v1/query", []) == {"status": "success"}
    assert asyncio.run(http_client.telemetry_get_json_async(LOCAL_URL, "/api/v1/query", [])) == {"status": "success"}
