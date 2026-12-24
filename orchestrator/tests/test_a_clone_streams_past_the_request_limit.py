"""A clone or fetch through the git proxy is passed on as it arrives, under its own limit.

* A pack larger than the limit on a request's body comes through whole, and the proxy reads the next piece of it
  only when the last one has been taken.
* A pack past the pack's own limit, or one upstream stops sending, breaks the stream off: the upstream connection is
  let go, and the fetch is audited as failed.
* A fetch that cannot be audited passes none of the pack on.
* The route a sandbox's Git calls streams it: a pack larger than the limit on a request's body is answered whole.

No network and no database: upstream is an ``httpx.MockTransport``, and the grant, the token and the audit stand in.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import git_proxy as git_proxy_api
from config import config
from core.database.database import get_db
from services.git_proxy import proxy
from services.git_proxy.proxy import GitProxyError, stream_upload_pack

PIECE = b"p" * 1024
PIECES = 5
REQUEST_LIMIT = 2048
WANT = b"0032want " + b"a" * 40 + b"\n00000009done\n"


class _Pack(httpx.AsyncByteStream):
    """An upstream pack that counts the pieces it handed out and knows whether it was closed. ``fails_after``: the
    pieces after which upstream goes away."""

    def __init__(self) -> None:
        self.sent, self.closed, self.fails_after = 0, False, PIECES

    async def __aiter__(self):
        for _ in range(PIECES):
            if self.sent == self.fails_after:
                raise httpx.ReadError("upstream went away")
            self.sent += 1
            yield PIECE

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def upstream(monkeypatch) -> NS:
    pack, audits, asked = _Pack(), [], []

    async def _token(_db, _grant, *, write, transport=None):
        return "https://github.com", "read-token"

    def _answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, headers={"content-type": "application/x-git-upload-pack-result"}, stream=pack)

    monkeypatch.setattr(proxy, "verify_git_grant", lambda _db, **_kw: NS(repo="acme/demo"))
    monkeypatch.setattr(proxy, "_mint_upstream_auth", _token)
    monkeypatch.setattr(proxy, "_audit_proxy_event", lambda _db, _grant, **kw: audits.append(kw))
    return NS(pack=pack, audits=audits, asked=asked, transport=httpx.MockTransport(_answer))


def _request(upstream: NS) -> dict:
    return {"grant_id": "g-1", "raw_token": "t-1", "owner": "acme", "repo": "demo", "raw_body": WANT,
            "content_type": "application/x-git-upload-pack-request", "max_body_bytes": REQUEST_LIMIT,
            "transport": upstream.transport}


def _audited(upstream: NS) -> list:
    return [(a["action"], a["success"]) for a in upstream.audits]


def test_a_pack_larger_than_the_request_limit_comes_through_as_it_arrives(upstream):
    async def _clone():
        res = await stream_upload_pack(None, **_request(upstream))
        first = await anext(res.chunks)
        sent_by_then = upstream.pack.sent
        return res, sent_by_then, first + b"".join([chunk async for chunk in res.chunks])

    res, sent_by_then, body = asyncio.run(_clone())

    assert (res.status_code, res.content_type) == (200, "application/x-git-upload-pack-result")
    assert body == PIECE * PIECES and len(body) > REQUEST_LIMIT
    assert sent_by_then == 1, "the rest of the pack was not read ahead of the client"
    assert upstream.pack.closed
    [request] = upstream.asked
    assert (str(request.url), request.content) == ("https://github.com/acme/demo.git/git-upload-pack", WANT)
    assert _audited(upstream) == [("git_proxy_fetch", True)]


def test_a_pack_past_its_own_limit_breaks_the_stream_off_and_lets_upstream_go(upstream):
    got = []

    async def _clone():
        res = await stream_upload_pack(None, max_pack_bytes=2 * len(PIECE), **_request(upstream))
        async for chunk in res.chunks:
            got.append(chunk)

    with pytest.raises(GitProxyError):
        asyncio.run(_clone())

    assert got == [PIECE, PIECE] and upstream.pack.closed
    assert _audited(upstream) == [("git_proxy_fetch", True), ("git_proxy_fetch", False)]
    assert "byte cap" in upstream.audits[-1]["error_message"]


def test_a_pack_upstream_stops_sending_is_audited_as_failed(upstream):
    upstream.pack.fails_after = 1

    async def _clone():
        res = await stream_upload_pack(None, **_request(upstream))
        return [chunk async for chunk in res.chunks]

    with pytest.raises(httpx.ReadError):
        asyncio.run(_clone())

    assert upstream.pack.closed
    assert _audited(upstream) == [("git_proxy_fetch", True), ("git_proxy_fetch", False)]
    assert upstream.audits[-1]["error_message"] == "upstream went away"


def test_a_fetch_that_cannot_be_audited_passes_nothing_on(upstream, monkeypatch):
    def _refused(_db, _grant, **_kw):
        raise GitProxyError("Fail-closed audit logging failed", status_code=503)

    monkeypatch.setattr(proxy, "_audit_proxy_event", _refused)

    with pytest.raises(GitProxyError) as refused:
        asyncio.run(stream_upload_pack(None, **_request(upstream)))

    assert refused.value.status_code == 503
    assert upstream.pack.sent == 0 and upstream.pack.closed


def test_the_route_answers_a_pack_larger_than_the_request_limit(upstream, monkeypatch):
    opened = proxy._open_upstream

    async def _open_here(method, url, **sent):
        return await opened(method, url, **{**sent, "transport": upstream.transport})

    monkeypatch.setattr(proxy, "_open_upstream", _open_here)
    monkeypatch.setattr(config, "GIT_PROXY_MAX_BODY_BYTES", REQUEST_LIMIT)
    app = FastAPI()
    app.include_router(git_proxy_api.router)
    app.dependency_overrides[get_db] = lambda: None

    answer = TestClient(app).post("/api/git-proxy/g-1/acme/demo.git/git-upload-pack", content=WANT,
                                  headers={"Authorization": "Bearer t-1"})

    assert answer.status_code == 200
    assert answer.headers["content-type"] == "application/x-git-upload-pack-result"
    assert answer.content == PIECE * PIECES
    assert upstream.pack.closed and _audited(upstream) == [("git_proxy_fetch", True)]
