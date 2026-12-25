"""A chunked body on any path is held to the limit a declared length is (``core/security/body_limit.py``).

``main.py`` passes ``_body_limit_for`` to ``CappedBodyMiddleware`` as ``chunked_limit_for``, so a body
sent with ``Transfer-Encoding: chunked`` outside ``PATH_BODY_LIMITS`` is counted against the same limit
``DeclaredBodyLimitMiddleware`` holds a ``Content-Length`` to on that path: 413 past it, and the app never reads
past it. Requests without chunking, the capped prefixes, websocket scopes and responses are as before.

The harness is ``test_prd261_body_limit.py``'s: the middleware driven directly over ASGI with a fake
app that records each body message it read. The limits are small and injected, so the tests send bytes.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import List, Optional

import pytest

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

from core.security.body_limit import CappedBodyMiddleware  # noqa: E402

CAPPED = "/api/themes/import"
LIMIT = 100
LIMITS = {CAPPED: LIMIT}
ORDINARY = "/api/chat"
UPLOAD = "/api/documents/upload"
DEFAULT_LIMIT = 50
UPLOAD_LIMIT = 200
UPLOAD_PATHS = (UPLOAD,)


def _limit_for(path: str) -> int:
    """``main._body_limit_for`` in small: the prefix's cap, else the upload limit, else the default."""
    for prefix, limit in LIMITS.items():
        if path.startswith(prefix):
            return limit
    return UPLOAD_LIMIT if any(path.startswith(p) for p in UPLOAD_PATHS) else DEFAULT_LIMIT


class _App:
    """Reads the body as a route would, one message at a time, and answers 200 with its length.

    On ``http.disconnect`` it does what FastAPI does with a body it couldn't read: answers 400
    (``on_disconnect="400"``), raises like Starlette's ``ClientDisconnect`` (``"raise"``) or
    returns without answering (``"leave"``).
    """

    def __init__(self, on_disconnect: str = "400") -> None:
        self.ran = False
        self.body = b""
        self.seen: List[int] = []  # the size of each body message, in the order the app read them
        self.on_disconnect = on_disconnect

    async def __call__(self, scope, receive, send) -> None:
        self.ran = True
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                await self._gone(send)
                return
            self.seen.append(len(message.get("body", b"")))
            self.body += message.get("body", b"")
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": str(len(self.body)).encode()})

    async def _gone(self, send) -> None:
        if self.on_disconnect == "raise":
            raise RuntimeError("client disconnected")
        if self.on_disconnect == "400":
            await send({"type": "http.response.start", "status": 400, "headers": []})
            await send({"type": "http.response.body", "body": b'{"detail": "There was an error parsing the body"}'})


def _scope(path: str = ORDINARY, method: str = "POST", headers: Optional[dict] = None):
    raw = [(name.encode("latin-1"), value.encode("latin-1")) for name, value in (headers or {}).items()]
    return {"type": "http", "method": method, "path": path, "headers": raw}


def _run(scope, parts: List[bytes], app: Optional[_App] = None):
    """Send ``parts`` as body messages; returns (app, status, json-or-text body, messages read)."""
    app = app or _App()
    queue = [{"type": "http.request", "body": part, "more_body": n < len(parts) - 1} for n, part in enumerate(parts)]
    read = []
    sent = []

    async def receive():
        if queue:
            read.append(queue[0])
            return queue.pop(0)
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(CappedBodyMiddleware(app, LIMITS, chunked_limit_for=_limit_for)(scope, receive, send))
    status = sent[0]["status"]
    body = b"".join(message.get("body", b"") for message in sent[1:])
    return app, status, body, read


CHUNKED = {"transfer-encoding": "chunked"}


@pytest.mark.parametrize("on_disconnect", ["400", "raise", "leave"])
def test_a_chunked_body_past_the_default_limit_on_an_ordinary_path_is_413_and_the_app_reads_no_further(on_disconnect):
    parts = [b"x" * 20] * 5  # 100 bytes, no Content-Length; the default limit is 50
    app, status, body, read = _run(_scope(headers=CHUNKED), parts, _App(on_disconnect))

    assert status == 413 and json.loads(body) == {"detail": "Payload too large"}
    assert app.seen == [20, 20]  # the third message passed 50 bytes: the app got a disconnect instead
    assert len(read) == 3  # stopped as soon as the count passed 50 bytes, not at the end


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE", "GET"])
def test_a_chunked_body_is_held_to_the_limit_whatever_the_method(method):
    app, status, _, _ = _run(_scope(method=method, headers=CHUNKED), [b"x" * 30, b"x" * 30])
    assert status == 413 and app.seen == [30]


def test_a_chunked_body_within_the_default_limit_reaches_the_app_whole():
    parts = [b"a" * 20, b"b" * 20, b"c" * 10]  # exactly the default limit
    app, status, body, _ = _run(_scope(headers=CHUNKED), parts)

    assert status == 200 and app.ran and app.body == b"".join(parts) and body == b"50"


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_a_request_with_no_body_and_neither_header_passes_through_untouched(method):
    app, status, _, read = _run(_scope(method=method, headers={}), [b""])
    assert status == 200 and app.ran and app.body == b"" and len(read) == 1  # no 411 outside the capped prefixes


def test_a_declared_content_length_on_an_ordinary_path_is_left_to_the_declared_body_limit():
    # Over the default limit by its header: DeclaredBodyLimitMiddleware refuses that; this middleware
    # neither refuses nor counts a request that isn't chunked, as before.
    app, status, _, _ = _run(_scope(headers={"content-length": "60"}), [b"x" * 30, b"x" * 30])
    assert status == 200 and app.seen == [30, 30]


@pytest.mark.parametrize("headers, parts, expected, seen", [
    (CHUNKED, [b"x" * 40, b"x" * 40], 200, [40, 40]),  # over the default limit, within the prefix's own
    (CHUNKED, [b"x" * 40] * 3, 413, [40, 40]),  # past the prefix's cap
    ({}, [b"x"], 411, []),  # neither header: still 411 on a capped prefix
    ({"content-length": "101"}, [b"x"], 413, []),  # a declared length over the cap, refused before reading
])
def test_a_capped_prefix_keeps_its_own_cap_and_its_411(headers, parts, expected, seen):
    app, status, _, _ = _run(_scope(CAPPED, headers=headers), parts)
    assert status == expected and app.seen == seen


@pytest.mark.parametrize("parts, expected, seen", [
    ([b"x" * 50] * 3, 200, [50, 50, 50]),  # 150 bytes: over the default limit, within the upload limit
    ([b"x" * 50] * 5, 413, [50, 50, 50, 50]),  # 250 bytes: past the upload limit
])
def test_an_upload_path_holds_a_chunked_body_to_the_upload_limit(parts, expected, seen):
    app, status, _, _ = _run(_scope(UPLOAD, headers=CHUNKED), parts)
    assert status == expected and app.seen == seen


def test_the_response_is_never_counted():
    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        for _ in range(10):
            await send({"type": "http.response.body", "body": b"y" * 40, "more_body": True})
        await send({"type": "http.response.body", "body": b""})

    sent = []

    async def receive():
        return {"type": "http.request", "body": b"x" * 10, "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(CappedBodyMiddleware(app, LIMITS, chunked_limit_for=_limit_for)(_scope(headers=CHUNKED), receive, send))
    assert sent[0]["status"] == 200
    assert sum(len(message.get("body", b"")) for message in sent[1:]) == 400  # far past the 50-byte limit


@pytest.mark.parametrize("scope", [
    {"type": "websocket", "path": ORDINARY, "headers": [(b"transfer-encoding", b"chunked")]},
    {"type": "lifespan"},
])
def test_a_websocket_or_lifespan_scope_passes_through_untouched(scope):
    handed = {}

    async def app(scope_, receive_, send_):
        handed.update(scope=scope_, receive=receive_, send=send_)

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        pass

    asyncio.run(CappedBodyMiddleware(app, LIMITS, chunked_limit_for=_limit_for)(scope, receive, send))
    assert handed == {"scope": scope, "receive": receive, "send": send}
