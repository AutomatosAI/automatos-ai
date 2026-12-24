"""Large answers leave gzipped for a caller that reads it; streams and files leave as they are.

``core.middleware.compression.add_compression`` is what ``main.py`` adds. The streams are driven
over ASGI, so the test sees each chunk as it is passed on: a chat's tokens (``text/plain``) and an
event stream must reach the reader one by one, uncompressed.
"""
from __future__ import annotations

import asyncio
import gzip

import pytest
from fastapi import FastAPI
from fastapi.responses import Response, StreamingResponse
from fastapi.testclient import TestClient

from core.middleware.compression import MINIMUM_BYTES, add_compression

GZIP = {"Accept-Encoding": "gzip"}
AGENTS = [{"id": n, "name": f"Agent {n}", "status": "active"} for n in range(200)]
CHUNKS = [b'0:"Hel', b'lo"\n' + b"x" * MINIMUM_BYTES, b"d:{}\n"]


def _app() -> FastAPI:
    app = FastAPI()
    add_compression(app)

    @app.get("/agents")
    def agents():
        return AGENTS

    @app.get("/small")
    def small():
        return {"ok": True}

    @app.get("/file")
    def file(kind: str):
        return Response(b"%" * 5000, media_type=kind)

    @app.get("/stream")
    def stream(kind: str):
        async def chunks():
            for chunk in CHUNKS:
                yield chunk
        return StreamingResponse(chunks(), media_type=kind)

    return app


def test_a_large_json_answer_is_gzipped_and_reads_the_same():
    client = TestClient(_app())
    plain, zipped = client.get("/agents", headers={"Accept-Encoding": "identity"}), client.get("/agents", headers=GZIP)

    assert zipped.headers["content-encoding"] == "gzip" and "content-encoding" not in plain.headers
    assert zipped.json() == plain.json() == AGENTS
    assert int(zipped.headers["content-length"]) * 5 < int(plain.headers["content-length"])
    assert "Accept-Encoding" in zipped.headers["vary"]  # a cache keeps the two apart


def test_a_small_answer_is_sent_as_it_is():
    answer = TestClient(_app()).get("/small", headers=GZIP)
    assert "content-encoding" not in answer.headers and answer.headers["content-length"] == str(len(answer.content))


@pytest.mark.parametrize("kind", [
    "image/png", "application/zip", "application/pdf", "application/octet-stream", "video/mp4",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
])
def test_a_file_that_is_compressed_already_is_left_alone(kind):
    answer = TestClient(_app()).get("/file", params={"kind": kind}, headers=GZIP)
    assert "content-encoding" not in answer.headers
    assert answer.content == b"%" * 5000 and answer.headers["content-length"] == "5000"


def _sent(path: str, kind: str) -> list:
    """Every message the server is handed for a GET of ``path`` by a caller that reads gzip."""
    sent = []

    async def receive():
        await asyncio.Event().wait()  # the caller stays connected

    async def send(message):
        sent.append(dict(message))

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
             "method": "GET", "scheme": "http", "server": ("test", 80), "client": ("test", 1), "root_path": "",
             "path": path, "raw_path": path.encode(), "query_string": f"kind={kind}".encode(),
             "headers": [(b"accept-encoding", b"gzip")]}
    asyncio.run(_app()(scope, receive, send))
    return sent


@pytest.mark.parametrize("kind", ["text/plain", "text/event-stream"])
def test_a_token_stream_is_passed_on_chunk_by_chunk_uncompressed(kind):
    start, *body = _sent("/stream", kind)
    assert b"content-encoding" not in dict(start["headers"])
    assert [message["body"] for message in body if message["body"]] == CHUNKS


def test_any_other_stream_is_still_passed_on_chunk_by_chunk():
    start, *body = _sent("/stream", "application/x-ndjson")
    assert dict(start["headers"])[b"content-encoding"] == b"gzip"
    assert gzip.decompress(b"".join(message["body"] for message in body)) == b"".join(CHUNKS)
    assert len([message for message in body if message["body"]]) >= len(CHUNKS)
