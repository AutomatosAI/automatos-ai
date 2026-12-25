"""Fetching a cloud file is blocking work: the link and the SDK's call run in a worker
thread, so a slow drive does not hold up every other request of the process."""
from __future__ import annotations

import asyncio
import os
import threading
from types import SimpleNamespace as NS

import core.composio.client as composio_client
from modules.rag.services.cloud_file_downloader import CloudFileDownloader

LINK = "https://files.example.test/file"
BODY = b"# Notes\n" * 400


def _download(monkeypatch, rest_answer, sdk_answer=None):
    """Download one Drive file; the bytes, and the threads the loop and the blocking calls ran in."""
    threads = {"link": [], "sdk": []}

    def fetch(_url):
        threads["link"].append(threading.get_ident())
        return BODY

    def execute_action(**_kw):
        threads["sdk"].append(threading.get_ident())
        return {"success": True, "data": {"data": sdk_answer}, "error": None}

    async def rest(*_a, **_kw):
        return rest_answer

    downloader = CloudFileDownloader.__new__(CloudFileDownloader)
    monkeypatch.setattr(CloudFileDownloader, "_download_from_url", staticmethod(fetch))
    monkeypatch.setattr(downloader, "_execute_via_rest_api", rest)
    monkeypatch.setattr(downloader, "_get_entity_id", lambda _ws: "entity-1")
    monkeypatch.setattr(composio_client, "get_composio_client",
                        lambda: NS(composio=object(), execute_action=execute_action))

    async def run():
        threads["loop"] = threading.get_ident()
        return await downloader.download_file("googledrive", "file-1", workspace_id="ws", file_name="notes.md")

    path = asyncio.run(run())
    try:
        assert path.endswith(".md")
        with open(path, "rb") as f:
            return f.read(), threads
    finally:
        os.unlink(path)


def test_the_link_is_fetched_in_a_worker_thread(monkeypatch):
    body, threads = _download(monkeypatch, {"s3url": LINK})
    assert body == BODY and threads["sdk"] == []
    assert len(threads["link"]) == 1 and threads["loop"] not in threads["link"]


def test_the_sdks_call_and_its_link_run_in_a_worker_thread(monkeypatch):
    body, threads = _download(monkeypatch, {"message": "too large to include"}, sdk_answer={"s3url": LINK})
    assert body == BODY
    assert len(threads["sdk"]) == 1 and len(threads["link"]) == 1
    assert threads["loop"] not in threads["sdk"] + threads["link"]
