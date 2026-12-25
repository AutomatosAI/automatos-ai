"""A stopping workspace worker answers the HTTP requests it is working on, a clone among them, before it ends."""
from __future__ import annotations

import asyncio
import logging
import uuid

import aiohttp
import pytest
import redis.asyncio as aioredis

from tests.helpers_workspace_worker import _free_port, load_worker_main

CLONED = {"exit_code": 0, "stdout": "", "stderr": "", "repo_path": "repos/app", "cached": False}


class _IdleRedis:
    """The worker's Redis with nothing on its queues; it remembers being closed."""

    def __init__(self):
        self.closed = False

    async def ping(self):
        return True

    async def brpop(self, keys, timeout):
        await asyncio.sleep(0.01)
        return None

    async def set(self, key, value, ex=None):
        pass

    async def delete(self, key):
        pass

    async def aclose(self):
        self.closed = True


@pytest.fixture
def worker(monkeypatch, tmp_path):
    """A worker that can be started for real: an idle Redis, and a free port of its own (``health_port``)."""
    for name, value in {"WORKER_INTERNAL_TOKEN": "", "WORKER_BIND_HOST": "127.0.0.1", "DATABASE_URL": "",
                        "WORKER_HEALTH_PORT": str(_free_port())}.items():
        monkeypatch.setenv(name, value)
    made = load_worker_main(monkeypatch, tmp_path).WorkspaceWorker()
    made.idle_redis = _IdleRedis()
    monkeypatch.setattr(aioredis, "from_url", lambda *_, **__: made.idle_redis)
    import worker_http

    monkeypatch.setattr(worker_http, "STOP_POLL_SECONDS", 0.01)
    return made


async def _listening(http, base: str) -> None:
    for _ in range(100):
        try:
            async with http.get(f"{base}/health") as health:
                assert health.status == 200
                return
        except aiohttp.ClientConnectionError:
            await asyncio.sleep(0.05)
    raise AssertionError("the worker's HTTP server never listened")


async def _clone(http, base: str) -> tuple[int, dict]:
    async with http.post(f"{base}/workspaces/{uuid.uuid4()}/git",
                         json={"operation": "clone", "args": "https://git.example.com/acme/app.git"}) as response:
        return response.status, await response.json()


@pytest.mark.asyncio
async def test_a_clone_asked_for_over_http_is_answered_before_the_worker_ends(monkeypatch, worker):
    from executor import WorkspaceToolExecutor

    started, release = asyncio.Event(), asyncio.Event()

    async def held_open(self, **_):
        started.set()
        await release.wait()
        return dict(CLONED)

    monkeypatch.setattr(WorkspaceToolExecutor, "_git_clone", held_open)
    base = f"http://127.0.0.1:{worker.health_port}"
    running = asyncio.create_task(worker.start())
    async with aiohttp.ClientSession() as http:
        await _listening(http, base)
        clone = asyncio.create_task(_clone(http, base))
        await asyncio.wait_for(started.wait(), timeout=10)

        worker._handle_shutdown()
        ended, _ = await asyncio.wait({running}, timeout=0.5)
        assert not ended and not worker.idle_redis.closed      # it waits for the clone

        release.set()
        assert await asyncio.wait_for(clone, timeout=10) == (200, CLONED)
        await asyncio.wait_for(running, timeout=10)
    assert worker.idle_redis.closed


@pytest.mark.asyncio
async def test_a_worker_whose_queue_loop_failed_stops_its_server_and_ends(monkeypatch, worker):
    async def failed():
        await asyncio.sleep(0.3)     # the server is up by then
        raise RuntimeError("the queue loop failed")

    monkeypatch.setattr(worker, "_consume_loop", failed)
    with pytest.raises(RuntimeError, match="the queue loop failed"):
        await asyncio.wait_for(worker.start(), timeout=10)
    assert worker.idle_redis.closed


@pytest.mark.asyncio
async def test_a_failed_server_is_logged_and_the_worker_still_closes_redis(monkeypatch, worker, caplog):
    async def failed():
        raise OSError("no such address")

    monkeypatch.setattr(worker, "_health_server", failed)
    asyncio.get_running_loop().call_later(0.05, worker._handle_shutdown)
    with caplog.at_level(logging.ERROR, logger="workspace-worker"):
        await asyncio.wait_for(worker.start(), timeout=10)
    assert worker.idle_redis.closed
    assert "The HTTP server had failed" in caplog.text and "no such address" in caplog.text
