"""PRD-293 US-202: no request reads the database for its limit.

The request limits are asked on the event loop (``AppRateLimitMiddleware`` and slowapi's check, which
calls ``limit_value``), so they answer only from the rows ``core.auth.request_limits`` keeps; a daemon thread
(``RequestLimitSync``) reads the rows off the loop.

* Every reader on the request path answers with no database read, whether rows are kept or not, and a
  request through the app's limiter and middleware reads nothing either.
* Until a first read succeeds, each limit answers as a failed read does: the configured value, and the
  limit from one address does not apply.
* A tick keeps what it read; a failed tick keeps the rows last read and says so.
* ``read_limit_rows`` reads both rows past the resolver's cache; main.py starts the thread as it serves.

PURE: the resolver's session is a stand-in that counts each read (``resolver._session_scope``).

A process that has started the app keeps two timer threads until it exits (``RequestLimitSync`` and
``LogLevelSync``). The stand-in does not answer a thread of either name: a tick of theirs during one of these
tests fails its read uncounted, so it keeps no rows and the test's rows and counts stay its own. A read from
any other thread, the app's own request threads included, is counted.
"""
from __future__ import annotations

import ast
import asyncio
import threading
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config import config
from core.auth.app_rate_limit import AppRateLimitMiddleware, install_app_rate_limit, limit_value
from core.auth.request_limit_sync import THREAD_NAME as LIMIT_SYNC_THREAD, RequestLimitSync
from core.auth.request_limits import (
    LIMIT_KEYS,
    MIN_REQUESTS_PER_MINUTE as FLOOR,
    REQUESTS_KEY,
    SERVER_KEY_REQUESTS_KEY,
    keep_limit_rows,
    limit_applies,
    read_limit_rows,
    requests_per_minute,
    server_key_requests_per_minute,
)
from core.monitoring.log_level_sync import THREAD_NAME as LEVEL_SYNC_THREAD
from core.settings_register import resolver
from core.settings_register.resolver import StoredRow

ORCH = Path(__file__).resolve().parents[1]
TWINS = ("APP_RATE_LIMIT_PER_MINUTE", "SERVER_KEY_REQUESTS_PER_MINUTE")
CONFIGURED_REQUESTS = 60
CONFIGURED_SERVER_KEY = 600
SET_HERE = 45
TIMER_THREADS = frozenset({LIMIT_SYNC_THREAD, LEVEL_SYNC_THREAD})


class _Reads:
    """The resolver's session scope: counts each read; answers a row set here at ``SET_HERE``, or fails.

    A read from one of the process's timer threads (``TIMER_THREADS``) fails, uncounted.
    """

    def __init__(self, fails: bool = False) -> None:
        self.count = 0
        self.fails = fails

    def __call__(self):
        if threading.current_thread().name in TIMER_THREADS:
            raise RuntimeError("this session does not answer the process's timer threads")
        self.count += 1
        if self.fails:
            raise RuntimeError("the database cannot be reached")
        return nullcontext(self)

    def query(self, *entities):
        return self

    def filter(self, *criteria):
        return self

    def first(self):
        return SimpleNamespace(value=str(SET_HERE), set_at=datetime.now(timezone.utc))


@pytest.fixture
def reads(monkeypatch):
    """No twin set, the lock and the policy plane off, the configured limits known, no row kept; every
    database read counted."""
    for name in TWINS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    monkeypatch.setattr(config, "POLICY_PLANE_ENABLED", False)
    monkeypatch.setattr(config, "APP_RATE_LIMIT_PER_MINUTE", CONFIGURED_REQUESTS)
    monkeypatch.setattr(config, "SERVER_KEY_REQUESTS_PER_MINUTE", CONFIGURED_SERVER_KEY)
    counted = _Reads()
    monkeypatch.setattr(resolver, "_session_scope", counted)
    resolver.forget()
    keep_limit_rows({})
    yield counted
    resolver.forget()
    keep_limit_rows({})


def _kept_set_here(value: int) -> None:
    keep_limit_rows({key: StoredRow(value=str(value), set_here=True) for key in LIMIT_KEYS})


def _client() -> TestClient:
    app = FastAPI()

    @app.get("/ping")
    def ping() -> dict:
        return {"ok": True}

    install_app_rate_limit(app)
    return TestClient(app)


def test_until_a_first_read_no_limit_applies_and_nothing_is_read(reads):
    assert limit_applies() is False
    assert requests_per_minute() == CONFIGURED_REQUESTS
    assert server_key_requests_per_minute() == CONFIGURED_SERVER_KEY
    assert limit_value() == f"{CONFIGURED_REQUESTS}/minute"
    assert reads.count == 0


def test_with_rows_kept_the_limits_answer_from_them_and_nothing_is_read(reads):
    _kept_set_here(SET_HERE)
    assert limit_applies() is True
    assert (requests_per_minute(), server_key_requests_per_minute()) == (SET_HERE, SET_HERE)
    assert limit_value() == f"{SET_HERE}/minute"
    assert reads.count == 0


def test_a_request_through_the_limiter_reads_nothing(reads):
    _kept_set_here(FLOOR)
    client = _client()
    answers = [client.get("/ping").status_code for _ in range(FLOOR + 1)]
    assert answers == [200] * FLOOR + [429]
    assert reads.count == 0


@pytest.mark.parametrize("kind, limited", [("http", False), ("websocket", True), ("lifespan", True)])
def test_what_no_limit_holds_is_handed_on_as_it_came(reads, kind, limited):
    """The app gets the server's own ``receive`` and ``send``: no task and no queue between them."""
    if limited:
        _kept_set_here(SET_HERE)
    handed = []

    async def app(scope, receive, send):
        handed.append((scope, receive, send))

    given = ({"type": kind}, object(), object())
    asyncio.run(AppRateLimitMiddleware(app)(*given))
    assert handed == [given]


def test_a_tick_keeps_what_it_read(reads):
    assert RequestLimitSync().tick() is True
    assert reads.count == len(LIMIT_KEYS)
    assert limit_applies() is True and requests_per_minute() == SET_HERE


def test_a_failed_tick_keeps_the_rows_last_read(reads):
    assert RequestLimitSync().tick() is True
    reads.fails = True
    assert RequestLimitSync().tick() is False
    assert limit_applies() is True and requests_per_minute() == SET_HERE


def test_a_failed_first_tick_leaves_the_limits_as_a_failed_read_does(reads):
    reads.fails = True
    assert RequestLimitSync().tick() is False
    assert limit_applies() is False and requests_per_minute() == CONFIGURED_REQUESTS


def test_the_rows_are_read_past_the_resolvers_cache(reads):
    first = read_limit_rows()
    second = read_limit_rows()
    assert set(first) == {REQUESTS_KEY, SERVER_KEY_REQUESTS_KEY} and first == second
    assert first[REQUESTS_KEY] == StoredRow(value=str(SET_HERE), set_here=True)
    assert reads.count == 2 * len(LIMIT_KEYS)


def test_a_tick_of_a_timer_thread_keeps_nothing_and_is_not_counted(reads):
    """A sync thread that an earlier test's app left running cannot change what these tests keep or count."""
    sync = RequestLimitSync(every_s=3600).start()  # its thread reads once as it starts, as the process's does
    sync.stop()

    assert sync._thread is not None and not sync._thread.is_alive()
    assert reads.count == 0 and limit_applies() is False


def test_a_read_from_any_other_thread_is_counted(reads):
    """Only the timer threads are told apart: a read on a request's thread would still be counted."""
    other = threading.Thread(target=read_limit_rows)
    other.start()
    other.join()

    assert reads.count == len(LIMIT_KEYS)


def test_the_thread_starts_and_stops_with_its_owner():
    ticks = []
    sync = RequestLimitSync(read=lambda: ticks.append(1) or {}, keep=lambda rows: None, every_s=3600)
    sync.start()
    sync.stop()
    assert sync._thread is not None and not sync._thread.is_alive()
    assert ticks


def test_main_starts_the_refresher_as_the_process_starts_serving():
    tree = ast.parse((ORCH / "main.py").read_text(encoding="utf-8"))
    serving = next(node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == "_start_serving")
    assert "start_request_limit_sync()" in ast.unparse(serving)
