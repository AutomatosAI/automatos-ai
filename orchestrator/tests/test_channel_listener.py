"""One LISTEN connection for a channel, held by the process (``core.database.channel_listener``).

On real Postgres: every payload is heard, in order; the connection is not one of the app pool's; when
it is killed the listener connects again and says that something may have been missed; a stop closes it.
"""
from __future__ import annotations

import queue
import threading
import time
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import create_engine, text

from core.database import channel_listener
from core.database.channel_listener import ChannelListener
from core.database.database import engine as app_engine
from core.database.database import get_database_url

WAIT = 10.0


@pytest.fixture(scope="module")
def engine():
    """The test's own connections; the module is skipped cleanly when no Postgres is up."""
    made = create_engine(get_database_url(), pool_pre_ping=True)
    try:
        with made.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"the channel listener's tests need a reachable Postgres: {exc}")
    yield made
    made.dispose()


@pytest.fixture
def heard(engine, monkeypatch):
    """A running listener on a channel of its own, and what it was told."""
    monkeypatch.setattr(channel_listener, "MAX_RETRY_SECONDS", 0.05)
    channel = f"listener_test_{uuid.uuid4().hex[:12]}"
    payloads, gap = queue.Queue(), threading.Event()
    listener = ChannelListener(channel, payloads.put, gap.set)
    listener.start()
    assert listener.listening.wait(WAIT)
    yield NS(listener=listener, channel=channel, payloads=payloads, gap=gap)
    listener.stop()
    listener.join(WAIT)


def _send(engine, channel, *payloads):
    for payload in payloads:
        with engine.begin() as connection:
            connection.execute(text("SELECT pg_notify(:channel, :payload)"), {"channel": channel, "payload": payload})


def _backends(engine, channel):
    with engine.connect() as connection:
        return connection.execute(text("SELECT pid FROM pg_stat_activity WHERE query = :listening"),
                                  {"listening": f"LISTEN {channel}"}).scalars().all()


def test_every_payload_is_heard_in_order(engine, heard):
    sent = [f"payload-{n}" for n in range(20)]
    _send(engine, heard.channel, *sent)
    assert [heard.payloads.get(timeout=WAIT) for _ in sent] == sent
    assert not heard.gap.is_set()


def test_the_connection_is_not_taken_from_the_apps_pool(engine):
    before = app_engine.pool.checkedout()
    listener = ChannelListener(f"listener_test_{uuid.uuid4().hex[:12]}", lambda _payload: None, lambda: None)
    listener.start()
    try:
        assert listener.listening.wait(WAIT)
        assert app_engine.pool.checkedout() == before
    finally:
        listener.stop()
        listener.join(WAIT)


def test_a_killed_connection_comes_back_and_says_something_may_have_been_missed(engine, heard):
    (backend,) = _backends(engine, heard.channel)
    with engine.begin() as connection:
        assert connection.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": backend}).scalar()

    assert heard.gap.wait(WAIT)
    assert heard.listener.listening.is_set()
    _send(engine, heard.channel, "after")
    assert heard.payloads.get(timeout=WAIT) == "after"


def test_a_first_connection_that_fails_is_tried_again_and_reported(engine, monkeypatch):
    monkeypatch.setattr(channel_listener, "MAX_RETRY_SECONDS", 0.05)
    connect, attempts, gap = ChannelListener._connection, [], threading.Event()

    def refused_once(self):
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("the database is starting")
        return connect(self)

    monkeypatch.setattr(ChannelListener, "_connection", refused_once)
    listener = ChannelListener(f"listener_test_{uuid.uuid4().hex[:12]}", lambda _payload: None, gap.set)
    listener.start()
    try:
        assert gap.wait(WAIT) and listener.listening.is_set()
    finally:
        listener.stop()
        listener.join(WAIT)


def test_an_outage_of_many_hours_does_not_end_the_thread(monkeypatch):
    listener, waits = ChannelListener("listener_test_outage", lambda _payload: None, lambda: None), []

    def refused(_self):
        raise ConnectionError("the database is down")

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 1100:  # two to the power of 1024 is more than a float holds
            listener.stop()

    monkeypatch.setattr(ChannelListener, "_connection", refused)
    monkeypatch.setattr(listener._stopping, "wait", wait)
    listener.run()  # on this thread, so an error that would end the listener fails the test
    assert waits[:5] == [2.0, 4.0, 8.0, 16.0, 30.0]
    assert len(waits) == 1100 and waits[-1] == 30.0


def test_a_stop_ends_the_thread_and_closes_its_connection(engine, heard):
    heard.listener.stop()
    heard.listener.join(WAIT)
    assert not heard.listener.is_alive()

    until = time.monotonic() + WAIT  # the server notices the closed connection a moment later
    while _backends(engine, heard.channel) and time.monotonic() < until:
        time.sleep(0.05)
    assert _backends(engine, heard.channel) == []
