"""One LISTEN connection for a channel, held for as long as the process wants to hear it.

PostgreSQL gives a NOTIFY only to a session that is listening, and psycopg2 blocks while it waits,
so a channel is heard on a thread of its own and each payload is handed on from there.

* **Its own connection, outside the app's pool.** A listener keeps its connection as long as it
  runs. Taken from the pool, that is one fewer for the requests, for good.
* **It comes back.** When the connection drops (a failover, a restart, an idle timeout), or the
  first one fails, the thread connects again, waiting longer after each failure up to
  ``MAX_RETRY_SECONDS``, then says so (``on_gap``): PostgreSQL keeps no notification for a session
  that is not there, so whatever was sent in between is lost.
* **TCP keepalive** finds a peer that died without a word, as on the scheduler's lock.
"""
from __future__ import annotations

import logging
import selectors
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from sqlalchemy.pool import NullPool

from core.jobs.leadership import KEEPALIVE

logger = logging.getLogger(__name__)

WAIT_SECONDS = 1.0  # the longest one wait lasts, so a stop is seen within it
MAX_RETRY_SECONDS = 30.0
MAX_DOUBLINGS = 5  # of the wait; more is past the longest wait, and in a long outage past what a float holds


class ChannelListener(threading.Thread):
    """Hands each payload sent on ``channel`` to ``on_payload``, on this thread, until ``stop``.

    ``on_gap`` is called when the channel is heard after a drop or a failed start. Neither may block.
    ``listening`` is set while the connection is up and listening. ``channel`` is a constant of ours, never input:
    LISTEN takes no bound parameter.
    """

    def __init__(self, channel: str, on_payload: Callable[[str], None], on_gap: Callable[[], None]) -> None:
        super().__init__(daemon=True, name=f"listen-{channel}")
        self._channel, self._on_payload, self._on_gap = channel, on_payload, on_gap
        self._stopping = threading.Event()  # not ``_stop``: that is a method of Thread, which join() calls
        self.listening = threading.Event()

    def stop(self) -> None:
        """Ends the thread and closes its connection within ``WAIT_SECONDS``."""
        self._stopping.set()

    def run(self) -> None:
        failures = 0  # in a row; a connection that drops is one
        while not self._stopping.is_set():
            try:
                with self._connection() as connection:
                    if failures:
                        logger.info("[listen] %s is heard again", self._channel)
                        self._on_gap()
                    failures = 0
                    self._hear(connection)
            except Exception:  # noqa: BLE001 — logged; the thread connects again below
                failures += 1
                wait = min(2.0 ** min(failures, MAX_DOUBLINGS), MAX_RETRY_SECONDS)
                logger.log(logging.WARNING if failures == 1 else logging.DEBUG,
                           "[listen] %s is not heard; connecting again in %.0fs", self._channel, wait, exc_info=True)
                self._stopping.wait(wait)

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        """The driver's connection, listening: to the same database as the app's engine, secured the same way."""
        from core.database.database import engine
        from core.database.tls import create_app_engine

        held = create_app_engine(engine.url, poolclass=NullPool, connect_args=KEEPALIVE).raw_connection()
        try:
            connection = held.driver_connection
            connection.autocommit = True  # a LISTEN inside a transaction takes effect only at its commit
            with connection.cursor() as cursor:
                cursor.execute(f"LISTEN {self._channel}")
            self.listening.set()
            yield connection
        finally:
            self.listening.clear()
            held.invalidate()  # closed as it is, with no rollback: a dropped connection can take none

    def _hear(self, connection: Any) -> None:
        with selectors.DefaultSelector() as arrivals:
            arrivals.register(connection, selectors.EVENT_READ)
            while not self._stopping.is_set():
                while connection.notifies:
                    self._on_payload(connection.notifies.pop(0).payload)
                if arrivals.select(timeout=WAIT_SECONDS):
                    connection.poll()  # raises when the server has closed the connection
