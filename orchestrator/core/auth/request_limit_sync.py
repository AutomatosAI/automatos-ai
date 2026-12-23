"""PRD-293 US-202: the request limits' rows are read off the event loop, so no request reads the database for them.

Every request asks the limits on the event loop: ``AppRateLimitMiddleware.dispatch`` (``limit_applies``) and
slowapi's check inside it, which calls ``app_rate_limit.limit_value`` synchronously. A synchronous database read
there blocks every request the process serves. So ``core.auth.request_limits`` answers only from the rows it
keeps, and each API process runs one ``RequestLimitSync``, a daemon thread (the shape of
``core.monitoring.log_level_sync``) that reads both rows when the process begins serving and then every
``REFRESH_SECONDS``, and keeps them.

Why a thread, not a read the middleware awaits (``asyncio.to_thread``) before the readers run: a warmed cache
can still miss by the time the synchronous readers ask it (it expires, or a save in a threadpool route empties
it), and slowapi's check would then read on the loop. Readers that never read leave no such path.

A read that fails keeps the rows last read and is logged; the next tick tries again. Until a first read
succeeds no row is kept, and each limit answers as a failed read does (``request_limits``).
"""
from __future__ import annotations

import atexit
import logging
import threading
from typing import Callable, Mapping, Optional

from core.auth.request_limits import keep_limit_rows, read_limit_rows

logger = logging.getLogger(__name__)

REFRESH_SECONDS = 10.0
STOP_JOIN_SECONDS = 5.0
THREAD_NAME = "request-limit-sync"


class RequestLimitSync:
    """Reads the request limits' rows on a timer and keeps them for the readers on the request path."""

    def __init__(
        self,
        read: Callable[[], Mapping] = read_limit_rows,
        keep: Callable[[Mapping], None] = keep_limit_rows,
        every_s: float = REFRESH_SECONDS,
    ) -> None:
        self._read = read
        self._keep = keep
        self._every_s = every_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def tick(self) -> bool:
        """One read of both rows, kept when it succeeds; a failed read keeps the rows last read. True when kept."""
        try:
            rows = self._read()
        except Exception:
            logger.exception("The request limits could not be read; the rows last read stay in force")
            return False
        self._keep(rows)
        return True

    def _run(self) -> None:
        self.tick()
        while not self._stop.wait(self._every_s):
            self.tick()

    def start(self) -> "RequestLimitSync":
        """Starts the thread (a second call does nothing) and stops it when the process exits."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
            self._thread.start()
            atexit.register(self.stop)
        return self

    def stop(self) -> None:
        """Ends the thread; one still reading is given ``STOP_JOIN_SECONDS`` to finish."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_JOIN_SECONDS)


def start_request_limit_sync() -> RequestLimitSync:
    """Called once as the process starts serving; the one place a process starts it."""
    return RequestLimitSync().start()


__all__ = ["REFRESH_SECONDS", "RequestLimitSync", "start_request_limit_sync"]
