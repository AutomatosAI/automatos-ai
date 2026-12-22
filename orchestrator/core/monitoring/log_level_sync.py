"""PRD-293 US-203: the saved log level reaches every API process without a restart.

The level is the System Settings row ``system_logging.log_level`` (environment twin ``LOG_LEVEL``),
read through the settings resolver: the saved value when one is set on the screen, else the
environment's, else ``INFO``. Each API process runs one ``LogLevelSync``, a daemon thread that
reads it when the process begins serving and then every ``REFRESH_SECONDS``, and applies it with
``apply_log_level`` when it differs from the one last applied. A read that raises keeps the level
as it is, and the next tick tries again.

Only the level moves. The format (``system_logging.log_format``, ``LOG_FORMAT``) is chosen when a
process starts and is never changed here. uvicorn's supervising process never imports the app, so it
runs no sync and keeps the level the environment gave it.
"""
from __future__ import annotations

import atexit
import logging
import threading
from typing import Callable, Optional

from config import config
from core import editions
from core.monitoring import log_settings
from core.monitoring.automatos_logging import apply_log_level
from core.settings_register.resolver import setting_value

logger = logging.getLogger(__name__)

REFRESH_SECONDS = 60.0
STOP_JOIN_SECONDS = 5.0
LEVEL_CATEGORY = "system_logging"
LEVEL_KEY = "log_level"
THREAD_NAME = "log-level-sync"


def current_level_setting() -> str:
    """The level the settings name now: the saved one, else ``LOG_LEVEL``, else the default."""
    wanted = setting_value(LEVEL_CATEGORY, LEVEL_KEY, config.LOG_LEVEL, log_settings.DEFAULT_LOG_LEVEL, strict=True)
    return str(wanted)


class LogLevelSync:
    """Reads the level setting on a timer and applies it when it changed."""

    def __init__(
        self,
        read: Callable[[], str] = current_level_setting,
        apply: Callable[[str], bool] = apply_log_level,
        every_s: float = REFRESH_SECONDS,
    ) -> None:
        self._read = read
        self._apply = apply
        self._every_s = every_s
        self._seen: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def tick(self) -> None:
        """One read. A failed read changes nothing; an unchanged value is not applied again."""
        try:
            wanted = self._read()
        except Exception:
            logger.exception("The log level could not be read; it stays as it is")
            return
        normal = str(wanted).strip().upper()
        if normal == self._seen:
            return
        self._seen = normal
        applied = normal
        if normal in log_settings.LOG_LEVELS:
            _, debug_warning = log_settings.effective_log_level(
                normal,
                edition=editions.current_name(),
                allow_debug=config.ALLOW_DEBUG_LOGS,
            )
            if debug_warning:
                logger.warning(debug_warning)
                applied = log_settings.DEFAULT_LOG_LEVEL
        self._apply(applied)

    def _run(self) -> None:
        self.tick()
        while not self._stop.wait(self._every_s):
            self.tick()

    def start(self) -> "LogLevelSync":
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


def start_log_level_sync() -> LogLevelSync:
    """Called once as the process starts serving; the one place a process starts it."""
    return LogLevelSync().start()


__all__ = ["LogLevelSync", "REFRESH_SECONDS", "current_level_setting", "start_log_level_sync"]
