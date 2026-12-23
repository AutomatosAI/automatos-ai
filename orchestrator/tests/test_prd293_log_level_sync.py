"""PRD-293 US-203: the saved log level applies in a running process; the format is never touched.

* ``apply_log_level`` puts the root logger, the root handlers ``setup_logging`` created and uvicorn's
  loggers at the level, and nothing else: a root handler someone else added keeps its level.
* A name logging cannot use changes nothing.
* ``LogLevelSync.tick`` (driven by hand, no sleeping) applies a changed level, leaves it alone when the
  read fails, and falls back to the environment's level when nothing is set on the screen.
"""
from __future__ import annotations

import logging

import pytest

from core.monitoring import log_level_sync
from core.monitoring.automatos_logging import _own, apply_log_level
from core.monitoring.log_level_sync import LogLevelSync
from core.monitoring.server_log_lines import SERVER_LOGGERS
from core.seeds.fingerprint import ErrorWatch


@pytest.fixture
def root_with_handlers(monkeypatch):
    """The root logger with two handlers of known formatters, as ``setup_logging`` creates them, and
    uvicorn's loggers at INFO; all put back as they were."""
    # #1659: DEBUG requires local edition or ALLOW_DEBUG_LOGS=true.
    monkeypatch.setattr(log_level_sync.config, "AUTH_EDITION", "local")
    monkeypatch.setattr(log_level_sync.config, "ALLOW_DEBUG_LOGS", False)
    root = logging.getLogger()
    saved_level = root.level
    saved_server = {name: logging.getLogger(name).level for name in SERVER_LOGGERS}
    formatters = [logging.Formatter("one %(message)s"), logging.Formatter("two %(message)s")]
    handlers = [_own(logging.StreamHandler()), _own(logging.StreamHandler())]
    for handler, formatter in zip(handlers, formatters):
        handler.setFormatter(formatter)
        handler.setLevel(logging.INFO)
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    for name in SERVER_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)
    yield root, handlers, formatters
    for handler in handlers:
        root.removeHandler(handler)
    root.setLevel(saved_level)
    for name, level in saved_server.items():
        logging.getLogger(name).setLevel(level)


def test_apply_changes_the_root_logger_and_each_handler(root_with_handlers):
    root, handlers, _ = root_with_handlers
    assert apply_log_level("warning") is True
    assert root.level == logging.WARNING
    assert [h.level for h in handlers] == [logging.WARNING, logging.WARNING]


def test_a_handler_someone_else_added_keeps_its_level(root_with_handlers):
    """The seed's ErrorWatch counts ERROR records from the root: lowered, it would count INFO lines."""
    root, handlers, _ = root_with_handlers
    with ErrorWatch() as watch:
        assert apply_log_level("INFO") is True
        assert watch.level == logging.ERROR
        assert apply_log_level("DEBUG") is True
        assert watch.level == logging.ERROR
        assert [h.level for h in handlers] == [logging.DEBUG, logging.DEBUG]
        logging.getLogger("prd293.foreign").info("an info line is not an error")
        assert watch.errors == 0


def test_uvicorns_loggers_follow_the_level(root_with_handlers):
    assert apply_log_level("WARNING") is True
    assert [logging.getLogger(name).level for name in SERVER_LOGGERS] == [logging.WARNING] * len(SERVER_LOGGERS)
    assert apply_log_level("debug") is True
    assert [logging.getLogger(name).level for name in SERVER_LOGGERS] == [logging.DEBUG] * len(SERVER_LOGGERS)


def test_a_level_that_is_refused_leaves_uvicorns_loggers_alone(root_with_handlers):
    assert apply_log_level("loud") is False
    assert [logging.getLogger(name).level for name in SERVER_LOGGERS] == [logging.INFO] * len(SERVER_LOGGERS)


def test_apply_changes_no_other_logger_and_no_formatter(root_with_handlers):
    root, handlers, formatters = root_with_handlers
    other = logging.getLogger("prd293.other")
    before = other.level
    apply_log_level("DEBUG")
    assert other.level == before
    assert [h.formatter for h in handlers] == formatters


@pytest.mark.parametrize("bad", ["", "loud", "NOTSET", "10", None])
def test_an_unknown_level_changes_nothing(root_with_handlers, bad):
    root, handlers, _ = root_with_handlers
    assert apply_log_level(bad) is False
    assert root.level == logging.INFO
    assert [h.level for h in handlers] == [logging.INFO, logging.INFO]


def test_a_tick_applies_a_changed_saved_level():
    reads = ["INFO", "ERROR"]
    applied = []
    sync = LogLevelSync(read=lambda: reads.pop(0), apply=lambda level: applied.append(level) or True)
    sync.tick()
    sync.tick()
    assert applied == ["INFO", "ERROR"]


def test_a_tick_does_not_apply_an_unchanged_level_twice():
    applied = []
    sync = LogLevelSync(read=lambda: "warning", apply=lambda level: applied.append(level) or True)
    sync.tick()
    sync.tick()
    assert applied == ["WARNING"]


def test_a_failed_read_leaves_the_level_alone(root_with_handlers):
    root, _, _ = root_with_handlers

    def failing() -> str:
        raise RuntimeError("database unreachable")

    LogLevelSync(read=failing).tick()
    assert root.level == logging.INFO


def test_a_tick_applies_through_the_real_apply(root_with_handlers):
    root, handlers, _ = root_with_handlers
    LogLevelSync(read=lambda: "critical").tick()
    assert root.level == logging.CRITICAL
    assert [h.level for h in handlers] == [logging.CRITICAL, logging.CRITICAL]


def test_the_environments_level_is_read_when_nothing_is_set_on_the_screen(monkeypatch):
    seen = {}

    def resolver(category, key, env_value, default, *, strict=False):
        seen.update(category=category, key=key, env=env_value, default=default, strict=strict)
        return env_value or default

    monkeypatch.setattr(log_level_sync, "setting_value", resolver)
    monkeypatch.setattr(log_level_sync.config, "LOG_LEVEL", "error")
    assert log_level_sync.current_level_setting() == "error"
    assert (seen["category"], seen["key"], seen["env"]) == ("system_logging", "log_level", "error")
    assert seen["default"] == "INFO" and seen["strict"] is True


def test_the_format_is_untouched_by_a_tick(root_with_handlers, monkeypatch):
    root, handlers, formatters = root_with_handlers
    monkeypatch.setattr(log_level_sync, "setting_value", lambda *a, **k: "DEBUG")
    LogLevelSync().tick()
    assert root.level == logging.DEBUG  # the tick applied the level
    assert [h.formatter for h in handlers] == formatters


def test_the_thread_starts_and_stops_with_its_owner():
    ticks = []
    sync = LogLevelSync(read=lambda: ticks.append(1) or "INFO", apply=lambda level: True, every_s=3600)
    sync.start()
    sync.stop()
    assert sync._thread is not None and not sync._thread.is_alive()
    assert ticks
