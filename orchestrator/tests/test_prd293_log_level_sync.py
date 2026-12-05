"""PRD-293 US-203: the saved log level applies in a running process; the format is never touched.

* ``apply_log_level`` puts the root logger and each of its handlers at the level, and nothing else.
* A name logging cannot use changes nothing.
* ``LogLevelSync.tick`` (driven by hand, no sleeping) applies a changed level, leaves it alone when the
  read fails, and falls back to the environment's level when nothing is set on the screen.
"""
from __future__ import annotations

import logging

import pytest

from core.monitoring import log_level_sync
from core.monitoring.automatos_logging import apply_log_level
from core.monitoring.log_level_sync import LogLevelSync


@pytest.fixture
def root_with_handlers():
    """The root logger with two handlers of known formatters, put back as it was."""
    root = logging.getLogger()
    saved_level = root.level
    formatters = [logging.Formatter("one %(message)s"), logging.Formatter("two %(message)s")]
    handlers = [logging.StreamHandler(), logging.StreamHandler()]
    for handler, formatter in zip(handlers, formatters):
        handler.setFormatter(formatter)
        handler.setLevel(logging.INFO)
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    yield root, handlers, formatters
    for handler in handlers:
        root.removeHandler(handler)
    root.setLevel(saved_level)


def test_apply_changes_the_root_logger_and_each_handler(root_with_handlers):
    root, handlers, _ = root_with_handlers
    assert apply_log_level("warning") is True
    assert root.level == logging.WARNING
    assert [h.level for h in handlers] == [logging.WARNING, logging.WARNING]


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

    def resolver(category, key, env_value, default):
        seen.update(category=category, key=key, env=env_value, default=default)
        return env_value or default

    monkeypatch.setattr(log_level_sync, "setting_value", resolver)
    monkeypatch.setattr(log_level_sync.config, "LOG_LEVEL", "error")
    assert log_level_sync.current_level_setting() == "error"
    assert (seen["category"], seen["key"], seen["env"]) == ("system_logging", "log_level", "error")
    assert seen["default"] == "INFO"


def test_the_format_is_untouched_by_a_tick(root_with_handlers, monkeypatch):
    _, handlers, formatters = root_with_handlers
    monkeypatch.setattr(log_level_sync, "setting_value", lambda *a: "DEBUG")
    LogLevelSync().tick()
    assert [h.formatter for h in handlers] == formatters


def test_the_thread_starts_and_stops_with_its_owner():
    ticks = []
    sync = LogLevelSync(read=lambda: ticks.append(1) or "INFO", apply=lambda level: True, every_s=3600)
    sync.start()
    sync.stop()
    assert sync._thread is not None and not sync._thread.is_alive()
    assert ticks
