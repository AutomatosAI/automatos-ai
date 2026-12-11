"""PRD-293 §4.6: a failed read of a setting's row is remembered for ``FAILED_READ_SECONDS``.

* Meanwhile every read of that setting answers the environment or the default from memory: the database is
  not asked again and the failure is logged once, not once per call.
* A ``strict`` read is never answered from a remembered failure: it reads, and raises when that read fails.
* ``forget`` drops remembered failures, as it drops cached rows.
* The daily spend limit (``setting_value`` then ``source_of``) makes at most one failing read a window.

PURE: the register is the real one or a small one of the test's own (``resolver._entry_for``), the session a
stand-in (``resolver._session_scope``) and the clock fixed (``resolver._clock``).

The stand-in counts the reads of the test's own thread only. A process that has started the app keeps two
timer threads that read settings (``core.auth.request_limit_sync``, ``core.monitoring.log_level_sync``); a
tick of theirs during a test goes to the session it would have had without the stand-in.
"""
from __future__ import annotations

import logging
import threading
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from config import config
from core.settings_register import resolver
from services import daily_spend_guard
from services.daily_spend_guard import SOURCE_ENVIRONMENT, SpendLimit

TWIN = "PRD293_FAILED_READ_TWIN"
RESOLVER_LOGGER = "core.settings_register.resolver"
SPEND_TWIN = "SPEND_CEILING_USD"
SPEND_USD = 10.0


class _Attempts:
    """A session scope that counts each read and fails it while ``down``; when up it answers one row set here.

    Only the thread that made it is counted and answered: a read from any other thread gets ``elsewhere``,
    the scope the resolver had before this one took its place.
    """

    def __init__(self, elsewhere) -> None:
        self.reads = 0
        self.down = True
        self._thread = threading.get_ident()
        self._elsewhere = elsewhere

    def __call__(self):
        if threading.get_ident() != self._thread:
            return self._elsewhere()
        self.reads += 1
        if self.down:
            return self._failing()
        return nullcontext(_Row(SimpleNamespace(value="90", set_at=datetime.now(timezone.utc))))

    @staticmethod
    @contextmanager
    def _failing():
        raise RuntimeError("the database cannot be reached")
        yield  # pragma: no cover


class _Row:
    def __init__(self, row) -> None:
        self.row = row

    def query(self, *entities):
        return self

    def filter(self, *criteria):
        return self

    def first(self):
        return self.row


@pytest.fixture
def clock(monkeypatch):
    """The resolver's clock, held still until a test moves it."""
    now = [5000.0]
    monkeypatch.setattr(resolver, "_clock", lambda: now[0])
    return now


@pytest.fixture
def attempts(monkeypatch, clock):
    tries = _Attempts(elsewhere=resolver._session_scope)
    monkeypatch.setattr(resolver, "_session_scope", tries)
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    resolver.forget()
    yield tries
    resolver.forget()


@pytest.fixture
def setting(monkeypatch):
    """A setting of the test's own whose register entry names an environment twin, which holds 75."""
    category = f"prd293-failed-read-{uuid.uuid4().hex[:8]}"
    entry = SimpleNamespace(category=category, key="per_minute", env=TWIN, changed_by="operator", secret=False)
    monkeypatch.setattr(resolver, "_entry_for", lambda c, k: entry if (c, k) == (category, "per_minute") else None)
    monkeypatch.setenv(TWIN, "75")
    return category


def _read(category):
    return resolver.setting_value(category, "per_minute", 75, 10)


def _failure_lines(caplog) -> list:
    return [r for r in caplog.records if r.name == RESOLVER_LOGGER and r.levelno == logging.ERROR]


def test_a_failed_read_is_remembered_and_logged_once(attempts, setting, clock, caplog):
    caplog.set_level(logging.ERROR, logger=RESOLVER_LOGGER)
    assert [_read(setting) for _ in range(3)] == [75, 75, 75]
    assert resolver.source_of(setting, "per_minute") == resolver.SOURCE_ENVIRONMENT
    assert attempts.reads == 1
    assert len(_failure_lines(caplog)) == 1

    clock[0] += resolver.FAILED_READ_SECONDS  # the window is over: the next read asks again
    assert _read(setting) == 75
    assert attempts.reads == 2 and len(_failure_lines(caplog)) == 2


def test_a_read_from_another_thread_is_not_counted(attempts, setting):
    """A timer thread's tick during a test reads through the scope the resolver had before the stand-in."""
    seen = []
    attempts._elsewhere = lambda: seen.append(threading.get_ident()) or nullcontext(_Row(None))

    reader = threading.Thread(target=resolver.read_row, args=(setting, "per_minute"))
    reader.start()
    reader.join()

    assert seen == [reader.ident] and attempts.reads == 0
    assert _read(setting) == 75 and attempts.reads == 1  # the test's own read is counted, and fails as set


def test_the_row_is_read_once_the_window_is_over(attempts, setting, clock):
    _read(setting)
    attempts.down = False
    assert _read(setting) == 75 and attempts.reads == 1  # still remembered
    clock[0] += resolver.FAILED_READ_SECONDS
    assert _read(setting) == 90 and attempts.reads == 2


def test_a_strict_read_is_never_answered_from_a_remembered_failure(attempts, setting):
    _read(setting)
    with pytest.raises(resolver.SettingReadFailed):
        resolver.setting_value(setting, "per_minute", 75, 10, strict=True)
    assert attempts.reads == 2  # it read, and that read failed

    attempts.down = False
    assert resolver.setting_value(setting, "per_minute", 75, 10, strict=True) == 90
    assert attempts.reads == 3
    assert _read(setting) == 90 and attempts.reads == 3  # its row is cached, the failure forgotten


def test_forget_drops_a_remembered_failure(attempts, setting):
    _read(setting)
    attempts.down = False
    resolver.forget(setting, "per_minute")
    assert _read(setting) == 90 and attempts.reads == 2


def test_forgetting_all_drops_a_remembered_failure(attempts, setting):
    _read(setting)
    attempts.down = False
    resolver.forget()
    assert _read(setting) == 90 and attempts.reads == 2


def test_the_spend_limit_makes_at_most_one_failing_read_a_window(attempts, monkeypatch):
    """``spend_limit`` asks the value, then the source: with the database away, one read, not two."""
    monkeypatch.setenv(SPEND_TWIN, str(SPEND_USD))
    monkeypatch.setattr(config, SPEND_TWIN, SPEND_USD)
    expected = SpendLimit(usd=SPEND_USD, source=SOURCE_ENVIRONMENT)

    assert daily_spend_guard.spend_limit() == expected
    assert attempts.reads == 1
    assert daily_spend_guard.spend_limit() == expected
    assert attempts.reads == 1
