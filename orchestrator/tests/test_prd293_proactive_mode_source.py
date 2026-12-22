"""PRD-293 D24: Proactive Auto's platform mode (``proactive.mode``) is read in the settings resolver's order.

The register names ``PROACTIVE_MODE_DEFAULT`` as its environment twin, so ``services.proactive.switches``
reads it as every setting with a twin is read: a value set here wins; else the environment's, where the
environment sets it; else the stored value; else ``config.PROACTIVE_MODE_DEFAULT``. With the install's lock
on and the environment setting it, the environment's value applies whatever the row holds, as the screen
says. A read that cannot complete is off.

PURE: the resolver reads one row from a stand-in session (``resolver._session_scope``); the register is the
real one.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from config import config
from core.settings_register import resolver
from services.proactive import switches

TWIN = "PROACTIVE_MODE_DEFAULT"


class _OneRow:
    """A session that answers one ``proactive.mode`` row (or none)."""

    def __init__(self, row):
        self.row = row

    def query(self, *_entities):
        return self

    def filter(self, *_criteria):
        return self

    def first(self):
        return self.row


@contextmanager
def _down():
    raise RuntimeError("the database cannot be reached")
    yield  # pragma: no cover


@pytest.fixture
def mode(monkeypatch):
    """Sets the stored row, the environment's mode and the install's lock; answers the platform mode."""
    def _mode(row_value=None, *, set_here=False, environment=None, lock=False):
        row = None if row_value is None else SimpleNamespace(
            value=row_value, set_at=datetime.now(timezone.utc) if set_here else None)
        monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(_OneRow(row)))
        if environment is None:
            monkeypatch.delenv(TWIN, raising=False)
            monkeypatch.setattr(config, TWIN, "off")
        else:
            monkeypatch.setenv(TWIN, environment)
            monkeypatch.setattr(config, TWIN, environment)
        monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", lock)
        resolver.forget()
        return switches.platform_mode()

    yield _mode
    resolver.forget()


def test_the_register_names_the_environment_twin():
    from core.settings_register import entry_for

    assert entry_for(switches.SETTINGS_CATEGORY, switches.KEY_MODE).env == TWIN


def test_a_value_set_here_wins_over_the_environment_while_the_lock_is_off(mode):
    assert mode("live", set_here=True, environment="shadow") == "live"


def test_with_the_lock_on_the_environment_applies_whatever_the_row_holds(mode):
    assert mode("live", set_here=True, environment="shadow", lock=True) == "shadow"
    assert mode("live", set_here=True, lock=True) == "live"  # the environment does not set it: no lock


def test_the_environment_applies_over_a_row_nobody_set(mode):
    assert mode("live", environment="shadow") == "shadow"
    assert mode("live") == "live"


def test_with_no_value_the_config_default_applies(mode):
    assert mode() == "off"
    assert mode("", environment="shadow") == "shadow"


def test_a_read_that_cannot_complete_is_off(mode, monkeypatch):
    mode("live", set_here=True)
    monkeypatch.setattr(resolver, "_session_scope", _down)
    resolver.forget()
    assert switches.platform_mode() == "off"
