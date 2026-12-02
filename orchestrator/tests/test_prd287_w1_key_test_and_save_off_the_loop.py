"""PRD-287 R4 — what Test switches on, and the key routes' database work off the event loop.

``POST /api/keys/{id}/test`` (``api.user_api_keys.test_api_key``):

- a key that was NOT active and now passes is marked active and its "use my key" switch is turned on, as a
  passing Save does, but only where switching it on is allowed (``byok_override_refusal``); where it is
  refused, the key is still marked active and the switch is left alone;
- a key that was ALREADY active and passes keeps its switch as the person set it: Test never turns on a
  switch somebody turned off.

``POST /api/keys`` and ``POST /api/keys/{id}/test`` are ``async def`` (they await the key check); their
synchronous database work runs in a worker thread (AGENTS.md: no blocking work on the event loop).

Pure tests: the session is a stand-in that records which thread touched it; the key check is stubbed.
"""
from __future__ import annotations

import asyncio
import threading
from datetime import datetime
from types import SimpleNamespace

import pytest

import api.user_api_keys as uak
from core.llm import key_check

RAW_KEY = "sk-prd287-test-switch-0000"
PROVIDER = "openai"
CHECKED_AT = datetime(2026, 12, 2)


class _Session:
    """One workspace, one saved row; every call records the thread it ran on."""

    def __init__(self, row=None, overrides=None):
        self.workspace = SimpleNamespace(settings={"byok_overrides": dict(overrides)} if overrides else {})
        self.row, self.added, self.commits, self.threads = row, [], 0, []

    def _seen(self):
        self.threads.append(threading.get_ident())
        return self

    def query(self, _model):
        return self._seen()

    def filter(self, *_criteria):
        return self._seen()

    def first(self):
        self._seen()
        return self.row

    def get(self, _id):
        self._seen()
        return self.workspace

    def add(self, row):
        self._seen()
        row.id, row.created_at = 1, datetime.utcnow()
        self.added.append(row)

    def commit(self):
        self._seen()
        self.commits += 1

    def refresh(self, _row):
        self._seen()


@pytest.fixture
def routes(monkeypatch):
    """The key routes, unlocked, with a check that passes; keys stored as they are."""
    answer = {"validation": key_check.ApiKeyValidation(valid=True, message=key_check.KEY_VALID,
                                                       tested_at=CHECKED_AT)}

    async def _check(*_args, **_kwargs):
        answer["loop_thread"] = threading.get_ident()
        return answer["validation"]

    monkeypatch.setattr(uak, "current_install_policy", lambda: None)
    monkeypatch.setattr(uak, "validate_provider_key", _check)
    monkeypatch.setattr(uak, "clear_cache", lambda: None)
    monkeypatch.setattr(uak.catalog_refresh, "refresh_after_save", lambda *_a: None)  # no list refresh here
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda *a, **k: None)  # a plain workspace
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(
        encrypt=lambda s: s, decrypt=lambda s: s))
    return answer


def _saved_row(is_active: bool):
    return SimpleNamespace(id=1, provider=PROVIDER, encrypted_key=RAW_KEY, base_url=None, provider_workspace_id=None,
                           is_active=is_active, last_used_at=None, check_status=None, checked_at=None,
                           check_message=None)


def _test(db):
    return asyncio.run(uak.test_api_key(key_id=1, ctx=SimpleNamespace(workspace_id="ws-1"), db=db))


# ── what a passing Test switches on ─────────────────────────────────────────


def test_an_inactive_key_that_passes_is_active_again_and_switched_on(routes):
    row = _saved_row(is_active=False)
    db = _Session(row)

    assert _test(db).valid is True

    assert row.is_active is True and db.commits == 1
    assert db.workspace.settings == {"byok_overrides": {PROVIDER: True}}


def test_an_active_key_that_passes_keeps_the_switch_its_person_turned_off(routes):
    row = _saved_row(is_active=True)
    db = _Session(row, overrides={PROVIDER: False})

    assert _test(db).valid is True

    assert row.is_active is True and row.last_used_at == CHECKED_AT and db.commits == 1
    assert db.workspace.settings == {"byok_overrides": {PROVIDER: False}}, "Test never turns a switch on"


def test_where_switching_on_is_refused_a_passing_key_is_active_and_its_switch_is_left_alone(routes, monkeypatch):
    # An install lock that still lets the key be tested (it allows the provider and refuses no key of its
    # own), under which switching "use my key" on is refused (byok_override_refusal).
    lock = SimpleNamespace(provider="configured", allows_provider=lambda _provider: True)
    monkeypatch.setattr(uak, "current_install_policy", lambda: lock)
    assert uak.byok_override_refusal(PROVIDER, True, lock) is not None
    row = _saved_row(is_active=False)
    db = _Session(row)

    assert _test(db).valid is True

    assert row.is_active is True and db.commits == 1
    assert db.workspace.settings == {}


# ── the database work runs off the event loop ───────────────────────────────


def test_test_reads_and_writes_the_database_off_the_event_loop(routes):
    db = _Session(_saved_row(is_active=False))

    _test(db)

    assert db.threads and routes["loop_thread"] not in db.threads


def test_save_writes_the_database_off_the_event_loop(routes):
    db = _Session()
    body = uak.ApiKeyCreate(provider=PROVIDER, api_key=RAW_KEY)

    out = asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=db))

    assert out.is_active is True and db.commits == 1
    assert db.workspace.settings == {"byok_overrides": {PROVIDER: True}}
    assert db.threads and routes["loop_thread"] not in db.threads
