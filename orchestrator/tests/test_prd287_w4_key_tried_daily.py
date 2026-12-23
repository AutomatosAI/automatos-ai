"""PRD-287 Wave 4 (US-410, D30): the daily key check reaches every key.

* Every key the run reaches is marked tried (``user_api_keys.check_tried_at``) before its check starts,
  in a write committed on its own, whatever the check then concludes.
* A key whose check proves nothing (an unreachable provider) goes behind every key not tried since: the
  next run reaches the key after it, where before the same key came first every day. A key tried since
  the cut-off is not due.
* A check that concludes still writes ``check_status`` and ``checked_at``.
* The mark names the row and its workspace: a key read for another workspace is neither tried nor checked.

On Postgres (CI): every session the run opens borrows the test's, which rolls back.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

from core.llm import key_check, key_daily_check, key_refusals

RAW_KEY = "sk-own-01"  # made up
RECHECK_AFTER_HOURS = 20


class _Borrowed:
    """Each check opens its own session; here they borrow the test's, which rolls back."""

    def __init__(self, session):
        self._session = session

    def __getattr__(self, name):
        return getattr(self._session, name)

    def commit(self):
        self._session.flush()

    def rollback(self):
        pass

    def close(self):
        pass


class _SdkError(Exception):
    def __init__(self, status: int):
        super().__init__(f"Error code: {status}")
        self.status_code = status


@pytest.fixture
def keys(db_session, seed_workspace, monkeypatch):
    """Three workspaces' OpenAI keys, each switched on: never checked, checked two days ago, and checked an
    hour ago. Every other key already in the database is marked checked and tried now."""
    from config import config
    from core.database import database
    from core.llm import model_policy_install

    db_session.execute(text("UPDATE user_api_keys SET checked_at = now() AT TIME ZONE 'utc', "
                            "check_tried_at = now() AT TIME ZONE 'utc' WHERE is_active IS TRUE"))
    monkeypatch.setattr(database, "SessionLocal", lambda: _Borrowed(db_session))
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(config, "MODEL_KEY_RECHECK_AFTER_HOURS", RECHECK_AFTER_HOURS)
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    monkeypatch.setattr("core.credentials.encryption.get_encryption_service",
                        lambda: SimpleNamespace(decrypt=lambda stored: stored))
    now = datetime.utcnow()
    rows, workspaces = {}, {}
    for name, checked_at in (("never", None), ("stale", now - timedelta(days=2)), ("recent", now - timedelta(hours=1))):
        workspaces[name] = seed_workspace()
        db_session.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
                           {"s": json.dumps({"byok_overrides": {"openai": True}}), "id": workspaces[name]})
        rows[name] = db_session.execute(text(
            "INSERT INTO user_api_keys (workspace_id, provider, encrypted_key, is_active, check_status, checked_at) "
            "VALUES (CAST(:ws AS uuid), 'openai', :k, true, 'works', :checked_at) RETURNING id"),
            {"ws": workspaces[name], "k": RAW_KEY, "checked_at": checked_at}).scalar_one()
    return SimpleNamespace(db=db_session, rows=rows, workspaces=workspaces, now=now)


def _state(db, key_id) -> tuple:
    """(check_status, checked_at, check_tried_at) of one key."""
    return tuple(db.execute(text("SELECT check_status, checked_at, check_tried_at FROM user_api_keys "
                                 "WHERE id = :id"), {"id": key_id}).one())


def _answering(monkeypatch, check) -> None:
    monkeypatch.setattr(key_check, "live_check_for", lambda _provider: check)


def _checked_in_order(monkeypatch) -> list:
    order, real = [], key_daily_check._check_one
    monkeypatch.setattr(key_daily_check, "_check_one", lambda key_id, ws: order.append(key_id) or real(key_id, ws))
    return order


def _unreachable(*_args):
    raise ConnectionError("unreachable")


def test_an_unreachable_key_is_marked_tried_and_the_next_run_reaches_the_key_after_it(keys, monkeypatch):
    _answering(monkeypatch, _unreachable)
    monkeypatch.setattr(key_daily_check, "MAX_KEYS_PER_RUN", 1)
    order = _checked_in_order(monkeypatch)

    assert key_daily_check.check_workspace_keys(now=keys.now) == {"unchanged": 1}
    status, checked_at, tried_at = _state(keys.db, keys.rows["never"])
    assert (status, checked_at) == ("works", None)  # the check proved nothing, and wrote nothing of it
    assert tried_at is not None and tried_at >= keys.now - timedelta(minutes=1)

    # A day later every key is due again; the key tried yesterday waits behind the ones not tried since,
    # though it was never checked at all.
    key_daily_check.check_workspace_keys(now=keys.now + timedelta(days=1))
    assert order == [keys.rows["never"], keys.rows["stale"]]


def test_the_longest_untried_go_first_then_the_longest_unchecked(keys, monkeypatch):
    keys.db.execute(text("UPDATE user_api_keys SET check_tried_at = :at WHERE id = :id"),
                    {"at": keys.now - timedelta(days=3), "id": keys.rows["never"]})
    keys.db.execute(text("UPDATE user_api_keys SET check_tried_at = :at WHERE id = :id"),
                    {"at": keys.now - timedelta(days=5), "id": keys.rows["recent"]})
    _answering(monkeypatch, _unreachable)
    order = _checked_in_order(monkeypatch)

    key_daily_check.check_workspace_keys(now=keys.now + timedelta(days=1))

    # stale: never tried; recent: tried five days ago; never: tried three days ago (and never checked).
    assert order == [keys.rows["stale"], keys.rows["recent"], keys.rows["never"]]


def test_a_key_tried_since_the_cut_off_is_not_due(keys, monkeypatch):
    keys.db.execute(text("UPDATE user_api_keys SET check_tried_at = :at WHERE id = :id"),
                    {"at": keys.now - timedelta(hours=1), "id": keys.rows["never"]})
    _answering(monkeypatch, _unreachable)
    order = _checked_in_order(monkeypatch)

    key_daily_check.check_workspace_keys(now=keys.now)

    assert order == [keys.rows["stale"]]


def test_a_check_that_concludes_still_writes_its_state_and_when(keys, monkeypatch):
    def _refused(*_args):
        raise _SdkError(401)

    _answering(monkeypatch, _refused)

    assert key_daily_check.check_workspace_keys(now=keys.now) == {"refused": 2}
    for name in ("never", "stale"):
        status, checked_at, tried_at = _state(keys.db, keys.rows[name])
        assert status == "refused"
        assert checked_at >= keys.now - timedelta(minutes=1) and tried_at >= keys.now - timedelta(minutes=1)
    assert _state(keys.db, keys.rows["recent"])[0] == "works"


def test_the_key_is_marked_tried_before_its_check_starts(keys, monkeypatch):
    seen = []

    def _record(db, row):
        seen.append(_state(db, row.id)[2])
        raise RuntimeError("the check failed")

    monkeypatch.setattr(key_refusals, "check_and_record", _record)
    monkeypatch.setattr(key_daily_check, "MAX_KEYS_PER_RUN", 1)

    assert key_daily_check.check_workspace_keys(now=keys.now) == {"failed": 1}
    assert seen and seen[0] is not None


def test_a_key_read_for_another_workspace_is_neither_tried_nor_checked(keys, monkeypatch):
    monkeypatch.setattr(key_refusals, "check_and_record", lambda *_a: pytest.fail("a key was checked"))

    outcome = key_daily_check._check_one(keys.rows["never"], UUID(keys.workspaces["stale"]))

    assert outcome == key_daily_check.UNCHANGED
    assert _state(keys.db, keys.rows["never"])[2] is None
