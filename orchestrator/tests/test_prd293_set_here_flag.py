"""PRD-293 D24, D27: a person can set a setting here at the value it already shows (``set_here`` on a bulk item).

* A save that sends back every row unchanged, with no flag, marks nothing set here: the request limit stays off.
* ``set_here: true`` on a row not set here writes it and marks it set here, even at the value it shows: the
  request limit then applies, and a log level chosen on the screen wins over ``LOG_LEVEL``.
* A locked row is answered as without the flag; a row already set here at the same value is no change and leaves
  no audit record; a value out of range is refused with 422.

Real rows on Postgres, in a transaction rolled back at the end (``commit`` releases a savepoint): the two
categories' rows are replaced by four seeded ones, read through the resolver in this session.
"""
from __future__ import annotations

import uuid
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from api import system_settings as settings_api
from config import config
from core.auth.request_limit_sync import RequestLimitSync
from core.auth.request_limits import (
    BELOW_FLOOR,
    MIN_REQUESTS_PER_MINUTE,
    keep_limit_rows,
    limit_applies,
    requests_per_minute,
)
from core.models.system_settings import SystemSetting
from core.monitoring.log_level_sync import current_level_setting
from core.settings_register import resolver

LIMITS, LOGGING = "api_rate_limiting", "system_logging"
TWINS = ("APP_RATE_LIMIT_PER_MINUTE", "SERVER_KEY_REQUESTS_PER_MINUTE", "LOG_LEVEL")
SEEDED = {
    "requests": (LIMITS, "requests_per_minute", "60"),
    "server_key": (LIMITS, "server_key_requests_per_minute", "600"),
    "level": (LOGGING, "log_level", "INFO"),
    "format": (LOGGING, "log_format", "text"),
}
OUT_OF_RANGE = "20000"  # over the request limits' maximum of 10000


def test_an_item_carries_no_flag_unless_it_says_so():
    assert settings_api.BulkUpdateItem(id=1, value="60").set_here is False
    assert settings_api.BulkUpdateItem(id=1, value="60", set_here=True).set_here is True
    assert "even if it equals the value shown" in settings_api.BulkUpdateItem.model_fields["set_here"].description


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def db_session(test_engine):
    """A session whose commit releases a savepoint and whose rollback returns to one."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def admin(db_session, seed_workspace):
    tag = uuid.uuid4().hex[:8]
    pk = db_session.execute(text(
        "INSERT INTO users (username, email, name, is_active) VALUES (:u, :e, :n, true) RETURNING id"),
        {"u": f"admin-{tag}", "e": f"admin-{tag}@example.com", "n": "Operator"}).scalar_one()
    user = SimpleNamespace(id=pk, system_role="admin", email=None)
    return SimpleNamespace(auth_type="clerk", user=user, workspace_id=uuid.UUID(seed_workspace()), pk=pk)


@pytest.fixture
def rows(db_session, monkeypatch):
    """The Limits and Logging rows as a fresh install seeds them (each at its default, set by nobody), read by
    the resolver and the limits' refresher in this session. No twin is set; the lock and the plane are off."""
    for name in TWINS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    monkeypatch.setattr(config, "POLICY_PLANE_ENABLED", False)
    for category in (LIMITS, LOGGING):
        db_session.execute(text("DELETE FROM system_settings WHERE category = :c"), {"c": category})
    made = {name: SystemSetting(category=c, key=k, value=v, default_value=v) for name, (c, k, v) in SEEDED.items()}
    db_session.add_all(made.values())
    db_session.commit()
    monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(db_session))
    resolver.forget()
    keep_limit_rows({})
    yield SimpleNamespace(**{name: row.id for name, row in made.items()})
    resolver.forget()
    keep_limit_rows({})


def _stored(db, setting_id):
    db.expire_all()
    return db.get(SystemSetting, setting_id)


def _bulk(db, ctx, *items):
    return settings_api.bulk_update_settings(
        request=None, db=db, ctx=ctx, updates=[settings_api.BulkUpdateItem(**item) for item in items])


def _listed(db, ctx, category):
    return settings_api.list_system_settings(category=category, db=db, ctx=ctx)


def _refused(call, status: int) -> HTTPException:
    with pytest.raises(HTTPException) as refused:
        call()
    assert refused.value.status_code == status, refused.value.detail
    return refused.value


def _audits_of(db, setting_id) -> int:
    return db.execute(text(
        "SELECT count(*) FROM audit_logs WHERE resource_type = :t AND resource_id = :id"),
        {"t": settings_api.AUDIT_RESOURCE_TYPE, "id": str(setting_id)}).scalar_one()


def _limit_after_a_tick() -> bool:
    assert RequestLimitSync().tick() is True
    return limit_applies()


def test_a_save_that_sends_back_every_row_unchanged_marks_nothing(db_session, admin, rows):
    """What a section that echoes its whole snapshot sends: each row's value as loaded, no flag."""
    views = _listed(db_session, admin, LIMITS) + _listed(db_session, admin, LOGGING)
    echoed = [{"id": view.id, "value": view.value or view.default_value or ""} for view in views]

    answer = _bulk(db_session, admin, *echoed)

    assert answer["message"] == "Updated 0 settings successfully" and answer["settings"] == []
    assert all(_stored(db_session, view.id).set_at is None for view in views)
    assert _limit_after_a_tick() is False


def test_the_request_limit_chosen_at_the_value_it_shows_is_set_here_and_applies(db_session, admin, rows):
    answer = _bulk(db_session, admin, {"id": rows.requests, "value": "60", "set_here": True})

    assert answer["message"] == "Updated 1 settings successfully"
    (view,) = answer["settings"]
    assert (view.key, view.value, view.source) == ("requests_per_minute", "60", resolver.SOURCE_HERE)
    stored = _stored(db_session, rows.requests)
    assert stored.value == "60" and stored.set_at is not None and stored.set_by == admin.pk
    assert _limit_after_a_tick() is True and requests_per_minute() == 60


def test_a_level_chosen_at_its_default_wins_over_the_environment(db_session, admin, rows, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setattr(config, "LOG_LEVEL", "WARNING")
    resolver.forget()
    assert current_level_setting() == "WARNING"

    answer = _bulk(db_session, admin, {"id": rows.level, "value": "INFO", "set_here": True})

    (view,) = answer["settings"]
    assert (view.value, view.source) == ("INFO", resolver.SOURCE_HERE)
    assert _stored(db_session, rows.level).set_at is not None
    assert current_level_setting() == "INFO"


def test_a_locked_row_is_answered_as_without_the_flag(db_session, admin, rows, monkeypatch):
    monkeypatch.setenv("APP_RATE_LIMIT_PER_MINUTE", "75")
    monkeypatch.setattr(config, "APP_RATE_LIMIT_PER_MINUTE", 75)
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", True)

    refused = _refused(lambda: _bulk(db_session, admin, {"id": rows.requests, "value": "90", "set_here": True}), 409)
    assert refused.detail == resolver.LOCKED_MESSAGE
    for shown in ("75", "60"):  # the environment's value it shows, and the stored one: no change, not refused
        assert _bulk(db_session, admin, {"id": rows.requests, "value": shown, "set_here": True})["settings"] == []
    assert _stored(db_session, rows.requests).set_at is None


def test_a_row_already_set_here_is_no_change_at_the_same_value(db_session, admin, rows):
    _bulk(db_session, admin, {"id": rows.requests, "value": "60", "set_here": True})
    first = _stored(db_session, rows.requests).set_at

    answer = _bulk(db_session, admin, {"id": rows.requests, "value": "60", "set_here": True})

    assert answer["message"] == "Updated 0 settings successfully" and answer["settings"] == []
    assert _stored(db_session, rows.requests).set_at == first
    assert _audits_of(db_session, rows.requests) == 1  # PRD-313: the first save's, and none for the second


@pytest.mark.parametrize("value", [str(MIN_REQUESTS_PER_MINUTE - 1), OUT_OF_RANGE])
def test_a_value_out_of_range_is_refused_with_the_flag_too(db_session, admin, rows, value):
    refused = _refused(lambda: _bulk(db_session, admin, {"id": rows.requests, "value": value, "set_here": True}), 422)
    if value != OUT_OF_RANGE:
        assert refused.detail == BELOW_FLOOR.format(floor=MIN_REQUESTS_PER_MINUTE)
    assert _stored(db_session, rows.requests).set_at is None
