"""PRD-293 US-109 (§4.6): the install's Voice switch and fields record who set them, and when.

* ``live_settings.set_voice_setting`` records ``set_at`` and ``set_by`` for a person's save (``SavedBy``) and
  neither for a write with no person; arming and disarming (``modules/voice/arming.arm``) save as the caller.
* The system-settings list then names the person beside the row. The push-service switch is held to the same
  rule in ``test_prd266_push_consent.py``.

Against Postgres; each test runs in a transaction rolled back at the end (``commit`` releases a savepoint).
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from api import system_settings as settings_api
from core.models.system_settings import SavedBy, SystemSetting
from modules.voice import arming, live_settings

PERSON = "Ana Operator"
CATEGORY = live_settings.VOICE_SETTINGS_CATEGORY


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
def admin(db_session):
    """A system admin with a name; no voice rows yet, so each write makes its row."""
    db_session.execute(text("DELETE FROM system_settings WHERE category = :c"), {"c": CATEGORY})
    tag = uuid.uuid4().hex[:8]
    pk = db_session.execute(text(
        "INSERT INTO users (username, email, name, is_active) VALUES (:u, :e, :n, true) RETURNING id"),
        {"u": f"voice-{tag}", "e": f"voice-{tag}@example.com", "n": PERSON}).scalar_one()
    user = SimpleNamespace(id=pk, system_role="admin", email=None)
    return SimpleNamespace(auth_type="clerk", user=user, workspace_id=uuid.uuid4(), pk=pk)


def _row(db, key: str) -> SystemSetting:
    db.expire_all()
    return db.query(SystemSetting).filter(SystemSetting.category == CATEGORY, SystemSetting.key == key).one()


def test_a_persons_save_records_when_and_who_on_a_new_row_and_an_existing_one(db_session, admin):
    live_settings.set_voice_setting(db_session, live_settings.KEY_RETELL_AGENT_ID, "agent_1", SavedBy(admin.pk))
    db_session.commit()
    first = _row(db_session, live_settings.KEY_RETELL_AGENT_ID)
    assert first.set_by == admin.pk and first.set_at is not None

    live_settings.set_voice_setting(db_session, live_settings.KEY_RETELL_AGENT_ID, "agent_2", SavedBy(None))
    db_session.commit()
    second = _row(db_session, live_settings.KEY_RETELL_AGENT_ID)
    assert (second.value, second.set_by) == ("agent_2", None) and second.set_at is not None


def test_a_write_for_no_person_records_neither(db_session, admin):
    live_settings.set_voice_setting(db_session, live_settings.KEY_LIVE_ENABLED, "false")
    db_session.commit()

    row = _row(db_session, live_settings.KEY_LIVE_ENABLED)
    assert (row.value, row.set_at, row.set_by) == ("false", None, None)


def test_disarming_saves_as_the_caller_and_the_list_names_them(db_session, admin):
    answer = asyncio.run(arming.arm(db_session, enabled=False, api_key=None, voice_id=None,
                                    workspace_id=admin.workspace_id, caller=admin))

    assert answer["platform_enabled"] is False
    row = _row(db_session, live_settings.KEY_LIVE_ENABLED)
    assert (row.value, row.set_by) == ("false", admin.pk) and row.set_at is not None
    (view,) = settings_api.list_system_settings(category=CATEGORY, db=db_session, ctx=admin)
    assert (view.key, view.set_by_name) == (live_settings.KEY_LIVE_ENABLED, PERSON) and view.set_at


def test_a_secret_armed_by_a_person_is_listed_set_by_them_without_its_value(db_session, admin):
    live_settings.set_voice_setting(db_session, live_settings.KEY_RETELL_API_KEY, "stored-key-for-tests",
                                    SavedBy(admin.pk))
    db_session.commit()

    (view,) = settings_api.list_system_settings(category=CATEGORY, db=db_session, ctx=admin)
    assert (view.value, view.is_set, view.set_by_name) == (None, True, PERSON)
