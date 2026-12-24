"""PRD-293 US-109 and US-108 (server side): one rule for a secret, and a reset with a record.

* No answer of the system-settings routes carries the value of a row marked ``is_sensitive``: the list, by
  category, the bulk update, the reset and its preview. Each row answered
  carries ``is_set``, ``set_at`` and the name of the person who set it.
* A save from a route, and Auto's settings tool, record when and by whom (``set_at``, ``set_by``); a row a bulk
  update leaves as it was is not marked; the seed writes neither.
* A secret sent empty keeps its value; ``remove`` empties a secret and is refused for any other row.
* A reset skips every secret and every row at its default, clears ``set_at`` and ``set_by`` on the rows it
  changes, and writes one audit record for each; its preview lists exactly those rows and changes nothing.
* A new voice provider's key, saved by the bulk update or by Auto's settings tool, also becomes the webhook
  secret when that one is empty or holds the old key; a webhook secret of its own is never overwritten.

Against Postgres; each test runs in a transaction rolled back at the end (``commit`` releases a savepoint).
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from sqlalchemy import text

from api import system_settings as settings_api
from core.models.system_settings import SystemSetting, SystemSettingResponse
from modules.tools.discovery import handlers_workspace as tools

SECRET = "stored-secret-value-for-tests"
NEW_SECRET = "replacement-secret-value-for-tests"
PERSON = "Ana Operator"


# --------------------------------------------------------------------------- the answer's shape (no database)


def _row(**over):
    stamp = datetime(2026, 12, 5, tzinfo=timezone.utc)
    base = dict(id=1, category="voice", key="retell_api_key", value=SECRET, value_type="string", description=None,
                is_sensitive=True, is_required=False, default_value=SECRET, validation_rules=None,
                created_at=stamp, updated_at=stamp, created_by="system", set_at=stamp, set_by=3)
    return SimpleNamespace(**{**base, **over})


def test_a_sensitive_row_is_answered_set_without_its_value_or_default():
    view = SystemSettingResponse.model_validate(_row())
    assert (view.value, view.default_value, view.is_set) == (None, None, True)
    assert SECRET not in json.dumps(jsonable_encoder(view))
    assert SystemSettingResponse.model_validate(_row(value="")).is_set is False


def test_another_row_keeps_its_value_and_says_it_is_set():
    view = SystemSettingResponse.model_validate(_row(is_sensitive=False, value="a", default_value="b"))
    assert (view.value, view.default_value, view.is_set) == ("a", "b", True)


def test_autos_settings_tool_is_told_who_it_acts_for():
    """The executor strips any ``_driving_user_id`` the model wrote and injects the person (F133)."""
    from modules.tools.discovery.platform_executor import _DRIVER_AWARE_ACTIONS

    assert "platform_update_system_setting" in _DRIVER_AWARE_ACTIONS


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
    """A system admin with a name, as the routes' caller."""
    tag = uuid.uuid4().hex[:8]
    pk = db_session.execute(text(
        "INSERT INTO users (username, email, name, is_active) VALUES (:u, :e, :n, true) RETURNING id"),
        {"u": f"admin-{tag}", "e": f"admin-{tag}@example.com", "n": PERSON}).scalar_one()
    user = SimpleNamespace(id=pk, system_role="admin", email=None)
    return SimpleNamespace(auth_type="clerk", user=user, workspace_id=uuid.UUID(seed_workspace()), pk=pk)


@pytest.fixture
def rows(db_session):
    """In a category of its own: a secret, a row off its default and a row at it."""
    category = f"prd293-us109-{uuid.uuid4().hex[:8]}"
    made = {
        "secret": SystemSetting(category=category, key="api_key", value=SECRET, default_value="", is_sensitive=True),
        "plain": SystemSetting(category=category, key="mode", value="b", default_value="a"),
        "at_default": SystemSetting(category=category, key="level", value="a", default_value="a"),
    }
    db_session.add_all(made.values())
    db_session.commit()
    return SimpleNamespace(category=category, **{name: row.id for name, row in made.items()})


def _stored(db, setting_id: int) -> SystemSetting:
    db.expire_all()
    return db.get(SystemSetting, setting_id)


def _bulk(db, ctx, *items):
    return settings_api.bulk_update_settings(
        request=None, db=db, ctx=ctx, updates=[settings_api.BulkUpdateItem(**item) for item in items])


ROUTES = {
    "list": lambda db, ctx, r: settings_api.list_system_settings(category=r.category, db=db, ctx=ctx),
    "by category": lambda db, ctx, r: settings_api.get_settings_by_category(db=db, ctx=ctx),
    "bulk update": lambda db, ctx, r: _bulk(db, ctx, {"id": r.secret, "value": NEW_SECRET}),
    "reset": lambda db, ctx, r: settings_api.reset_settings_to_defaults(category=r.category, db=db, ctx=ctx),
    "reset preview": lambda db, ctx, r: settings_api.preview_reset(category=r.category, db=db, ctx=ctx),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_no_answer_carries_a_secrets_value(db_session, admin, rows, route):
    answer = json.dumps(jsonable_encoder(ROUTES[route](db_session, admin, rows)))
    assert SECRET not in answer and NEW_SECRET not in answer


def test_the_list_says_a_secret_is_set_and_who_set_it(db_session, admin, rows):
    _bulk(db_session, admin, {"id": rows.secret, "value": NEW_SECRET})

    views = {view.key: view for view in settings_api.list_system_settings(
        category=rows.category, db=db_session, ctx=admin)}

    secret = views["api_key"]
    assert (secret.value, secret.is_set, secret.set_by_name) == (None, True, PERSON) and secret.set_at
    assert (views["mode"].value, views["mode"].is_set, views["mode"].set_at) == ("b", True, None)
    assert _stored(db_session, rows.secret).value == NEW_SECRET  # the server keeps reading it


def test_a_save_records_when_and_by_whom(db_session, admin, rows):
    answer = _bulk(db_session, admin, {"id": rows.plain, "value": "c"}, {"id": rows.at_default, "value": "a"})

    assert answer["message"] == "Updated 1 settings successfully"
    (view,) = answer["settings"]
    assert (view.key, view.value, view.set_by_name) == ("mode", "c", PERSON) and view.set_at
    saved, untouched = _stored(db_session, rows.plain), _stored(db_session, rows.at_default)
    assert saved.set_at is not None and saved.set_by == admin.pk
    assert (untouched.set_at, untouched.set_by) == (None, None)

    (one,) = _bulk(db_session, admin, {"id": rows.at_default, "value": "z"})["settings"]
    assert one.set_by_name == PERSON and _stored(db_session, rows.at_default).set_by == admin.pk


def test_an_empty_secret_keeps_the_stored_value(db_session, admin, rows):
    answer = _bulk(db_session, admin, {"id": rows.secret, "value": ""}, {"id": rows.secret, "value": "  "})
    (listed,) = [view for view in settings_api.list_system_settings(category=rows.category, db=db_session, ctx=admin)
                 if view.id == rows.secret]

    assert answer["settings"] == [] and listed.is_set is True
    stored = _stored(db_session, rows.secret)
    assert (stored.value, stored.set_at) == (SECRET, None)


def test_remove_empties_a_secret_and_is_refused_for_any_other_row(db_session, admin, rows):
    (view,) = _bulk(db_session, admin, {"id": rows.secret, "remove": True})["settings"]
    assert (view.is_set, view.value) == (False, None) and _stored(db_session, rows.secret).value == ""

    with pytest.raises(HTTPException) as refused:
        _bulk(db_session, admin, {"id": rows.plain, "remove": True})
    assert (refused.value.status_code, refused.value.detail) == (422, settings_api.REMOVE_NOT_A_SECRET)
    assert _stored(db_session, rows.plain).value == "b"


def test_the_preview_lists_exactly_the_rows_a_reset_changes_and_changes_nothing(db_session, admin, rows):
    preview = settings_api.preview_reset(category=rows.category, db=db_session, ctx=admin)

    assert [(c.id, c.value, c.default_value) for c in preview.changes] == [(rows.plain, "b", "a")]
    assert _stored(db_session, rows.plain).value == "b"
    answer = settings_api.reset_settings_to_defaults(category=rows.category, db=db_session, ctx=admin)
    assert [view.id for view in answer["settings"]] == [change.id for change in preview.changes]


def _audits(db, workspace_id) -> list:
    return db.execute(text(
        "SELECT resource_id, user_id, details FROM audit_logs WHERE workspace_id = CAST(:ws AS uuid) AND action = :a"),
        {"ws": str(workspace_id), "a": settings_api.RESET_AUDIT_ACTION}).all()


def test_a_reset_skips_secrets_clears_the_marks_and_records_each_row(db_session, admin, rows):
    _bulk(db_session, admin, {"id": rows.plain, "value": "c"})

    answer = settings_api.reset_settings_to_defaults(category=rows.category, db=db_session, ctx=admin)

    assert answer["message"] == "Reset 1 settings to default values"
    plain = _stored(db_session, rows.plain)
    assert (plain.value, plain.set_at, plain.set_by) == ("a", None, None)
    assert _stored(db_session, rows.secret).value == SECRET
    ((resource_id, user_id, details),) = _audits(db_session, admin.workspace_id)
    assert (resource_id, user_id) == (str(rows.plain), admin.pk)
    assert (details["key"], details["old_value"], details["new_value"]) == ("mode", "c", "a")


def test_a_reset_with_nothing_to_change_records_nothing(db_session, admin, rows):
    settings_api.reset_settings_to_defaults(category=rows.category, db=db_session, ctx=admin)
    answer = settings_api.reset_settings_to_defaults(category=rows.category, db=db_session, ctx=admin)

    assert answer == {"message": "Reset 0 settings to default values", "settings": []}
    assert len(_audits(db_session, admin.workspace_id)) == 1


def test_a_reset_whose_record_cannot_be_written_is_not_made(db_session, admin, rows):
    _bulk(db_session, admin, {"id": rows.plain, "value": "c"})
    # A workspace that does not exist: the audit row's workspace reference cannot be written.
    nowhere = SimpleNamespace(**{**vars(admin), "workspace_id": uuid.uuid4()})

    with pytest.raises(HTTPException) as refused:
        settings_api.reset_settings_to_defaults(category=rows.category, db=db_session, ctx=nowhere)

    assert (refused.value.status_code, refused.value.detail) == (500, settings_api.RESET_NOT_RECORDED)
    plain = _stored(db_session, rows.plain)
    assert (plain.value, plain.set_by) == ("c", admin.pk) and plain.set_at is not None
    assert _audits(db_session, nowhere.workspace_id) == []


def test_a_bulk_update_that_lists_a_row_twice_changes_it_once_from_its_true_value(db_session, admin, rows):
    items = [settings_api.BulkUpdateItem(id=rows.plain, value=value) for value in ("c", "d")]

    changed = settings_api._apply_bulk_changes(settings_api._resolve_bulk_changes(db_session, items), admin.pk)

    assert [(setting.id, setting.value, old_value) for setting, old_value in changed] == [(rows.plain, "d", "b")]
    db_session.rollback()
    answer = _bulk(db_session, admin, {"id": rows.plain, "value": "c"}, {"id": rows.plain, "value": "d"})
    assert answer["message"] == "Updated 1 settings successfully"
    assert [view.value for view in answer["settings"]] == ["d"] and _stored(db_session, rows.plain).value == "d"


def test_the_seed_writes_neither_mark(db_session, admin):
    from core.seeds.seed_system_settings import seed_system_settings

    seed_system_settings(db_session)
    marked = ("general", "coordinator_consistency_check_enabled")
    reseeded = ("general", "memory_store_max_chars")
    db_session.execute(text("UPDATE system_settings SET set_at = now(), set_by = :p WHERE category = :c AND key = :k"),
                       {"p": admin.pk, "c": marked[0], "k": marked[1]})
    db_session.execute(text("DELETE FROM system_settings WHERE category = :c AND key = :k"),
                       {"c": reseeded[0], "k": reseeded[1]})

    seed_system_settings(db_session)

    def marks(category, key):
        return db_session.execute(text(
            "SELECT set_at IS NOT NULL, set_by FROM system_settings WHERE category = :c AND key = :k"),
            {"c": category, "k": key}).one()

    assert tuple(marks(*marked)) == (True, admin.pk)
    assert tuple(marks(*reseeded)) == (False, None)


def test_autos_settings_tool_records_the_person_and_never_empties_a_secret(db_session, admin, rows):
    changed = asyncio.run(tools.update_system_setting(db_session, admin.workspace_id, {
        "category": rows.category, "key": "mode", "value": "t", "_driving_user_id": admin.pk}))
    refused = asyncio.run(tools.update_system_setting(db_session, admin.workspace_id, {
        "category": rows.category, "key": "api_key", "value": " ", "_driving_user_id": admin.pk}))

    assert changed["success"] is True and changed["setting"]["is_set"] is True
    stored = _stored(db_session, rows.plain)
    assert (stored.value, stored.set_by) == ("t", admin.pk) and stored.set_at is not None
    assert refused == {"success": False, "error": tools.SECRET_NOT_EMPTIED}
    assert _stored(db_session, rows.secret).value == SECRET


# --------------------------------------------------------------------------- the voice provider's key (Postgres)

OLD_KEY = "old-voice-key-for-tests"
NEW_KEY = "new-voice-key-for-tests"
OWN_SECRET = "own-webhook-secret-for-tests"


@pytest.fixture
def voice(db_session):
    """Stores the voice provider's two secrets, set by nobody: ``voice(key, webhook_secret)`` answers their ids."""

    def _store(key, webhook_secret):
        db_session.execute(text("DELETE FROM system_settings WHERE category = 'voice' "
                                "AND key IN ('retell_api_key', 'retell_webhook_secret')"))
        made = {
            "key": SystemSetting(category="voice", key="retell_api_key", value=key, is_sensitive=True),
            "secret": SystemSetting(
                category="voice", key="retell_webhook_secret", value=webhook_secret, is_sensitive=True),
        }
        db_session.add_all(made.values())
        db_session.commit()
        return SimpleNamespace(**{name: row.id for name, row in made.items()})

    return _store


def _save_key_with_the_tool(db, ctx, stored):
    answer = asyncio.run(tools.update_system_setting(db, ctx.workspace_id, {
        "category": "voice", "key": "retell_api_key", "value": NEW_KEY, "_driving_user_id": ctx.pk}))
    assert answer["success"] is True


KEY_SAVES = {
    "bulk update": lambda db, ctx, stored: _bulk(db, ctx, {"id": stored.key, "value": NEW_KEY}),
    "Auto's settings tool": _save_key_with_the_tool,
}
every_key_save = pytest.mark.parametrize("save", sorted(KEY_SAVES))


@every_key_save
@pytest.mark.parametrize("webhook_secret", [None, "", OLD_KEY])
def test_a_new_voice_key_becomes_the_webhook_secret_that_was_empty_or_the_old_key(
        db_session, admin, voice, save, webhook_secret):
    stored = voice(OLD_KEY, webhook_secret)

    KEY_SAVES[save](db_session, admin, stored)

    assert _stored(db_session, stored.key).value == NEW_KEY
    secret = _stored(db_session, stored.secret)
    assert (secret.value, secret.set_by) == (NEW_KEY, admin.pk) and secret.set_at is not None


@every_key_save
def test_a_new_voice_key_leaves_a_webhook_secret_of_its_own(db_session, admin, voice, save):
    stored = voice(OLD_KEY, OWN_SECRET)

    KEY_SAVES[save](db_session, admin, stored)

    assert _stored(db_session, stored.key).value == NEW_KEY
    secret = _stored(db_session, stored.secret)
    assert (secret.value, secret.set_at) == (OWN_SECRET, None)


@every_key_save
def test_a_new_voice_key_leaves_a_webhook_secret_the_environment_holds(db_session, admin, voice, save, monkeypatch):
    stored = voice(OLD_KEY, OLD_KEY)
    monkeypatch.setattr(settings_api.resolver, "is_locked", lambda category, key: key == "retell_webhook_secret")

    KEY_SAVES[save](db_session, admin, stored)

    assert _stored(db_session, stored.key).value == NEW_KEY
    assert _stored(db_session, stored.secret).value == OLD_KEY


@pytest.mark.parametrize("sent, kept", [
    ({"value": OWN_SECRET}, OWN_SECRET),
    ({"value": OLD_KEY}, OLD_KEY),  # chosen again: still the person's choice
    ({"remove": True}, ""),
    ({"value": ""}, NEW_KEY),  # a secret sent empty is not sent
])
def test_a_webhook_secret_sent_with_the_new_voice_key_wins(db_session, admin, voice, sent, kept):
    stored = voice(OLD_KEY, OLD_KEY)

    _bulk(db_session, admin, {"id": stored.key, "value": NEW_KEY}, {"id": stored.secret, **sent})

    assert _stored(db_session, stored.key).value == NEW_KEY
    assert _stored(db_session, stored.secret).value == kept


@pytest.mark.parametrize("webhook_secret, left", [(OLD_KEY, ""), (OWN_SECRET, OWN_SECRET)])
def test_removing_the_voice_key_empties_only_a_webhook_secret_equal_to_it(
        db_session, admin, voice, webhook_secret, left):
    """Left behind, the old key would pass for a webhook secret of its own when the next key is saved."""
    stored = voice(OLD_KEY, webhook_secret)

    _bulk(db_session, admin, {"id": stored.key, "remove": True})

    assert _stored(db_session, stored.key).value == ""
    assert _stored(db_session, stored.secret).value == left


def test_the_webhook_secrets_change_is_answered_and_recorded_without_its_value(db_session, admin, voice, caplog):
    stored = voice(OLD_KEY, OLD_KEY)

    with caplog.at_level(logging.INFO, logger=settings_api.__name__):
        answer = _bulk(db_session, admin, {"id": stored.key, "value": NEW_KEY})

    assert [view.id for view in answer["settings"]] == [stored.key, stored.secret]
    records = db_session.execute(text(
        "SELECT resource_id, details FROM audit_logs WHERE workspace_id = CAST(:ws AS uuid) AND action = :a"),
        {"ws": str(admin.workspace_id), "a": settings_api.CHANGED_AUDIT_ACTION}).all()
    assert {resource_id for resource_id, _ in records} == {str(stored.key), str(stored.secret)}
    logged = [record.getMessage() for record in caplog.records if record.name == settings_api.__name__]
    told = json.dumps([jsonable_encoder(answer), [details for _, details in records], logged])
    assert OLD_KEY not in told and NEW_KEY not in told
