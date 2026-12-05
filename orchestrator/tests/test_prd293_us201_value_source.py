"""PRD-293 US-201: where an install-wide value comes from, in one order (§4.6, D24).

* Set here (``set_at`` not null) wins, then the environment, then the default; each row says which
  (``source``) and whether it is ``locked``; a row from the environment shows the environment's value.
* The resolver reads through a cache: a second read asks nothing, ``forget`` drops it; a failed read falls
  back to the environment or the default, and a strict read raises ``SettingReadFailed``.
* The install's lock (off by default) refuses a write from the routes and from Auto's settings tool, and a
  reset, of a row the environment sets. A setting only the environment sets is refused whatever the lock.
* Reset of one row clears ``set_at`` and ``set_by`` and writes one audit record.
* A secret's value is in no answer, whatever its source; an editor or a viewer reaches none of these routes.

The resolver is given a small register of its own (``resolver._entry_for``) and the test's session
(``resolver._session_scope``). The database tests run against Postgres in a transaction rolled back at the
end (``commit`` releases a savepoint).
"""
from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from sqlalchemy import text

from api import system_settings as settings_api
from config import config
from core.models.system_settings import SystemSetting, SystemSettingCreate, SystemSettingUpdate
from core.settings_register import resolver
from modules.tools.discovery import handlers_workspace as tools

TWIN = "PRD293_US201_TWIN"
SECRET_TWIN = "PRD293_US201_SECRET_TWIN"
ONLY_TWIN = "PRD293_US201_ONLY_TWIN"
SECRET = "stored-secret-value-for-tests"
ENV_SECRET = "environment-secret-value-for-tests"


def _entry(category, key, env, *, changed_by="operator", secret=False):
    return SimpleNamespace(category=category, key=key, env=env, changed_by=changed_by, secret=secret)


@pytest.fixture
def category():
    return f"prd293-us201-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def register(monkeypatch, category):
    """A register of three settings: a limit the environment can also set, a secret, and a setting only the
    environment sets. No twin is set and the lock is off until a test says otherwise."""
    entries = {
        (category, "per_minute"): _entry(category, "per_minute", TWIN),
        (category, "token"): _entry(category, "token", SECRET_TWIN, secret=True),
        (category, "log_format"): _entry(category, "log_format", ONLY_TWIN, changed_by="environment"),
    }
    monkeypatch.setattr(resolver, "_entry_for", lambda c, k: entries.get((c, k)))
    for name in (TWIN, SECRET_TWIN, ONLY_TWIN):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    resolver.forget()
    yield entries
    resolver.forget()


# --------------------------------------------------------------------------- the cache and a failed read


class _OneRow:
    """A session that answers one row and counts its queries."""

    def __init__(self, row):
        self.row, self.queries = row, 0

    def query(self, *entities):
        self.queries += 1
        return self

    def filter(self, *criteria):
        return self

    def first(self):
        return self.row


@contextmanager
def _down():
    raise RuntimeError("the database cannot be reached")
    yield  # pragma: no cover


def test_the_cache_serves_a_second_read_without_a_query_and_forget_drops_it(monkeypatch, register, category):
    session = _OneRow(SimpleNamespace(value="90", set_at=datetime.now(timezone.utc)))
    monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(session))

    assert resolver.setting_value(category, "per_minute", 75, 10) == 90
    assert resolver.setting_value(category, "per_minute", 75, 10) == 90
    assert resolver.source_of(category, "per_minute") == resolver.SOURCE_HERE
    assert session.queries == 1

    resolver.forget(category, "per_minute")
    resolver.setting_value(category, "per_minute", 75, 10)
    assert session.queries == 2


def test_a_failed_read_falls_back_to_the_environment_or_the_default_and_is_not_cached(
        monkeypatch, register, category):
    monkeypatch.setattr(resolver, "_session_scope", _down)
    assert resolver.setting_value(category, "per_minute", 75, 10) == 10
    monkeypatch.setenv(TWIN, "75")
    assert resolver.setting_value(category, "per_minute", 75, 10) == 75

    session = _OneRow(SimpleNamespace(value="90", set_at=datetime.now(timezone.utc)))
    monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(session))
    assert resolver.setting_value(category, "per_minute", 75, 10) == 90 and session.queries == 1


def test_a_strict_read_says_it_failed_and_caches_nothing(monkeypatch, register, category):
    monkeypatch.setattr(resolver, "_session_scope", _down)
    with pytest.raises(resolver.SettingReadFailed):
        resolver.setting_value(category, "per_minute", 75, 10, strict=True)

    session = _OneRow(None)
    monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(session))
    assert resolver.setting_value(category, "per_minute", 75, 10, strict=True) == 10 and session.queries == 1


def test_a_setting_with_no_twin_keeps_its_read_and_a_strict_one_says_it_failed(monkeypatch, register):
    from core.llm import manager

    monkeypatch.setattr(manager, "get_system_setting", lambda c, k, d=None: None)
    assert resolver.setting_value("no", "twin", "from-env", "dflt") == "from-env"
    monkeypatch.setattr(manager, "get_system_setting", lambda c, k, d=None: "stored")
    assert resolver.setting_value("no", "twin", "from-env", "dflt") == "stored"

    def _fails(category, key):
        raise RuntimeError("the database cannot be reached")

    monkeypatch.setattr(manager, "read_system_setting", _fails)
    with pytest.raises(resolver.SettingReadFailed):
        resolver.setting_value("no", "twin", "from-env", "dflt", strict=True)


def test_the_lock_is_off_by_default():
    from config import Config

    assert Config.SETTINGS_ENVIRONMENT_LOCK is False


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
def rows(db_session, register, category, monkeypatch):
    """The register's three settings as seeded rows, and a plain one, read by the resolver in this session."""
    made = {
        "limit": SystemSetting(category=category, key="per_minute", value="60", default_value="60"),
        "secret": SystemSetting(category=category, key="token", value=SECRET, default_value="", is_sensitive=True),
        "only_env": SystemSetting(category=category, key="log_format", value="text", default_value="json"),
        "plain": SystemSetting(category=category, key="mode", value="a", default_value="a"),
    }
    db_session.add_all(made.values())
    db_session.commit()
    monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(db_session))
    return SimpleNamespace(category=category, **{name: row.id for name, row in made.items()})


def _stored(db, setting_id):
    db.expire_all()
    return db.get(SystemSetting, setting_id)


def _bulk(db, ctx, *items):
    return settings_api.bulk_update_settings(
        request=None, db=db, ctx=ctx, updates=[settings_api.BulkUpdateItem(**item) for item in items])


def _listed(db, ctx, category):
    return {view.key: view for view in settings_api.list_system_settings(category=category, db=db, ctx=ctx)}


def _limit(category):
    return resolver.setting_value(category, "per_minute", 75, 10)


def _refused(call, status, message):
    with pytest.raises(HTTPException) as refused:
        call()
    assert (refused.value.status_code, refused.value.detail) == (status, message)


def test_set_here_wins_then_the_environment_then_the_default(db_session, admin, rows, monkeypatch):
    c = rows.category
    assert (_limit(c), resolver.source_of(c, "per_minute")) == (60, "default")

    monkeypatch.setenv(TWIN, "75")
    monkeypatch.setattr(config, TWIN, "75", raising=False)
    assert (_limit(c), resolver.source_of(c, "per_minute")) == (75, "environment")
    view = _listed(db_session, admin, c)["per_minute"]
    assert (view.source, view.value, view.locked) == ("environment", "75", False)

    _bulk(db_session, admin, {"id": rows.limit, "value": "90"})
    assert (_limit(c), resolver.source_of(c, "per_minute")) == (90, "here")
    assert _listed(db_session, admin, c)["per_minute"].value == "90"

    settings_api.reset_settings_to_defaults(category=c, key="per_minute", db=db_session, ctx=admin)
    assert (_limit(c), resolver.source_of(c, "per_minute")) == (75, "environment")


def _audits(db, workspace_id):
    return db.execute(text(
        "SELECT resource_id, details FROM audit_logs WHERE workspace_id = CAST(:ws AS uuid) AND action = :a"),
        {"ws": str(workspace_id), "a": settings_api.RESET_AUDIT_ACTION}).all()


def test_a_reset_of_one_row_clears_its_marks_and_writes_one_record(db_session, admin, rows):
    _bulk(db_session, admin, {"id": rows.limit, "value": "90"}, {"id": rows.plain, "value": "b"})

    answer = settings_api.reset_settings_to_defaults(
        category=rows.category, key="per_minute", db=db_session, ctx=admin)

    assert [view.key for view in answer["settings"]] == ["per_minute"]
    limit, plain = _stored(db_session, rows.limit), _stored(db_session, rows.plain)
    assert (limit.value, limit.set_at, limit.set_by) == ("60", None, None)
    assert plain.value == "b" and plain.set_at is not None
    ((resource_id, details),) = _audits(db_session, admin.workspace_id)
    assert resource_id == str(rows.limit) and (details["old_value"], details["new_value"]) == ("90", "60")


def test_a_reset_of_one_row_names_its_category(db_session, admin, rows):
    _refused(lambda: settings_api.reset_settings_to_defaults(key="per_minute", db=db_session, ctx=admin),
             422, settings_api.KEY_WITHOUT_CATEGORY)


def test_the_lock_refuses_the_routes_the_tool_and_reset(db_session, admin, rows, monkeypatch):
    c, locked = rows.category, resolver.LOCKED_MESSAGE
    _bulk(db_session, admin, {"id": rows.limit, "value": "90"})
    monkeypatch.setenv(TWIN, "75")
    monkeypatch.setattr(config, TWIN, "75", raising=False)
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", True)

    view = _listed(db_session, admin, c)["per_minute"]
    assert (view.source, view.locked, view.value) == ("environment", True, "75") and _limit(c) == 75
    _refused(lambda: settings_api.update_system_setting(
        setting_id=rows.limit, update_data=SystemSettingUpdate(value="80"), db=db_session, ctx=admin), 409, locked)
    _refused(lambda: _bulk(db_session, admin, {"id": rows.limit, "value": "80"}), 409, locked)
    _refused(lambda: settings_api.reset_settings_to_defaults(category=c, key="per_minute", db=db_session, ctx=admin),
             409, locked)
    tool = asyncio.run(tools.update_system_setting(db_session, admin.workspace_id, {
        "category": c, "key": "per_minute", "value": "80", "_driving_user_id": admin.pk}))
    assert tool == {"success": False, "error": locked, "status_code": 409}

    assert _bulk(db_session, admin, {"id": rows.limit, "value": "75"})["settings"] == []  # what it shows: no change
    settings_api.reset_settings_to_defaults(category=c, db=db_session, ctx=admin)  # the section skips it
    assert _stored(db_session, rows.limit).value == "90"


def test_with_the_lock_off_a_row_the_environment_sets_can_be_set_here(db_session, admin, rows, monkeypatch):
    monkeypatch.setenv(TWIN, "75")
    assert resolver.is_locked(rows.category, "per_minute") is False

    tool = asyncio.run(tools.update_system_setting(db_session, admin.workspace_id, {
        "category": rows.category, "key": "per_minute", "value": "80", "_driving_user_id": admin.pk}))

    assert tool["success"] is True and tool["setting"]["source"] == "here"
    assert _limit(rows.category) == 80


def test_a_setting_only_the_environment_sets_is_never_written_here(db_session, admin, rows):
    c, words = rows.category, resolver.ENVIRONMENT_ONLY_MESSAGE

    view = _listed(db_session, admin, c)["log_format"]
    assert (view.source, view.locked) == ("environment", True)
    _refused(lambda: settings_api.update_system_setting(
        setting_id=rows.only_env, update_data=SystemSettingUpdate(value="json"), db=db_session, ctx=admin), 409, words)
    _refused(lambda: settings_api.create_system_setting(setting_data=SystemSettingCreate(
        category=c, key="log_format", value="json"), db=db_session, ctx=admin), 409, words)
    tool = asyncio.run(tools.update_system_setting(db_session, admin.workspace_id, {
        "category": c, "key": "log_format", "value": "json", "_driving_user_id": admin.pk}))
    assert tool == {"success": False, "error": words, "status_code": 409}

    settings_api.reset_settings_to_defaults(category=c, db=db_session, ctx=admin)
    assert _stored(db_session, rows.only_env).value == "text"


def _answers(db, ctx, category):
    routes = settings_api.list_system_settings(category=category, db=db, ctx=ctx)
    listed = asyncio.run(tools.list_system_settings(db, ctx.workspace_id, {"category": category}))
    return json.dumps(jsonable_encoder({"routes": routes, "tool": listed}))


def test_a_secrets_value_is_in_no_answer_whatever_its_source(db_session, admin, rows, monkeypatch):
    c = rows.category
    monkeypatch.setattr(config, SECRET_TWIN, ENV_SECRET, raising=False)
    seen = {"default": _answers(db_session, admin, c)}
    monkeypatch.setenv(SECRET_TWIN, ENV_SECRET)
    seen["environment"] = _answers(db_session, admin, c)
    _bulk(db_session, admin, {"id": rows.secret, "value": "another-secret-value-for-tests"})
    seen["here"] = _answers(db_session, admin, c)

    assert resolver.source_of(c, "token") == "here"
    for source, answer in seen.items():
        assert SECRET not in answer and ENV_SECRET not in answer, source
        assert "another-secret-value-for-tests" not in answer, source


# --------------------------------------------------------------------------- who may (no database)

MEMBER = {role: SimpleNamespace(auth_type="clerk", user=SimpleNamespace(id=9, system_role="user"),
                                workspace_id=uuid.uuid4(), workspace_role=role)
          for role in ("editor", "viewer")}

ROUTES = {
    "list": lambda ctx: settings_api.list_system_settings(category="any", db=None, ctx=ctx),
    "by category": lambda ctx: settings_api.get_settings_by_category(db=None, ctx=ctx),
    "put": lambda ctx: settings_api.update_system_setting(
        setting_id=1, update_data=SystemSettingUpdate(value="x"), db=None, ctx=ctx),
    "post": lambda ctx: settings_api.create_system_setting(
        setting_data=SystemSettingCreate(category="any", key="k", value="x"), db=None, ctx=ctx),
    "bulk update": lambda ctx: _bulk(None, ctx, {"id": 1, "value": "x"}),
    "reset one row": lambda ctx: settings_api.reset_settings_to_defaults(
        category="any", key="k", db=None, ctx=ctx),
    "preview one row": lambda ctx: settings_api.preview_reset(category="any", key="k", db=None, ctx=ctx),
}


@pytest.mark.parametrize("role", sorted(MEMBER))
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_an_editor_or_a_viewer_reaches_none_of_these_routes(role, route):
    with pytest.raises(HTTPException) as refused:
        ROUTES[route](MEMBER[role])
    assert refused.value.status_code == 403
