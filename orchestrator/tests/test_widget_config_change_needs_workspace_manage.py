"""Auto changes the widget config only for a person who holds ``workspace:manage``.

REST asks ``workspace:manage`` (an owner or admin) to change a Site's widget
settings. ``platform_update_widget_config`` asks the same of the person driving
the turn: the executor tells the handler who that is (``_driving_user_id``),
never the model. A run no person drives (an agent's own run) changes it as
before, and on the single-operator install the operator owns its workspace.
"""
from __future__ import annotations

import asyncio
import dataclasses
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from core import editions

ACTION = "platform_update_widget_config"
CHANGE = {"key": "cart_idle", "config": {"enabled": True, "idle_seconds": 30}}


def _user(db, name):
    return db.execute(text("INSERT INTO users (email, username) VALUES (:e, :u) RETURNING id"),
                      {"e": f"{name}-{uuid4().hex[:8]}@widgets.test", "u": f"{name}-{uuid4().hex[:8]}"}).scalar()


def _member(db, ws, user, role):
    db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:ws AS uuid), :user, :role, TRUE)"),
               {"ws": str(ws), "user": user, "role": role})


@pytest.fixture
def team(db_session, seed_workspace, test_engine):
    """A workspace with an owner, an admin and an editor; rolled back with ``db_session``."""
    from core.models.sites import Site

    # The change is written where the widget is served from, so the Site lookup runs first. A test database
    # built before the table gets it here, before this test's transaction writes anything.
    Site.__table__.create(test_engine, checkfirst=True)
    db = db_session
    ws = UUID(seed_workspace())
    people = {role: _user(db, role) for role in ("owner", "admin", "editor")}
    for role, user in people.items():
        _member(db, ws, user, role)
    return NS(db=db, ws=ws, **people)


def _install(monkeypatch, *, shared):
    """An install several people share (hosted, organisation), or the single-operator one (local)."""
    edition = dataclasses.replace(editions.current(), multi_person=shared)
    monkeypatch.setattr(editions, "current", lambda: edition)


def _shared_install(monkeypatch):
    _install(monkeypatch, shared=True)


def _update(team, **driver):
    from modules.tools.discovery.handlers_widgets import update_widget_config

    return asyncio.run(update_widget_config(team.db, team.ws, {**CHANGE, **driver}))


def _stored(team):
    return team.db.execute(text("SELECT settings FROM workspaces WHERE id = CAST(:ws AS uuid)"),
                           {"ws": str(team.ws)}).scalar()


def test_an_editor_driving_the_turn_is_refused_and_nothing_is_stored(team, monkeypatch):
    _shared_install(monkeypatch)
    reply = _update(team, _driving_user_id=team.editor)
    assert reply["success"] is False and reply["permission_denied"] is True
    assert reply["required_permission"] == "workspace:manage"
    assert "cart_idle" not in (_stored(team) or {})


@pytest.mark.parametrize("who", ["owner", "admin"])
def test_an_owner_or_admin_driving_the_turn_changes_it(team, monkeypatch, who):
    _shared_install(monkeypatch)
    reply = _update(team, _driving_user_id=getattr(team, who))
    assert reply["success"] is True
    assert _stored(team)["cart_idle"] == CHANGE["config"]


def test_a_run_no_person_drives_changes_it_as_before(team, monkeypatch):
    _shared_install(monkeypatch)
    assert _update(team)["success"] is True


def test_the_single_operator_changes_it(team, monkeypatch):
    _install(monkeypatch, shared=False)
    assert _update(team, _driving_user_id=team.editor)["success"] is True


def test_the_executor_tells_the_handler_who_drives_the_turn():
    from modules.tools.discovery.platform_executor import _DRIVER_AWARE_ACTIONS

    assert ACTION in _DRIVER_AWARE_ACTIONS


def test_through_the_executor_an_editors_change_is_refused(team, monkeypatch):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    _shared_install(monkeypatch)
    executor = PlatformActionExecutor(team.db, team.ws)
    executor._full_autonomy = lambda: False
    with patch("core.security.rate_limiter.check_rate_limit", new=AsyncMock(return_value=None)):
        reply = asyncio.run(executor.execute(ACTION, dict(CHANGE), {"driving_user_id": str(team.editor)}))
    assert reply["success"] is False and reply.get("required_permission") == "workspace:manage"
    assert "cart_idle" not in (_stored(team) or {})
