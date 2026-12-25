"""``GET /api/settings/attention`` holds no database connection while it waits for a check of what Auto depends
on, renews a check that is about to lapse after it has answered, and a saved setting drops the held check."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from fastapi import BackgroundTasks
from sqlalchemy import text
from sqlalchemy.orm import Session

from api import settings_overview as overview
from api import workspaces as workspaces_api
from config import config
from core.auth.dependencies import RequestContext, UserContext
from services.readiness import service

WS, OTHER_WS = uuid.uuid4(), uuid.uuid4()
FRESH, PAST_HALF = 0.0, 0.6  # shares of the check window


def _checked(share_of_window=FRESH):
    age = timedelta(seconds=service.check_window() * share_of_window)
    return service.Checked(datetime.now(timezone.utc) - age, ())


@pytest.fixture(autouse=True)
def nothing_held(monkeypatch):
    monkeypatch.setattr(service, "held", service.HeldChecks(service.check_window()))


@pytest.fixture
def checks(monkeypatch):
    """Each check that ran, by workspace."""
    ran = []
    monkeypatch.setattr(service, "check", lambda workspace_id: ran.append(workspace_id) or _checked())
    return ran


# ── the request ──────────────────────────────────────────────────────────────


@pytest.fixture
def ask(monkeypatch, test_engine):
    """Read the attention as this install's operator, on a session whose sign-in already read something."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ctx = RequestContext(workspace_id=WS, auth_type="anonymous",
                         user=UserContext(email="operator@example.test", system_role="super_admin"))

    def _ask(db):
        db.execute(text("SELECT 1"))
        background = BackgroundTasks()
        overview.get_attention(background, None, ctx, db)
        return background.tasks

    with Session(bind=test_engine) as db:
        yield NS(db=db, read=lambda: _ask(db))


def test_no_connection_is_held_while_a_check_runs(ask, monkeypatch):
    held_one = []
    monkeypatch.setattr(service, "check", lambda _ws: held_one.append(ask.db.in_transaction()) or _checked())

    assert ask.read() == []  # a check that has just run needs no other

    assert held_one == [False]


def test_a_check_past_half_its_window_is_renewed_after_the_answer(ask, checks):
    service.held.put(WS, _checked(PAST_HALF))

    (task,) = ask.read()

    assert checks == [], "the answer came from the held check"
    assert not ask.db.in_transaction(), "the session outlives the answer until the renewal is done"
    task.func(*task.args, **task.kwargs)
    assert checks == [WS] and not service.renewal_due(WS)


# ── the held check ───────────────────────────────────────────────────────────


def test_a_renewal_is_due_only_for_a_held_check_past_half_its_window():
    assert not service.renewal_due(WS)
    service.held.put(WS, _checked(FRESH))
    assert not service.renewal_due(WS)
    service.held.put(WS, _checked(PAST_HALF))
    assert service.renewal_due(WS)


def test_two_renewals_make_one_check_and_none_while_a_check_runs(checks):
    service.held.put(WS, _checked(PAST_HALF))
    with service.held.checking(WS):
        service.renew(WS)
    assert checks == []

    service.renew(WS)
    service.renew(WS)
    assert checks == [WS]


def test_forgetting_drops_one_workspaces_check_or_all():
    for workspace_id in (WS, OTHER_WS):
        service.held.put(workspace_id, _checked())

    service.forget(WS)
    assert service.held.get(WS) is None and service.held.get(OTHER_WS) is not None
    service.forget()
    assert service.held.get(OTHER_WS) is None


def test_a_check_begun_before_a_save_is_not_held_after_it(monkeypatch):
    def saved_meanwhile(workspace_id):
        service.forget(workspace_id)
        return _checked()

    monkeypatch.setattr(service, "check", saved_meanwhile)

    assert service.held_or_checked(WS) is not None
    assert service.held.get(WS) is None


# ── a save ───────────────────────────────────────────────────────────────────


SAVES = {
    "integrations": lambda ctx, db: workspaces_api.save_integrations(
        payload={"telegram_bot_token": ""}, ctx=ctx, db=db),
    "own-key-switches": lambda ctx, db: workspaces_api.save_byok_preferences(
        payload={"byok_overrides": {"openai": False}}, ctx=ctx, db=db),
    "auto": lambda ctx, db: workspaces_api.save_orchestrator_settings(
        payload={"proactive_level": "notify"}, ctx=ctx, db=db),
    "auto-reset": lambda ctx, db: workspaces_api.reset_orchestrator_setting(
        body=NS(path="preferred_channel"), ctx=ctx, db=db),
}


@pytest.mark.parametrize("save", SAVES.values(), ids=SAVES)
def test_a_saved_setting_drops_the_held_check_once_it_is_committed(monkeypatch, save):
    held_at_commit = []
    db = NS(query=lambda _model: NS(get=lambda _id: NS(id=WS, settings={})),
            commit=lambda: held_at_commit.append(service.held.get(WS) is not None))
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda instance, key: None)
    auto = NS(id=1, model_config={}, configuration={}, custom_persona_prompt=None, use_custom_persona=False)
    monkeypatch.setattr(workspaces_api, "_get_or_seed_auto_agent", lambda _db, _ws: auto)
    monkeypatch.setattr(workspaces_api, "reset_auto_row", lambda _auto, _path: None)
    monkeypatch.setattr(workspaces_api, "apply_saved_heartbeat", lambda _ws, _settings: None)
    monkeypatch.setattr(workspaces_api, "get_orchestrator_settings", lambda ctx, db: {})
    monkeypatch.setattr(workspaces_api, "_saved_auto", lambda _db, _ws: {})
    for workspace_id in (WS, OTHER_WS):
        service.held.put(workspace_id, _checked())

    save(NS(workspace_id=WS), db)

    assert held_at_commit == [True]
    assert service.held.get(WS) is None and service.held.get(OTHER_WS) is not None
