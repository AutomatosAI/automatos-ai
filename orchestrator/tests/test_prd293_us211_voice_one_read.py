"""PRD-293 US-211: Settings → Voice in one read, ``GET /api/voice/live-status``.

* Everyone who may call it gets both switches: the install's (``platform_enabled``, one true or false) and
  the workspace's (``workspace_enabled``), so the workspace's row can be drawn locked while the install
  has Auto Live off.
* The operator (a system admin, or the install's API key: the callers the arm route admits) also gets
  ``install``, the "For the whole install" card: for each of the provider's secrets set or not set, when
  and by whom, never its value; the agent id's value; the install's switch with when and by whom.
* Anyone else gets ``install: null`` and nothing of the card: no ``armed``, no agent id, no value.

Through the real router (a FastAPI app with the request context and the session overridden); no
database, no Retell, no network.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.voice_retell as vr
from config import config
from core.models.system_settings import SystemSetting
from core.models.workspaces import Workspace
from modules.voice import live_billing, live_settings, voice_meter
from modules.voice.live_settings import RetellCredentials
from modules.voice.voice_meter import MeterReading
from services.rooms import roster

STATUS = "/api/voice/live-status"
WS = uuid.UUID("7b1f4d2e-3c5e-4f9a-8b2c-7e1ce0a00002")
API_KEY = "key_fixture_value"
SIGNING_KEY = "sig_fixture_value"
AGENT_ID = "agent_fixture_id"
SETTER_ID = 41
SETTER_NAME = "Install Operator"
SET_AT = datetime(2026, 12, 5, 9, 30, tzinfo=timezone.utc)


def _row(key, value, *, set_by=SETTER_ID, set_at=SET_AT):
    return NS(key=key, value=value, set_at=set_at, set_by=set_by)


ALL_SET = [
    _row(live_settings.KEY_LIVE_ENABLED, "true"),
    _row(live_settings.KEY_RETELL_API_KEY, API_KEY),
    _row(live_settings.KEY_RETELL_WEBHOOK_SECRET, SIGNING_KEY),
    _row(live_settings.KEY_RETELL_AGENT_ID, AGENT_ID),
]


@pytest.fixture(autouse=True)
def _gates(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(live_billing, "has_credits", lambda db, workspace_id: True)
    monkeypatch.setattr(live_billing, "under_month_cap", lambda db, workspace_id: True)
    monkeypatch.setattr(live_settings, "voice_live_enabled", lambda: True)
    monkeypatch.setattr(live_settings, "retell_credentials", lambda: RetellCredentials(API_KEY, SIGNING_KEY, AGENT_ID))
    monkeypatch.setattr(voice_meter, "monthly_meter", lambda db, workspace_id: MeterReading(0, 0, 10))
    monkeypatch.setattr(roster, "names_of", lambda db, user_ids, agent_ids: (
        {SETTER_ID: SETTER_NAME} if SETTER_ID in set(user_ids) else {}, {}))


def _db(rows) -> MagicMock:
    """Answers the workspace by ``first()`` and the install's voice rows by ``all()``; records what was asked."""
    workspace = NS(id=WS, plan="business", settings={"voice_live": {"enabled": True, "monthly_cap_minutes": 100}})
    db = MagicMock()
    db.asked = []

    def query(model):
        db.asked.append(model)
        q = MagicMock()
        q.filter.return_value.first.return_value = workspace if model is Workspace else None
        q.filter.return_value.all.return_value = list(rows) if model is SystemSetting else []
        return q

    db.query.side_effect = query
    return db


def _status(ctx, db) -> dict:
    app = FastAPI()
    app.include_router(vr.router)
    app.dependency_overrides[vr.get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[vr.get_db] = lambda: db
    response = TestClient(app).get(STATUS)
    assert response.status_code == 200, response.text
    return response.json()


def _person(system_role):
    return NS(workspace_id=WS, user=NS(id=7, system_role=system_role), auth_type="clerk")


def _no_value_leaves(body):
    text = str(body)
    assert API_KEY not in text and SIGNING_KEY not in text


# ── the operator ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ctx", [_person("admin"), _person("super_admin"), NS(workspace_id=WS, user=None,
                                                                               auth_type="api_key")])
def test_the_operator_gets_both_switches_and_the_install_card(ctx):
    body = _status(ctx, _db(ALL_SET))
    assert body["platform_enabled"] is True and body["workspace_enabled"] is True
    when_and_who = {"set_at": SET_AT.isoformat(), "set_by_name": SETTER_NAME}
    assert body["install"] == {
        "armed": True,
        "live_enabled": {"on": True, **when_and_who},
        "retell_api_key": {"is_set": True, **when_and_who},
        "retell_webhook_secret": {"is_set": True, **when_and_who},
        "retell_agent_id": {"value": AGENT_ID, "is_set": True, **when_and_who},
    }
    _no_value_leaves(body)


def test_a_secret_not_set_and_a_missing_row_read_not_set():
    rows = [_row(live_settings.KEY_LIVE_ENABLED, "true", set_by=None, set_at=None),
            _row(live_settings.KEY_RETELL_API_KEY, "", set_by=None, set_at=None)]
    install = _status(_person("super_admin"), _db(rows))["install"]
    nobody = {"set_at": None, "set_by_name": None}
    assert install["retell_api_key"] == {"is_set": False, **nobody}
    assert install["retell_webhook_secret"] == {"is_set": False, **nobody}
    assert install["retell_agent_id"] == {"value": None, "is_set": False, **nobody}
    assert install["live_enabled"] == {"on": True, **nobody}


# ── a person who is not the operator ──────────────────────────────────────────


def test_an_owner_who_is_not_the_operator_gets_both_switches_and_nothing_else():
    db = _db(ALL_SET)
    body = _status(_person("user"), db)
    assert body["platform_enabled"] is True and body["workspace_enabled"] is True
    assert body["install"] is None and body["viewer_is_admin"] is False
    assert "armed" not in body
    assert AGENT_ID not in str(body) and SETTER_NAME not in str(body)
    _no_value_leaves(body)
    assert SystemSetting not in db.asked  # the install's rows are not even read


# ── the install off ───────────────────────────────────────────────────────────


def test_with_the_install_off_everyone_reads_it_off(monkeypatch):
    monkeypatch.setattr(live_settings, "voice_live_enabled", lambda: False)
    member = _status(_person("user"), _db(ALL_SET))
    assert member["platform_enabled"] is False and member["workspace_enabled"] is True
    assert member["available"] is False and member["reason"] == "voice_live_platform_off"
    operator = _status(_person("super_admin"), _db(ALL_SET))
    assert operator["platform_enabled"] is False
    assert operator["install"]["live_enabled"]["on"] is False
