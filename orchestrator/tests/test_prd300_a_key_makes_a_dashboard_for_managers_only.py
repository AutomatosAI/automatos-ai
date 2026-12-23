"""PRD-300 §5.4 (23 Dec 2026): a server key makes a dashboard for the workspace's managers only.

Showing a dashboard to the whole workspace is never a server key's (``widening.KEY_MAY_NOT_WIDEN``). That holds when
the key makes the dashboard as well: ``POST /api/dashboards`` with the audience ``workspace`` is refused with 403 and
makes nothing; a person who manages the workspace still makes one for everyone.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import pytest

from config import config
from core.models.dashboards import Dashboard
from services.dashboards.widening import KEY_MAY_NOT_WIDEN
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f

KEY_SCOPES = ("dashboards:read", "dashboards:write")


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "true")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _body(audience):
    return {"title": d.TITLE, "document": d.document(), "audience": audience}


def test_a_keys_dashboard_for_the_whole_workspace_is_refused(db, ws):
    key = d.client_factory(db)(d.key_made_by(db, ws, h.person(db)[0]), KEY_SCOPES)

    refused = key.post(d.url(), json=_body("workspace"))

    assert (refused.status_code, refused.json()["detail"]) == (403, KEY_MAY_NOT_WIDEN)
    assert db.query(Dashboard).filter(Dashboard.workspace_id == ws).count() == 0
    assert key.post(d.url(), json=_body("managers")).status_code == 201


def test_a_manager_still_makes_a_dashboard_for_the_whole_workspace(db, ws):
    owner = d.client_factory(db)(h.member(db, ws, "owner")[0])

    made = owner.post(d.url(), json=_body("workspace"))

    assert made.status_code == 201, made.text
    assert made.json()["dashboard"]["audience"] == "workspace"
