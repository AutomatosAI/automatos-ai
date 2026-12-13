"""PRD-300 (13 Dec 2026): ``platform_change_dashboard`` against Postgres, with the real saved read and draft checks.

* An owner's change to a saved dashboard is handed over as a draft, changed, and stores nothing: no dashboard,
  version, feed row or audit row.
* A change that does not apply to the tile is refused with a sentence.
* A viewer is refused, and another workspace's dashboard is not found.
"""
from __future__ import annotations

import asyncio

import pytest

from config import config
from modules.tools.discovery import handlers_dashboards as handlers
from services.dashboards.access import NO_DASHBOARD, NOT_A_MANAGER
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_w2_server as s

TILE_ID, TILE_LABEL = "tile_fixed", "Fixed"


def _run(coro):
    return asyncio.run(coro)


def _parts(document):
    return {part["id"]: part for part in document["createSurface"]["components"]}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _made(db, ws):
    """A saved dashboard of ``ws`` (a heading and the literal figure "Fixed"), and its owner's users.id."""
    ctx, owner = h.member(db, ws, "owner")
    return d.make_one(d.client_factory(db)(ctx))["dashboard"]["id"], owner


def _change(db, ws, user, dashboard_id, **params):
    return _run(handlers.change_dashboard_tool(db, ws, {"dashboard_id": dashboard_id, "_driving_user_id": user,
                                                        **params}))


def test_an_owners_change_is_handed_over_and_stores_nothing(db, ws):
    made, owner = _made(db, ws)
    before, audited = s.stored_counts(db, ws), d.audit_rows(db, ws)

    answer = _change(db, ws, owner, made, tile=TILE_LABEL.lower(), label="Fixed figure", width="half")

    assert answer["success"] is True, answer
    handed = answer["frontend_data"]["dashboard_draft"]
    assert handed["dashboard_id"] == made and handed["title"] == d.TITLE
    assert _parts(handed["document"])[TILE_ID]["label"] == "Fixed figure"
    assert _parts(handed["document"])[TILE_ID]["width"] == "half"
    assert s.stored_counts(db, ws) == before and d.audit_rows(db, ws) == audited


def test_a_change_that_does_not_apply_to_the_tile_is_refused(db, ws):
    made, owner = _made(db, ws)

    answer = _change(db, ws, owner, made, tile=TILE_ID, kind="line")

    assert answer["success"] is False and "is a Stat" in answer["error"] and "Only a chart has a kind." in answer[
        "error"]


def test_a_viewer_is_refused(db, ws):
    made, _owner = _made(db, ws)
    _ctx, viewer = h.member(db, ws, "viewer")

    assert _change(db, ws, viewer, made, tile=TILE_ID, label="Mine") == {"success": False, "error": NOT_A_MANAGER}


def test_another_workspaces_dashboard_is_not_found(db, ws):
    other = h.workspace(db)
    theirs, _their_owner = _made(db, other)
    _ctx, owner = h.member(db, ws, "owner")
    before = s.stored_counts(db, ws)

    answer = _change(db, ws, owner, theirs, tile=TILE_ID, label="Mine")

    assert answer == {"success": False, "error": NO_DASHBOARD}
    assert s.stored_counts(db, ws) == before
