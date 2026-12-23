"""PRD-300 (12 Dec 2026): Auto's read of a dashboard whose change waits unsaved, on the database, with the real checks.

* An owner's read answers the waiting document as the draft's checks give it (core's surface id for that
  dashboard), marked unsaved; the saved version is unchanged and nothing is stored.
* A waiting document the checks refuse (a component the catalogue does not list) answers the saved version, marked
  not unsaved, with the sentence that the waiting change could not be read.
* A viewer who may open the dashboard but not change it reads the saved version, with that sentence.
* A waiting change for another workspace's dashboard never reaches that row: the read is refused as any read of a
  dashboard the person may not open is.

No network, no model.
"""
from __future__ import annotations

import asyncio

import pytest

from config import config
from core.models.module_host import PageDocument
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.discovery.dashboard_held_read import (
    ABOUT_UNSAVED_KEY, HELD_NOT_READ, HELD_PARAM, UNSAVED_KEY, UNSAVED_SAYS,
)
from services.a2ui_pages.document import dashboard_surface_id
from services.dashboards.access import NO_DASHBOARD
from services.dashboards.held import HeldDashboard
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

WAITING_HEADING = "Shop this week, by the hour"


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


def _read(db, ws, pk, dashboard_id, held):
    """platform_read_dashboard for the person ``pk``, as the executor hands it the turn's waiting change."""
    params = {"dashboard_id": dashboard_id, "_driving_user_id": pk, HELD_PARAM: held}
    return asyncio.run(handlers.read_dashboard_tool(db, ws, params))


def _versions(db, dashboard_id):
    return db.query(PageDocument).filter(PageDocument.owner_id == str(dashboard_id)).count()


def test_the_owner_reads_the_waiting_change_checked_and_marked_unsaved(db, ws, owner):
    made = r.make(db, r.caller_of(ws, owner[1]), {})
    dashboard_id = r.dashboard_id_of(made)
    versions = _versions(db, dashboard_id)
    waiting = d.document(heading=WAITING_HEADING)

    answer = _read(db, ws, owner[1], dashboard_id, HeldDashboard(id=dashboard_id, document=waiting))

    assert answer["success"] is True and answer[UNSAVED_KEY] is True and answer[ABOUT_UNSAVED_KEY] == UNSAVED_SAYS
    surface = answer["document_data"]["createSurface"]
    assert surface["surfaceId"] == dashboard_surface_id(dashboard_id)       # as the draft's checks set it
    assert WAITING_HEADING in [item.get("text") for item in surface["components"]]
    assert _versions(db, dashboard_id) == versions                          # nothing stored
    plain = asyncio.run(handlers.read_dashboard_tool(db, ws, {"dashboard_id": dashboard_id,
                                                              "_driving_user_id": owner[1]}))
    assert plain["document_data"] == made["document"] and UNSAVED_KEY not in plain


def test_a_waiting_change_the_checks_refuse_reads_as_the_saved_version(db, ws, owner):
    made = r.make(db, r.caller_of(ws, owner[1]), {})
    dashboard_id = r.dashboard_id_of(made)
    waiting = d.document()
    waiting["createSurface"]["components"][-1]["component"] = "Pie"

    answer = _read(db, ws, owner[1], dashboard_id, HeldDashboard(id=dashboard_id, document=waiting))

    assert answer["success"] is True and answer["document_data"] == made["document"]
    assert answer[UNSAVED_KEY] is False and answer[ABOUT_UNSAVED_KEY] == HELD_NOT_READ


def test_a_viewer_who_may_not_change_it_reads_the_saved_version(db, ws, owner):
    made = r.make(db, r.caller_of(ws, owner[1]), {}, audience="workspace")
    dashboard_id = r.dashboard_id_of(made)
    viewer = h.member(db, ws, "viewer")

    answer = _read(db, ws, viewer[1], dashboard_id,
                   HeldDashboard(id=dashboard_id, document=d.document(heading=WAITING_HEADING)))

    assert answer["success"] is True and answer["document_data"] == made["document"]
    assert answer[UNSAVED_KEY] is False and answer[ABOUT_UNSAVED_KEY] == HELD_NOT_READ


def test_a_waiting_change_for_another_workspaces_dashboard_never_reaches_its_row(db, ws, owner):
    other_ws = h.workspace(db)
    other_owner = h.member(db, other_ws, "owner")
    theirs = r.make(db, r.caller_of(other_ws, other_owner[1]), {})
    their_id = r.dashboard_id_of(theirs)

    answer = _read(db, ws, owner[1], their_id,
                   HeldDashboard(id=their_id, document=d.document(heading=WAITING_HEADING)))

    assert answer == {"success": False, "error": NO_DASHBOARD}
