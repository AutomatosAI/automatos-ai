"""PRD-300 Wave 1 (US-110): what a reader gets, each feed's state read as the viewer.

* Core's named reads run through their route's own function, as the viewer: a viewer gets a member's read and
  ``not_yours`` (with no data) for a manager's KPI read, which a manager gets.
* A module feed reads the records as the viewer: a type the viewer may not read is ``not_yours``; a sensitive
  field the viewer may not see is not in the data; a manager sees it.
* One failing feed leaves the others ``ok``; every key the document declares has a state.
* A tool feed is ``pending`` until it has run, its source named by the app's and the action's display names, and
  ``stale`` once its last good data is older than three of its intervals.
* ``GET /api/dashboards/{id}`` answers ``messages``: one ``createSurface`` with a ``dataModel`` of the feeds' states,
  valid A2UI 1.0 by the A2UI library (``check_with_library``), the stored ``document`` beside it; none while nothing
  is shown. ``GET …/data`` answers one ``updateDataModel`` of ``/feeds``.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). The named reads' route functions
are replaced by fakes with known answers; nothing calls Composio.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from api import activity, deliverables, kpi_api
from config import config
from core.models.dashboards import Dashboard
from services.a2ui_pages.document import dashboard_surface_id
from services.a2ui_pages.library import check_with_library
from services.dashboards import view_reads
from services.dashboards.feed_states import feed_states
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.feeds.reads import NAMED_READS
from services.dashboards.shown import feeds_by_key, shown_document
from services.module_host.records.audit import Writer
from services.module_host.records.declared import declared_for
from services.module_host.records.store import create_record
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as m
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MOMENT = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
# PRD-300 W2 (US-201): a state says how long the last run took, when it ran and, in sentences, what it shows.
STATE_KEYS = ["status", "source", "fetched_at", "every", "error", "data", "took_ms", "tried_at", "describe"]
BOARD = {"source": {"kind": "automatos", "read": "board.stats"}, "shape": {"kind": "value", "field": "/total_tasks"}}
COST = {"source": {"kind": "automatos", "read": "cost.tracker"}, "shape": {"kind": "value", "field": "/total_cost"}}
WHO = {"kind": "table", "rows": "/records", "limit": 10,
       "columns": [{"key": "what", "field": "/data/summary"}, {"key": "who", "field": "/data/reporter"}]}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(activity, "get_board_stats", lambda **_kw: {"total_tasks": 4})
    monkeypatch.setattr(kpi_api, "get_cost_tracker", lambda **_kw: {"total_cost": 12.5})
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


@pytest.fixture
def viewer(db, ws):
    return h.member(db, ws, "viewer")


def _read(db, ctx, dashboard_id):
    answer = d.client_factory(db)(ctx).get(d.url(dashboard_id))
    assert answer.status_code == 200, answer.text
    return answer.json()


def _states(body):
    (message,) = body["messages"]
    return message["createSurface"]["dataModel"]["feeds"]


# --------------------------------------------------------------------------- core's numbers


def test_a_viewer_gets_a_members_read_and_not_yours_for_a_managers_read(db, ws, owner, viewer):
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {"board": BOARD, "cost": COST}))

    seen = _states(_read(db, viewer[0], dashboard_id))
    assert (seen["board"]["status"], seen["board"]["data"]) == ("ok", {"value": 4})
    assert seen["board"]["source"] == {"kind": "automatos", "read": "board.stats",
                                       "name": "Board: tasks by status, priority and type"}
    assert (seen["cost"]["status"], seen["cost"]["data"], seen["cost"]["error"]) == (
        "not_yours", None, view_reads.NOT_YOURS_READ)

    managed = _states(_read(db, owner[0], dashboard_id))
    assert (managed["cost"]["status"], managed["cost"]["data"]) == ("ok", {"value": 12.5})
    assert list(managed["board"]) == STATE_KEYS and managed["board"]["every"] is None


ROUTE_OF_READ = {
    "activity.stats": (activity, "get_activity_stats"), "board.stats": (activity, "get_board_stats"),
    "needs_you": (activity, "get_needs_you"), "schedule": (activity, "get_activity_schedule"),
    "agent_reports": (activity, "get_agent_reports"), "cost.tracker": (kpi_api, "get_cost_tracker"),
    "agent.performance": (kpi_api, "get_agent_performance"), "playbook.metrics": (kpi_api, "get_playbook_metrics"),
    "deliverables.recent": (deliverables, "list_deliverables"),
}
# PRD-300 W2: deliverables.recent answers new data built from the list route's answers, not the answer itself, so
# its fake is a list answer and its feed takes the figure from the read's own "total".
FAKE_ANSWERS = {"deliverables.recent": ({"success": True, "total": 7, "deliverables": []}, "/total")}
FIGURE_ANSWER = ({"figure": 7}, "/figure")


def test_the_reads_listed_here_are_every_named_read():
    assert sorted(ROUTE_OF_READ) == sorted(NAMED_READS)


@pytest.mark.parametrize("name", sorted(ROUTE_OF_READ))
def test_each_named_read_for_a_viewer_who_may_and_one_who_may_not(db, ws, owner, viewer, monkeypatch, name):
    module, function = ROUTE_OF_READ[name]
    fake, field = FAKE_ANSWERS.get(name, FIGURE_ANSWER)
    monkeypatch.setattr(module, function, lambda **_kw: fake)
    feed = {"source": {"kind": "automatos", "read": name}, "shape": {"kind": "value", "field": field}}
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {"figure": feed}))

    managed = _states(_read(db, owner[0], dashboard_id))["figure"]
    seen = _states(_read(db, viewer[0], dashboard_id))["figure"]

    assert (managed["status"], managed["data"]) == ("ok", {"value": 7})
    if NAMED_READS[name].managers_only:
        assert (seen["status"], seen["data"], seen["error"]) == ("not_yours", None, view_reads.NOT_YOURS_READ)
    else:
        assert (seen["status"], seen["data"]) == ("ok", {"value": 7})


def test_one_failing_feed_leaves_the_others_ok(db, ws, owner, monkeypatch):
    shop = r.shop(db, ws)
    feeds = {"board": BOARD, "cost": COST, "orders": r.orders_feed(*shop)}
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), feeds))

    def broken(**_kw):
        raise RuntimeError("the board's table is not there")

    monkeypatch.setattr(activity, "get_board_stats", broken)
    states = _states(_read(db, owner[0], dashboard_id))

    assert sorted(states) == ["board", "cost", "orders"]  # a stored document keeps no order of its feeds
    assert (states["board"]["status"], states["board"]["data"], states["board"]["error"]) == (
        "failed", None, view_reads.READ_FAILED)
    assert (states["cost"]["status"], states["cost"]["data"]) == ("ok", {"value": 12.5})
    assert states["orders"]["status"] == "pending"


# --------------------------------------------------------------------------- a module's records


@pytest.fixture
def module(db, ws, owner):
    on = m.module_on(db, ws, doc=m.with_note_keys("manage", "manage"))
    incident = declared_for(on.package).type("incident")
    create_record(db, on.id, declared_for(on.package), incident, m.INCIDENT, Writer(workspace_id=ws, user_id=owner[1]))
    db.commit()
    return on.id


def _records_feed(mid, type_name, shape):
    return {"source": {"kind": "module", "module": mid, "type": type_name}, "shape": shape}


def test_a_module_feed_reads_as_the_viewer_and_keeps_what_they_may_not_see_out(db, ws, owner, viewer, module):
    feeds = {"incidents": _records_feed(module, "incident", WHO),
             "notes": _records_feed(module, "note", f.COUNT_RECORDS)}
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), feeds))

    seen = _states(_read(db, viewer[0], dashboard_id))
    assert seen["incidents"]["status"] == "ok"
    assert seen["incidents"]["data"] == {"rows": [{"what": "The disk is full", "who": None}], "total": 1}
    assert seen["incidents"]["source"] == {"kind": "module", "module": module, "name": "incident"}
    assert (seen["notes"]["status"], seen["notes"]["data"], seen["notes"]["error"]) == (
        "not_yours", None, view_reads.NOT_YOURS_RECORDS)

    managed = _states(_read(db, owner[0], dashboard_id))
    assert managed["incidents"]["data"]["rows"] == [{"what": "The disk is full", "who": "Dana"}]
    assert (managed["notes"]["status"], managed["notes"]["data"]) == ("ok", {"value": 0})


def test_a_module_feeds_outline_shows_the_types_declared_fields_and_no_value(db, ws, owner, module):
    feed = checked_feed("incidents", _records_feed(module, "incident", f.COUNT_RECORDS))

    outcome = view_reads.module_outcome(db, r.caller_of(ws, owner[1]), feed, MOMENT, True)

    assert outcome.outline["total"] == "number" and outcome.outline["records"]["list"] == 1
    first = outcome.outline["records"]["first"]
    assert {"id", "data", "created_at", "updated_at"} <= set(first) and "…" not in first
    # Every key of the record's data is a field the type declares, so each is shown; no value is.
    assert set(m.INCIDENT) <= set(first["data"]) and "…" not in first["data"]
    assert "The disk is full" not in str(outcome.outline) and "Dana" not in str(outcome.outline)


# --------------------------------------------------------------------------- a tool feed


def test_a_tool_feed_is_pending_then_stale_after_three_intervals(db, ws, owner):
    app, action = r.shop(db, ws, label="Corner Shop")
    caller = r.caller_of(ws, owner[1])
    dashboard_id = r.dashboard_id_of(r.make(db, caller, {"orders": r.orders_feed(app, action, every=300)}))
    dashboard = db.get(Dashboard, uuid.UUID(dashboard_id))
    feeds = feeds_by_key(shown_document(db, ws, dashboard.id))

    pending = feed_states(db, owner[0], caller, dashboard, feeds, now=MOMENT)["orders"]
    assert (pending["status"], pending["data"], pending["every"]) == ("pending", None, 300)
    assert pending["source"] == {"kind": "tool", "app": "Corner Shop",
                                 "name": action.replace("_", " ").title()}

    row = r.rows(db, dashboard_id)["orders"]
    row.status, row.data, row.fetched_at = "ok", {"value": 3}, MOMENT - timedelta(seconds=899)
    db.commit()
    fresh = feed_states(db, owner[0], caller, dashboard, feeds, now=MOMENT)["orders"]
    assert (fresh["status"], fresh["data"]) == ("ok", {"value": 3})
    assert datetime.fromisoformat(fresh["fetched_at"]) == MOMENT - timedelta(seconds=899)

    row = r.rows(db, dashboard_id)["orders"]
    row.fetched_at = MOMENT - timedelta(seconds=901)
    db.commit()
    stale = feed_states(db, owner[0], caller, dashboard, feeds, now=MOMENT)["orders"]
    assert (stale["status"], stale["data"]) == ("stale", {"value": 3})


# --------------------------------------------------------------------------- the messages


def test_the_read_answers_one_valid_create_surface_with_its_data_model(db, ws, owner):
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {"board": BOARD}))

    body = _read(db, owner[0], dashboard_id)

    (message,) = body["messages"]
    assert set(message) == {"version", "createSurface"} and message["version"] == "1.0"
    create = message["createSurface"]
    assert create["surfaceId"] == dashboard_surface_id(dashboard_id)
    assert create["components"] == body["document"]["createSurface"]["components"]
    assert list(create["dataModel"]) == ["feeds"] and create["dataModel"]["feeds"]["board"]["data"] == {"value": 4}
    assert "dataModel" not in body["document"]["createSurface"]
    check_with_library(message)


def test_the_data_route_answers_one_update_of_the_feeds(db, ws, owner, viewer):
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {"board": BOARD, "cost": COST}))

    answer = d.client_factory(db)(viewer[0]).get(d.url(dashboard_id, "/data"))

    assert answer.status_code == 200, answer.text
    (message,) = answer.json()["messages"]
    assert message["version"] == "1.0" and list(message) == ["version", "updateDataModel"]
    update = message["updateDataModel"]
    assert (update["surfaceId"], update["path"]) == (dashboard_surface_id(dashboard_id), "/feeds")
    assert update["value"]["board"]["data"] == {"value": 4} and update["value"]["cost"]["status"] == "not_yours"


def test_the_data_route_answers_404_where_the_read_does(db, ws, owner, viewer):
    managers_only = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {"board": BOARD}, audience="managers"))

    answer = d.client_factory(db)(viewer[0]).get(d.url(managers_only, "/data"))

    assert answer.status_code == 404


def test_nothing_shown_yet_is_no_message(db, ws, owner, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    made = r.make(db, r.caller_of(ws, owner[1]), {"board": BOARD})
    assert made["waiting"] is not None

    body = _read(db, owner[0], r.dashboard_id_of(made))

    assert (body["messages"], body["document"]) == ([], None)
