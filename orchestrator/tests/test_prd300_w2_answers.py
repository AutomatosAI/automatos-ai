"""PRD-300 Wave 2 (US-201): the answers that gain a field, on the local edition (changes need no approval).

* The record names who made and who last changed the dashboard (``created_by_name``, ``updated_by_name``): the
  person's display name, never an id; a name of nobody is None.
* The list and a read answer ``can_approve``: false where changes need no approval.
* The history names who saved each version (``saved_by_name``) and says which can be gone back to
  (``can_restore``: a replaced one).
* ``POST /api/dashboards`` takes ``made_by_auto``.
* A tool feed's state says how long its last run took (``took_ms``) and when it ran (``tried_at``), and every
  state says what the feed asks for and shows (``describe``). A read and ``/data`` answer ``refreshed_at``: the
  latest ``fetched_at`` of the tool feeds, or None.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). Nothing calls Composio.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from api import activity
from config import config
from services.dashboards.names import name_in, people_names
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r
from tests import helpers_prd300_w2_server as s

BOARD = {"board": d.board_feed()}
# Moments just before the run, never a date written here: the read uses the clock, and a fetch reads as stale once
# it is older than three of its feed's intervals, so a written date turns the state "stale" a few hours after it.
FETCHED = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(minutes=2)
TRIED = FETCHED + timedelta(minutes=1)
TOOK_MS = 40


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(activity, "get_board_stats", lambda **_kw: {"total_tasks": 4})
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def client_for(db):
    return d.client_factory(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def admin(db, ws):
    return h.member(db, ws, "admin")


# --------------------------------------------------------------------------- names


def test_the_record_names_who_made_it_and_who_changed_it_last(db, ws, owner, admin, client_for):
    dashboard_id = d.make_one(client_for(owner[0]))["dashboard"]["id"]
    assert client_for(admin[0]).patch(d.url(dashboard_id), json={"title": "Renamed"}).status_code == 200

    record = client_for(owner[0]).get(d.url(dashboard_id)).json()["dashboard"]

    assert (record["created_by_name"], record["updated_by_name"]) == (
        s.username_of(db, owner[1]), s.username_of(db, admin[1]))
    assert "created_by" not in record and "updated_by" not in record


def test_the_list_names_them_too_and_nobody_may_approve_here(db, ws, owner, client_for):
    d.make_one(client_for(owner[0]))

    (item,) = client_for(owner[0]).get(d.DASHBOARDS).json()["dashboards"]

    assert (item["created_by_name"], item["updated_by_name"]) == (s.username_of(db, owner[1]),) * 2
    assert (item["waiting"], item["can_approve"]) == (False, False)


def test_a_read_says_nobody_may_approve_where_changes_need_no_approval(owner, client_for):
    manager = client_for(owner[0])
    dashboard_id = d.make_one(manager)["dashboard"]["id"]

    read = manager.get(d.url(dashboard_id)).json()

    assert (read["needs_approval"], read["can_approve"], read["waiting"]) == (False, False, None)


def test_a_name_of_nobody_or_of_no_such_person_is_none(db, ws, owner):
    names = people_names(db, ws, [owner[1], None, 2_000_000_000])

    assert names == {owner[1]: s.username_of(db, owner[1]), 2_000_000_000: None}
    assert (name_in(names, None), name_in(names, 2_000_000_000)) == (None, None)
    assert people_names(db, ws, [None]) == {}


def test_the_history_names_who_saved_each_version_and_which_can_be_gone_back_to(db, ws, owner, admin, client_for):
    dashboard_id = d.make_one(client_for(owner[0]))["dashboard"]["id"]
    saved = client_for(admin[0]).put(d.url(dashboard_id, "/version"), json={"document": d.document(heading="Two")})
    assert saved.status_code == 200, saved.text

    listed = client_for(owner[0]).get(d.url(dashboard_id, "/versions")).json()["versions"]

    assert [set(item) for item in listed] == [{"version", "status", "note", "created_at", "by_you", "saved_by_name",
                                               "can_restore"}] * 2
    assert [(item["status"], item["saved_by_name"], item["can_restore"]) for item in listed] == [
        ("shown", s.username_of(db, admin[1]), False), ("replaced", s.username_of(db, owner[1]), True)]


# --------------------------------------------------------------------------- made_by_auto


@pytest.mark.parametrize("body,marked", [({"made_by_auto": True}, True), ({"made_by_auto": False}, False),
                                         ({}, False)])
def test_a_new_dashboard_says_whether_auto_made_it(db, ws, owner, client_for, body, marked):
    made = d.make_one(client_for(owner[0]), **body)

    assert made["dashboard"]["made_by_auto"] is marked
    assert d.audit_rows(db, ws)[-1][3]["made_by_auto"] is marked


# --------------------------------------------------------------------------- feed states and refreshed_at


def _ran(db, dashboard_id):
    row = r.rows(db, dashboard_id)["orders"]
    row.status, row.data, row.fetched_at = "ok", {"value": 3}, FETCHED
    row.duration_ms, row.tried_at = TOOK_MS, TRIED
    db.commit()


def _feeds_of(body):
    (message,) = body["messages"]
    return message["createSurface"]["dataModel"]["feeds"]


def test_a_tool_feeds_state_says_its_last_run_and_the_read_its_latest_fetch(db, ws, owner, client_for):
    app, action = r.shop(db, ws)
    feeds = {"orders": r.orders_feed(app, action), **BOARD}
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), feeds))
    manager = client_for(owner[0])

    before = manager.get(d.url(dashboard_id)).json()
    assert before["refreshed_at"] is None
    pending = _feeds_of(before)["orders"]
    assert (pending["status"], pending["took_ms"], pending["tried_at"]) == ("pending", None, None)

    _ran(db, dashboard_id)
    read = manager.get(d.url(dashboard_id)).json()
    states = _feeds_of(read)

    assert datetime.fromisoformat(read["refreshed_at"]) == FETCHED
    orders = states["orders"]
    assert (orders["status"], orders["took_ms"], datetime.fromisoformat(orders["tried_at"])) == ("ok", TOOK_MS, TRIED)
    assert orders["describe"] == {"asks": [], "shows": "How many orders."}
    assert states["board"]["describe"] == {"asks": ["period is the last 7 days."], "shows": "The value of total_tasks."}
    assert (states["board"]["took_ms"], states["board"]["tried_at"]) == (None, None)

    data = manager.get(d.url(dashboard_id, "/data")).json()
    assert set(data) == {"messages", "refreshed_at"}
    assert datetime.fromisoformat(data["refreshed_at"]) == FETCHED


def test_a_dashboard_with_no_tool_feed_was_never_refreshed(db, ws, owner, client_for):
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), BOARD))
    manager = client_for(owner[0])

    assert manager.get(d.url(dashboard_id)).json()["refreshed_at"] is None
    assert manager.get(d.url(dashboard_id, "/data")).json()["refreshed_at"] is None
