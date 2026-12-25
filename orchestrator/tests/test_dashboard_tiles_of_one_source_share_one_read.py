"""Tiles of one dashboard that ask the same source are filled from one read of it.

Each tile keeps its own check and its own shape. Another period, or another filter of a module's records, is another
read, and nothing is kept for the next time the dashboard is opened, by the same person or another.

Real Postgres, in a transaction rolled back at the end; the board's route function is replaced by a fake that counts.
"""
from __future__ import annotations

import pytest

from api import activity
from config import config
from services.dashboards import view_reads
from services.module_host.records.audit import Writer
from services.module_host.records.declared import declared_for
from services.module_host.records.store import create_record
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as m
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

COLUMNS = [{"status": "inbox", "count": 1}, {"status": "done", "count": 3}]
TOTAL = {"kind": "value", "field": "/total_tasks"}
HOW_MANY_COLUMNS = {"kind": "count", "rows": "/columns"}
IN_COLUMNS = {"kind": "sum", "rows": "/columns", "field": "/count"}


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


def _board(shape, period="7d"):
    return {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": period}}, "shape": shape}


def _states(db, ctx, dashboard_id):
    answer = d.client_factory(db)(ctx).get(d.url(dashboard_id))
    assert answer.status_code == 200, answer.text
    (message,) = answer.json()["messages"]
    return message["createSurface"]["dataModel"]["feeds"]


def _figures(states):
    return {key: (state["status"], state["data"]) for key, state in states.items()}


def test_tiles_of_one_board_read_share_it_and_another_period_is_read_apart(db, ws, owner, monkeypatch):
    asked = []

    def board(**kw):
        asked.append(kw["period"])
        return {"total_tasks": 4 if kw["period"] == "7d" else 9, "columns": COLUMNS}

    monkeypatch.setattr(activity, "get_board_stats", board)
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {
        "total": _board(TOTAL), "columns": _board(HOW_MANY_COLUMNS), "in_columns": _board(IN_COLUMNS),
        "month": _board(TOTAL, "30d")}))

    states = _states(db, owner[0], dashboard_id)

    assert _figures(states) == {"total": ("ok", {"value": 4}), "columns": ("ok", {"value": 2}),
                                "in_columns": ("ok", {"value": 4}), "month": ("ok", {"value": 9})}
    assert sorted(asked) == ["30d", "7d"]

    _states(db, h.member(db, ws, "viewer")[0], dashboard_id)
    assert sorted(asked) == ["30d", "30d", "7d", "7d"]  # the next person's page is read for them


def test_a_read_that_fails_is_tried_once_and_each_of_its_tiles_says_so(db, ws, owner, monkeypatch):
    asked = []

    def broken(**kw):
        asked.append(kw["period"])
        raise RuntimeError("the board's table is not there")

    monkeypatch.setattr(activity, "get_board_stats", broken)
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {
        "total": _board(TOTAL), "columns": _board(HOW_MANY_COLUMNS)}))

    states = _states(db, owner[0], dashboard_id)

    assert [(state["status"], state["error"]) for state in states.values()] == [
        ("failed", view_reads.READ_FAILED)] * 2
    assert asked == ["7d"]


def test_tiles_of_one_modules_records_share_them_and_another_filter_is_read_apart(db, ws, owner, monkeypatch):
    on = m.module_on(db, ws)
    declared = declared_for(on.package)
    create_record(db, on.id, declared, declared.type("incident"), m.INCIDENT, Writer(workspace_id=ws, user_id=owner[1]))
    db.commit()
    source = {"kind": "module", "module": on.id, "type": "incident"}
    real_list, listed = view_reads.list_records, []

    def listing(*args, **kwargs):
        listed.append(args)
        return real_list(*args, **kwargs)

    monkeypatch.setattr(view_reads, "list_records", listing)
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {
        "counted": {"source": source, "shape": f.COUNT_RECORDS},
        "total": {"source": source, "shape": {"kind": "value", "field": "/total"}},
        "closed": {"source": {**source, "where": {"status": "closed"}}, "shape": f.COUNT_RECORDS}}))

    states = _states(db, owner[0], dashboard_id)

    assert _figures(states) == {"counted": ("ok", {"value": 1}), "total": ("ok", {"value": 1}),
                                "closed": ("ok", {"value": 0})}
    assert len(listed) == 2
