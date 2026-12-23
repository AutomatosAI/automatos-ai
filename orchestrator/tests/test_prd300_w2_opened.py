"""PRD-300 Wave 2 (US-205, US-201): the "opened" row, and a refresh that says when to ask again.

* ``GET /api/dashboards/{id}`` writes one "opened" row for the person, at most one for each person, dashboard and
  UTC day: a second read the same day writes none, another person's read writes theirs, and yesterday's row does
  not count for today. A read while another read of the same person still holds its lock writes none, and the
  day is the UTC day whatever the database session's time zone. ``GET …/data`` never writes one. A read whose row cannot be written still answers.
* "Already written today" is one query, bound by the workspace, the time, the action, the dashboard and the
  person (``ix_audit_logs_workspace_created`` serves the workspace and the time).
* A refresh answers ``next_tick_seconds``; a second one inside the minute is 429 with ``Retry-After`` and the
  seconds in its sentence (``live.seconds_left``).

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import event, text
from sqlalchemy.exc import SQLAlchemyError

from config import config
from core.models.dashboards import Dashboard
from services.dashboards import audit, live, locks, opened
from services.module_host.module_pages import PageCaller
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_w2_server as s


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
def client_for(db):
    return d.client_factory(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def dashboard_id(owner, client_for):
    return d.make_one(client_for(owner[0]), audience="workspace")["dashboard"]["id"]


def test_a_read_writes_one_opened_row_a_day_for_each_person(db, ws, owner, client_for, dashboard_id):
    manager = client_for(owner[0])
    viewer_ctx, viewer_pk = h.member(db, ws, "viewer")

    assert manager.get(d.url(dashboard_id)).status_code == 200
    assert manager.get(d.url(dashboard_id)).status_code == 200
    assert client_for(viewer_ctx).get(d.url(dashboard_id)).status_code == 200

    assert s.opened_rows(db, ws) == [(dashboard_id, owner[1]), (dashboard_id, viewer_pk)]
    (row,) = [row for row in d.audit_rows(db, ws) if row[0] == audit.DASHBOARD_OPENED][:1]
    assert (row[2], row[3]) == (d.TITLE, {})


def test_each_dashboard_has_its_own_row(db, ws, owner, client_for, dashboard_id):
    manager = client_for(owner[0])
    other = d.make_one(manager, title="Another")["dashboard"]["id"]

    manager.get(d.url(dashboard_id))
    manager.get(d.url(other))

    assert s.opened_rows(db, ws) == [(dashboard_id, owner[1]), (other, owner[1])]


def test_yesterdays_row_does_not_count_for_today(db, ws, owner, client_for, dashboard_id):
    db.execute(text("INSERT INTO audit_logs (workspace_id, user_id, actor_type, action, resource_type, resource_id, "
                    "resource_name, details, created_at) VALUES (CAST(:ws AS uuid), :user, 'user', :action, "
                    "'dashboard', :id, 'Old', '{}', timezone('UTC', now()) - interval '1 day')"),
               {"ws": str(ws), "user": owner[1], "action": audit.DASHBOARD_OPENED, "id": dashboard_id})
    db.commit()

    client_for(owner[0]).get(d.url(dashboard_id))

    assert s.opened_rows(db, ws) == [(dashboard_id, owner[1])] * 2


def test_a_read_while_the_same_persons_other_read_is_open_writes_no_second_row(db, ws, owner, dashboard_id,
                                                                              test_engine):
    dashboard = db.get(Dashboard, uuid.UUID(dashboard_id))
    caller = PageCaller(workspace_id=ws, user_id=owner[1], role="owner")
    other = test_engine.connect()
    held = other.begin()
    try:
        other.execute(text("SELECT pg_advisory_xact_lock(:namespace, hashtext(:key))"),
                      {"namespace": locks.OPENED_LOCK_NAMESPACE, "key": opened.opened_key(dashboard, owner[1])})
        opened.note_opened(db, caller, dashboard)
        assert s.opened_rows(db, ws) == []
    finally:
        held.rollback()
        other.close()

    opened.note_opened(db, caller, dashboard)
    assert s.opened_rows(db, ws) == [(dashboard_id, owner[1])]


def test_today_is_the_utc_day_whatever_the_sessions_time_zone(db, ws, owner, dashboard_id):
    db.execute(text("SET LOCAL TIME ZONE 'Etc/GMT+12'"))
    db.execute(text("INSERT INTO audit_logs (workspace_id, user_id, actor_type, action, resource_type, resource_id, "
                    "resource_name, details, created_at) VALUES (CAST(:ws AS uuid), :user, 'user', :action, "
                    "'dashboard', :id, 'Midnight', '{}', "
                    "date_trunc('day', timezone('UTC', now())) AT TIME ZONE 'UTC')"),
               {"ws": str(ws), "user": owner[1], "action": audit.DASHBOARD_OPENED, "id": dashboard_id})
    dashboard = db.get(Dashboard, uuid.UUID(dashboard_id))
    caller = PageCaller(workspace_id=ws, user_id=owner[1], role="owner")

    assert audit.opened_today(db, caller, dashboard) is True


def test_the_data_read_writes_no_opened_row(db, ws, owner, client_for, dashboard_id):
    answer = client_for(owner[0]).get(d.url(dashboard_id, "/data"))

    assert answer.status_code == 200, answer.text
    assert s.opened_rows(db, ws) == []


def test_a_read_whose_row_cannot_be_written_still_answers(db, ws, owner, client_for, dashboard_id, monkeypatch):
    def broken(*_args):
        raise SQLAlchemyError("the audit table is not there")

    monkeypatch.setattr(opened, "opened_today", broken)

    answer = client_for(owner[0]).get(d.url(dashboard_id))

    assert answer.status_code == 200, answer.text
    assert answer.json()["dashboard"]["id"] == dashboard_id
    assert s.opened_rows(db, ws) == []


def test_a_read_that_is_refused_writes_no_row(db, ws, client_for, dashboard_id):
    stranger_ws = h.workspace(db)
    stranger = client_for(h.member(db, stranger_ws, "owner")[0])

    assert stranger.get(d.url(dashboard_id)).status_code == 404
    assert s.opened_rows(db, ws) == [] and s.opened_rows(db, stranger_ws) == []


def test_already_written_today_is_one_query_bound_by_dashboard_and_person(db, ws, owner, dashboard_id):
    dashboard = db.get(Dashboard, uuid.UUID(dashboard_id))
    caller = PageCaller(workspace_id=ws, user_id=owner[1], role="owner")
    connection = db.connection()
    statements = []

    def seen(_conn, _cursor, statement, _params, _context, _many):
        statements.append(statement)

    event.listen(connection, "before_cursor_execute", seen)
    try:
        assert audit.opened_today(db, caller, dashboard) is False
    finally:
        event.remove(connection, "before_cursor_execute", seen)

    (statement,) = statements
    for part in ("audit_logs.workspace_id", "audit_logs.created_at >=", "audit_logs.action",
                 "audit_logs.resource_id", "audit_logs.user_id", "date_trunc"):
        assert part in statement


# --------------------------------------------------------------------------- the refresh


@pytest.mark.parametrize("age,left", [(None, 0), (0.0, 60), (0.4, 60), (59.2, 1), (59.9, 1), (60.0, 0),
                                      (3600.0, 0)])
def test_the_seconds_left_before_another_refresh(age, left):
    assert live.seconds_left(age) == left


def test_a_refused_refresh_carries_retry_after_and_the_seconds(owner, client_for, dashboard_id):
    manager = client_for(owner[0])

    first = manager.post(d.url(dashboard_id, "/refresh"))
    second = manager.post(d.url(dashboard_id, "/refresh"))

    assert first.status_code == 200, first.text
    assert first.json()["next_tick_seconds"] == config.DASHBOARD_FEEDS_TICK_SECONDS
    assert second.status_code == 429
    wait = int(second.headers["Retry-After"])
    assert 1 <= wait <= live.REFRESH_EVERY_SECONDS
    assert f"ask again in {wait} second" in second.json()["detail"]


def test_the_refusal_is_its_own_problem_with_its_header():
    refused = live.RefreshTooSoon(1)

    assert (refused.status, refused.headers, refused.seconds) == (429, {"Retry-After": "1"}, 1)
    assert refused.message.endswith("ask again in 1 second.")
    assert "—" not in live.REFRESHED_JUST_NOW
