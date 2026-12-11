"""PRD-300 Wave 2 (US-201): ``can_approve`` and the names, where page changes need approval (the enterprise
edition).

* ``can_approve`` is true, on a read and on the list, for a manager who did not save the version that waits;
  false for its author, false once it is approved; a viewer neither lists nor opens it.
* The version that waits names who saved it (``saved_by_name``).
* A person who has left the workspace is named by nobody: their names are None.
* A version that waits does not change who changed the dashboard last, or when, for anyone who reads it.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import pytest

from config import config
from core import editions
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_w2_server as s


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


@pytest.fixture
def client_for(db):
    return d.client_factory(db)


@pytest.fixture
def author(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def approver(db, ws):
    return h.member(db, ws, "admin")


def test_the_capability_is_on_here(db):
    assert editions.current().page_changes_need_approval is True
    assert editions.current().multi_person is True


def test_another_manager_may_approve_and_the_author_may_not(db, ws, author, approver, client_for):
    made = d.make_one(client_for(author[0]), audience="workspace")
    dashboard_id = made["dashboard"]["id"]
    assert made["can_approve"] is False
    assert made["waiting"]["saved_by_name"] == s.username_of(db, author[1])

    by_author = client_for(author[0]).get(d.url(dashboard_id)).json()
    by_approver = client_for(approver[0]).get(d.url(dashboard_id)).json()
    assert (by_author["can_approve"], by_approver["can_approve"]) == (False, True)
    assert by_approver["waiting"]["saved_by_name"] == s.username_of(db, author[1])

    listed = {who: client_for(ctx).get(d.DASHBOARDS).json()["dashboards"][0]["can_approve"]
              for who, ctx in (("author", author[0]), ("approver", approver[0]))}
    assert listed == {"author": False, "approver": True}

    version = made["waiting"]["version"]
    approved = client_for(approver[0]).post(d.url(dashboard_id, f"/versions/{version}/approve"))
    assert approved.status_code == 200, approved.text
    assert (approved.json()["can_approve"], approved.json()["waiting"]) == (False, None)


def test_a_viewer_is_never_told_it_may_approve(db, ws, author, client_for):
    dashboard_id = d.make_one(client_for(author[0]), audience="workspace")["dashboard"]["id"]
    viewer = client_for(h.member(db, ws, "viewer")[0])

    assert viewer.get(d.DASHBOARDS).json() == {"dashboards": []}
    assert viewer.get(d.url(dashboard_id)).status_code == 404


def test_a_person_who_has_left_is_named_by_nobody(db, ws, author, approver, client_for):
    made = d.make_one(client_for(author[0]), audience="workspace")
    dashboard_id = made["dashboard"]["id"]

    s.leave(db, ws, author[1])
    read = client_for(approver[0]).get(d.url(dashboard_id)).json()

    assert (read["dashboard"]["created_by_name"], read["dashboard"]["updated_by_name"]) == (None, None)
    assert read["waiting"]["saved_by_name"] is None
    assert read["can_approve"] is True
    history = client_for(approver[0]).get(d.url(dashboard_id, "/versions")).json()["versions"]
    assert [item["saved_by_name"] for item in history] == [None]


def test_a_version_that_waits_leaves_who_changed_it_last_and_when(db, ws, author, approver, client_for):
    made = d.make_one(client_for(author[0]), audience="workspace")
    dashboard_id = made["dashboard"]["id"]
    approved = client_for(approver[0]).post(d.url(dashboard_id, f"/versions/{made['waiting']['version']}/approve"))
    assert approved.status_code == 200, approved.text
    viewer = client_for(h.member(db, ws, "viewer")[0])
    before = viewer.get(d.url(dashboard_id)).json()["dashboard"]
    assert before["updated_by_name"] == s.username_of(db, approver[1])

    saved = client_for(author[0]).put(d.url(dashboard_id, "/version"), json={"document": d.document(heading="Later")})
    assert saved.status_code == 200, saved.text
    assert saved.json()["waiting"] is not None

    after = viewer.get(d.url(dashboard_id)).json()["dashboard"]
    listed = viewer.get(d.DASHBOARDS).json()["dashboards"][0]
    assert (after["updated_by_name"], after["updated_at"]) == (before["updated_by_name"], before["updated_at"])
    assert (listed["updated_by_name"], listed["updated_at"]) == (before["updated_by_name"], before["updated_at"])
