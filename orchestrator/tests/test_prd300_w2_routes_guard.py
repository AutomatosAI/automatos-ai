"""PRD-300 Wave 2: who reaches the four routes Wave 2 adds (§5.13, §5.10's order).

* With the switch off each answers 404 before anything is read (the route list of
  ``test_prd300_w1_dashboards_switch.py`` holds them, so its tests cover them too; here once more, with a body).
* A server key is refused (403, the sentence), before the permission is asked and before anything is stored.
* An editor and a viewer are refused (403): each is a manager's route.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from api import dashboards_common
from config import config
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
def made(db, ws):
    """A dashboard saved twice: ``(dashboard id, the replaced version's id)``."""
    manager = d.client_factory(db)(h.member(db, ws, "owner")[0])
    dashboard_id = d.make_one(manager)["dashboard"]["id"]
    manager.put(d.url(dashboard_id, "/version"), json={"document": d.document(heading="Two")})
    listed = manager.get(d.url(dashboard_id, "/versions")).json()["versions"]
    return dashboard_id, listed[-1]["version"]


def _call(client, method, path, body, made):
    return client.request(method, s.address(path, *made), json=body)


@pytest.mark.parametrize("method,path,body", s.NEW_ROUTES)
def test_a_server_key_is_refused(db, ws, made, method, path, body):
    before = s.stored_counts(db, ws)

    answer = _call(d.client_factory(db)(h.server_key(ws)), method, path, body, made)

    assert (answer.status_code, answer.json()["detail"]) == (403, dashboards_common.SERVER_KEY_REFUSED)
    assert s.stored_counts(db, ws) == before


@pytest.mark.parametrize("role", ["editor", "viewer"])
@pytest.mark.parametrize("method,path,body", s.NEW_ROUTES)
def test_an_editor_and_a_viewer_are_refused(db, ws, made, role, method, path, body):
    before = s.stored_counts(db, ws)

    answer = _call(d.client_factory(db)(h.member(db, ws, role)[0]), method, path, body, made)

    assert answer.status_code == 403
    assert s.stored_counts(db, ws) == before


@pytest.mark.parametrize("method,path,body", s.NEW_ROUTES)
def test_with_the_switch_off_each_is_404(db, made, monkeypatch, method, path, body):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)
    ctx = SimpleNamespace(workspace_id=uuid4(), auth_type="clerk", user=None)

    answer = _call(d.client_factory(db)(ctx), method, path, body, made)

    assert (answer.status_code, answer.json()["detail"]) == (404, dashboards_common.NOT_FOUND)
