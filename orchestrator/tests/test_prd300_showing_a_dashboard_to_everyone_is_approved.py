"""PRD-300 §5.4 (23 Dec 2026): showing a dashboard to the whole workspace goes through approval where changes need it.

* Where changes need approval, a manager's change of audience to the workspace saves the shown version again as one
  that waits, and the dashboard stays its managers' until another manager approves it; refused, it stays theirs.
  The person who asked cannot approve it. A title given with it changes at once.
* While another version waits, the dashboard can't be shown to the workspace until that one is decided.
* Showing it to its managers alone takes effect at once.
* A server key never shows a dashboard to the whole workspace, in any edition; it may still narrow one.
* Where changes need no approval, a manager shows it to the workspace at once, as before.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import pytest

from config import config
from core.models.module_host import PAGE_REFUSED, PAGE_SHOWN, PAGE_WAITING
from services.dashboards import versions, widening
from services.dashboards.access import dashboard_key
from services.page_documents import store
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f

KEY_SCOPES = ("dashboards:read", "dashboards:write")


def _session(test_engine, monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "true")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    return h.savepoint_session(test_engine)


@pytest.fixture
def db(test_engine, monkeypatch):
    session, finish = _session(test_engine, monkeypatch, "enterprise")
    yield session
    finish()


@pytest.fixture
def local_db(test_engine, monkeypatch):
    session, finish = _session(test_engine, monkeypatch, "local")
    yield session
    finish()


def _people(db):
    ws = h.workspace(db)
    client_for = d.client_factory(db)
    clients = {role: client_for(h.member(db, ws, role)[0]) for role in ("owner", "admin", "viewer")}
    return ws, clients


def _shown(people, audience="managers"):
    """A dashboard the owner made and the admin approved: its id."""
    made = d.make_one(people["owner"], audience=audience)
    dashboard_id = made["dashboard"]["id"]
    assert _decide(people["admin"], dashboard_id, made["waiting"]["version"]).status_code == 200
    return dashboard_id


def _decide(client, dashboard_id, version, decision="approve"):
    return client.post(d.url(dashboard_id, f"/versions/{version}/{decision}"))


def _statuses(db, ws, dashboard_id):
    db.expire_all()
    return [row.status for row in store.history(db, dashboard_key(ws, dashboard_id))]


def test_showing_it_to_the_workspace_waits_for_another_manager(db):
    ws, people = _people(db)
    dashboard_id = _shown(people)

    asked = people["owner"].patch(d.url(dashboard_id), json={"audience": "workspace"})

    assert asked.status_code == 200, asked.text
    answer = asked.json()
    assert answer["dashboard"]["audience"] == "managers"
    assert answer["waiting"]["note"] == widening.WIDENING_NOTE and answer["waiting"]["by_you"] is True
    assert people["viewer"].get(d.url(dashboard_id)).status_code == 404
    own = _decide(people["owner"], dashboard_id, answer["waiting"]["version"])
    assert (own.status_code, own.json()["detail"]) == (403, versions.OWN_VERSION)

    approved = _decide(people["admin"], dashboard_id, answer["waiting"]["version"])

    assert approved.status_code == 200 and approved.json()["dashboard"]["audience"] == "workspace"
    assert people["viewer"].get(d.url(dashboard_id)).status_code == 200
    assert _statuses(db, ws, dashboard_id).count(PAGE_SHOWN) == 1


def test_a_refused_request_leaves_it_with_its_managers_and_a_title_changes_at_once(db):
    ws, people = _people(db)
    dashboard_id = _shown(people)

    asked = people["owner"].patch(d.url(dashboard_id), json={"audience": "workspace", "title": "Every order"}).json()
    assert (asked["dashboard"]["title"], asked["dashboard"]["audience"]) == ("Every order", "managers")

    refused = _decide(people["admin"], dashboard_id, asked["waiting"]["version"], "refuse")

    assert refused.status_code == 200 and refused.json()["dashboard"]["audience"] == "managers"
    assert PAGE_REFUSED in _statuses(db, ws, dashboard_id)
    assert people["viewer"].get(d.url(dashboard_id)).status_code == 404


def test_it_cannot_be_shown_to_the_workspace_while_another_version_waits(db):
    ws, people = _people(db)
    made = d.make_one(people["owner"])

    asked = people["admin"].patch(d.url(made["dashboard"]["id"]), json={"audience": "workspace"})

    assert (asked.status_code, asked.json()["detail"]) == (409, widening.WAITS_BEHIND)
    assert _statuses(db, ws, made["dashboard"]["id"]) == [PAGE_WAITING]


def test_showing_it_to_its_managers_alone_takes_effect_at_once(db):
    ws, people = _people(db)
    dashboard_id = _shown(people, audience="workspace")

    narrowed = people["owner"].patch(d.url(dashboard_id), json={"audience": "managers"})

    assert narrowed.status_code == 200
    assert (narrowed.json()["dashboard"]["audience"], narrowed.json()["waiting"]) == ("managers", None)
    assert people["viewer"].get(d.url(dashboard_id)).status_code == 404


@pytest.mark.parametrize("edition_db", ["db", "local_db"])
def test_a_server_key_never_shows_a_dashboard_to_the_workspace_but_may_narrow_one(edition_db, request):
    db = request.getfixturevalue(edition_db)
    ws, people = _people(db)
    owner = h.member(db, ws, "owner")[1]
    key = d.client_factory(db)(d.key_made_by(db, ws, owner), KEY_SCOPES)
    dashboard_id = _shown(people) if edition_db == "db" else d.make_one(people["owner"])["dashboard"]["id"]

    refused = key.patch(d.url(dashboard_id), json={"audience": "workspace"})

    assert (refused.status_code, refused.json()["detail"]) == (403, widening.KEY_MAY_NOT_WIDEN)
    assert people["owner"].get(d.url(dashboard_id)).json()["dashboard"]["audience"] == "managers"
    people["owner"].patch(d.url(dashboard_id), json={"audience": "workspace"})
    if edition_db == "db":
        waiting = people["owner"].get(d.url(dashboard_id)).json()["waiting"]["version"]
        assert _decide(people["admin"], dashboard_id, waiting).status_code == 200
    assert key.patch(d.url(dashboard_id), json={"audience": "managers"}).json()["dashboard"]["audience"] == "managers"


def test_where_changes_need_no_approval_a_manager_shows_it_to_the_workspace_at_once(local_db):
    ws, people = _people(local_db)
    dashboard_id = d.make_one(people["owner"])["dashboard"]["id"]

    widened = people["admin"].patch(d.url(dashboard_id), json={"audience": "workspace"})

    assert widened.status_code == 200 and widened.json()["dashboard"]["audience"] == "workspace"
    assert people["viewer"].get(d.url(dashboard_id)).status_code == 200
