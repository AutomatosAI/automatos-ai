"""PRD-300 Wave 1 (US-108): approval of a dashboard's version, where the edition says page changes need approval
(``page_changes_need_approval``: the enterprise edition, switched by ``config.AUTH_EDITION``).

* A saved version waits: a new dashboard shows nothing, a viewer neither lists nor opens it (404) even when its
  audience is the workspace, and only a manager is told that a version waits (``by_you`` for its author).
* Its author cannot approve it (403); another manager does, and it is shown; any manager refuses, and it is
  dropped; a second save withdraws the one that waits. Compare puts the shown version beside the waiting one.
* A version id that is not the one that waits is 404. A waiting version with no recorded author is never approved
  (409), and may be refused.
* On approval the version is checked again: a connection gone while it waited, or other dashboards that now show
  the workspace's limit of tool feeds, refuse it (422) and it keeps waiting.
* A server key's version waits as a person's does (15 Dec 2026) and is any manager's to approve but the person who
  made the key (23 Dec 2026); a key approves none.
* Each answer writes its audit row.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). Composio is allowed on this
install (``ENTERPRISE_CALLS_COMPOSIO``) and never called: connections and the action cache are rows.
"""
from __future__ import annotations

import pytest

from config import config
from core import editions
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.module_host import PAGE_REFUSED, PAGE_REPLACED, PAGE_SHOWN, PAGE_WAITING, PAGE_WITHDRAWN
from services.dashboards import access, audit, checks, versions
from services.page_documents import store
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f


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
def author(db, ws, client_for):
    ctx, pk = h.member(db, ws, "owner")
    return client_for(ctx), pk


@pytest.fixture
def approver(db, ws, client_for):
    ctx, pk = h.member(db, ws, "admin")
    return client_for(ctx), pk


@pytest.fixture
def viewer(db, ws, client_for):
    return client_for(h.member(db, ws, "viewer")[0])


@pytest.fixture
def app(db, ws):
    name = f.app_name()
    f.cache_app(db, name)
    f.connect(db, ws, name)
    action = f"{name}_LIST_ORDERS"
    f.cache_action(db, name, action, parameters=f.ORDERS_SCHEMA)
    return name, action


def _statuses(db, ws, dashboard_id):
    db.expire_all()
    return [row.status for row in store.history(db, access.dashboard_key(ws, dashboard_id))]


def _decide(client, dashboard_id, version, decision):
    return client.post(d.url(dashboard_id, f"/versions/{version}/{decision}"))


def _made_and_approved(author, approver, **body):
    made = d.make_one(author[0], **body)
    dashboard_id, version = made["dashboard"]["id"], made["waiting"]["version"]
    assert _decide(approver[0], dashboard_id, version, "approve").status_code == 200
    return dashboard_id


def test_the_capability_is_on_here(db):
    assert editions.current().page_changes_need_approval is True
    assert editions.current().calls_composio is True


def test_a_new_dashboard_waits_and_shows_nothing_to_anyone_but_its_managers(db, ws, author, approver, viewer):
    made = d.make_one(author[0], audience="workspace", note="First cut")
    dashboard_id = made["dashboard"]["id"]

    assert (made["needs_approval"], made["document"]) == (True, None)
    assert set(made["waiting"]) == {"version", "by_you", "created_at", "note", "saved_by_name"}
    assert (made["waiting"]["by_you"], made["waiting"]["note"]) == (True, "First cut")
    assert _statuses(db, ws, dashboard_id) == [PAGE_WAITING]

    assert viewer.get(d.DASHBOARDS).json() == {"dashboards": []}
    hidden = viewer.get(d.url(dashboard_id))
    assert (hidden.status_code, hidden.json()["detail"]) == (404, access.NO_DASHBOARD)
    listed = approver[0].get(d.DASHBOARDS).json()["dashboards"]
    assert [(item["id"], item["shown"], item["waiting"]) for item in listed] == [(dashboard_id, False, True)]
    other = approver[0].get(d.url(dashboard_id)).json()
    assert other["waiting"]["by_you"] is False and other["waiting"]["version"] == made["waiting"]["version"]
    assert d.audit_rows(db, ws)[0][3]["versions"][0]["status"] == PAGE_WAITING


def test_the_author_cannot_approve_and_another_manager_does(db, ws, author, approver, viewer):
    made = d.make_one(author[0], audience="workspace")
    dashboard_id, version = made["dashboard"]["id"], made["waiting"]["version"]

    own = _decide(author[0], dashboard_id, version, "approve")
    assert (own.status_code, own.json()["detail"]) == (403, versions.OWN_VERSION)

    approved = _decide(approver[0], dashboard_id, version, "approve")
    assert approved.status_code == 200, approved.text
    assert approved.json()["waiting"] is None and approved.json()["document"] is not None
    assert _statuses(db, ws, dashboard_id) == [PAGE_SHOWN]
    assert viewer.get(d.url(dashboard_id)).status_code == 200
    # PRD-300 W2 (US-205): the viewer's read writes its "opened" row.
    assert [row[0] for row in d.audit_rows(db, ws)] == [audit.DASHBOARD_MADE, audit.VERSION_APPROVED,
                                                        audit.DASHBOARD_OPENED]


def test_a_saved_version_waits_beside_the_shown_one_and_a_second_save_withdraws_it(db, ws, author, approver):
    dashboard_id = _made_and_approved(author, approver)
    later = d.document(heading="Later")

    first = author[0].put(d.url(dashboard_id, "/version"), json={"document": d.document(heading="Sooner")}).json()
    second = author[0].put(d.url(dashboard_id, "/version"), json={"document": later}).json()

    assert first["waiting"]["version"] != second["waiting"]["version"]
    assert second["document"]["createSurface"]["components"][1]["text"] == d.TITLE
    assert _statuses(db, ws, dashboard_id) == [PAGE_SHOWN, PAGE_WITHDRAWN, PAGE_WAITING]
    body = approver[0].get(d.url(dashboard_id, "/compare"), params={"against": "waiting"}).json()
    assert body["left"]["status"] == PAGE_SHOWN and body["right"]["status"] == PAGE_WAITING
    assert {"component": "title", "change": "changed", "props": ["text"]} in body["changes"]
    assert [row[0] for row in d.audit_rows(db, ws)][-2:] == [audit.VERSION_WAITING, audit.VERSION_WAITING]


def test_approving_a_later_version_replaces_the_shown_one(db, ws, author, approver):
    dashboard_id = _made_and_approved(author, approver)
    waiting = author[0].put(d.url(dashboard_id, "/version"), json={"document": d.document(heading="Later")}).json()

    approved = _decide(approver[0], dashboard_id, waiting["waiting"]["version"], "approve").json()

    assert approved["document"]["createSurface"]["components"][1]["text"] == "Later"
    assert _statuses(db, ws, dashboard_id) == [PAGE_REPLACED, PAGE_SHOWN]
    previous = approver[0].get(d.url(dashboard_id, "/compare"), params={"against": "previous"}).json()
    assert (previous["left"]["status"], previous["right"]["status"]) == (PAGE_REPLACED, PAGE_SHOWN)


def test_compare_with_nothing_shown_yet_has_nothing_on_the_left(author, approver):
    made = d.make_one(author[0])

    body = approver[0].get(d.url(made["dashboard"]["id"], "/compare"), params={"against": "waiting"}).json()

    assert body["left"] == {"version": None, "status": None, "created_at": None, "document": None}
    assert body["right"]["version"] == made["waiting"]["version"]
    assert {"component": "root", "change": "added", "props": []} in body["changes"]


@pytest.mark.parametrize("who", ["author", "approver"])
def test_any_manager_refuses_and_the_version_is_dropped(db, ws, author, approver, who):
    made = d.make_one(author[0])
    dashboard_id, version = made["dashboard"]["id"], made["waiting"]["version"]
    client = author[0] if who == "author" else approver[0]

    refused = _decide(client, dashboard_id, version, "refuse")

    assert refused.status_code == 200, refused.text
    assert (refused.json()["waiting"], refused.json()["document"]) == (None, None)
    assert _statuses(db, ws, dashboard_id) == [PAGE_REFUSED]
    assert d.audit_rows(db, ws)[-1][0] == audit.VERSION_REFUSED


@pytest.mark.parametrize("version", [d.NO_SUCH_ID, "not-a-version"])
def test_a_version_that_is_not_the_waiting_one_is_404(author, approver, version):
    dashboard_id = d.make_one(author[0])["dashboard"]["id"]

    answer = _decide(approver[0], dashboard_id, version, "approve")

    assert (answer.status_code, answer.json()["detail"]) == (404, versions.NOT_THE_WAITING)


def test_a_waiting_version_with_no_recorded_author_is_never_approved_and_may_be_refused(db, ws, author, approver):
    made = d.make_one(author[0])
    dashboard_id, version = made["dashboard"]["id"], made["waiting"]["version"]
    row = store.live_rows(db, access.dashboard_key(ws, dashboard_id)).waiting
    row.created_by = None
    db.commit()

    for client in (author[0], approver[0]):
        answer = _decide(client, dashboard_id, version, "approve")
        assert (answer.status_code, answer.json()["detail"]) == (409, versions.NO_KNOWN_AUTHOR)
    assert _decide(approver[0], dashboard_id, version, "refuse").status_code == 200
    assert _statuses(db, ws, dashboard_id) == [PAGE_REFUSED]


def test_on_approval_a_connection_gone_while_it_waited_refuses_it(db, ws, author, approver, app):
    made = d.make_one(author[0], document=d.document({"orders": d.tool_feed(*app)}))
    dashboard_id, version = made["dashboard"]["id"], made["waiting"]["version"]
    entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == ws).one()
    db.query(ComposioConnection).filter(ComposioConnection.entity_id == entity.id).delete()
    db.commit()

    answer = _decide(approver[0], dashboard_id, version, "approve")

    assert answer.status_code == 422 and "has not connected" in answer.json()["detail"]
    assert _statuses(db, ws, dashboard_id) == [PAGE_WAITING]


def test_on_approval_the_limit_counts_what_other_dashboards_show_now(db, ws, author, approver, app, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TOOL_FEEDS_PER_WORKSPACE", 2)
    one = {"one": d.tool_feed(*app)}
    waiting = d.make_one(author[0], document=d.document(one))
    _made_and_approved(author, approver, document=d.document({"two": d.tool_feed(*app),
                                                              "three": d.tool_feed(*app)}))

    answer = _decide(approver[0], waiting["dashboard"]["id"], waiting["waiting"]["version"], "approve")

    assert (answer.status_code, answer.json()["detail"]) == (
        422, checks.OVER_THE_LIMIT.format(this=1, others=2, total=3, limit=2))
    assert _statuses(db, ws, waiting["dashboard"]["id"]) == [PAGE_WAITING]


def test_a_server_keys_version_waits_and_a_manager_other_than_its_maker_approves_it(db, ws, author, approver,
                                                                                   client_for):
    # Since 23 Dec 2026 the person who made the key is answerable for its version, so another manager approves it.
    key = client_for(d.key_made_by(db, ws, author[1]), ("dashboards:read", "dashboards:write"))
    made = d.make_one(key)  # since 23 Dec 2026 a key makes a dashboard for managers only
    dashboard_id, version = made["dashboard"]["id"], made["waiting"]["version"]
    assert (made["document"], made["can_approve"], made["waiting"]["by_you"]) == (None, False, False)
    assert made["waiting"]["saved_by_name"] == "Reports key (server key)"

    seen = author[0].get(d.url(dashboard_id)).json()
    assert (seen["can_approve"], seen["waiting"]["saved_by_name"]) == (False, "Reports key (server key)")
    assert approver[0].get(d.url(dashboard_id)).json()["can_approve"] is True
    assert _decide(author[0], dashboard_id, version, "approve").status_code == 403
    assert _decide(approver[0], dashboard_id, version, "approve").status_code == 200
    assert _statuses(db, ws, dashboard_id) == [PAGE_SHOWN]

