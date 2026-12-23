"""PRD-300 Wave 1 (US-107, US-108): a dashboard over HTTP, on an edition where page changes need no approval (local).

* A manager makes a dashboard: its row and its first version, shown at once, with core's surface id; the answer
  has the record, what the caller may do, the stored document and the catalogue id. An editor and a viewer
  cannot make, change, save or delete (403). A refused document makes nothing.
* The list holds what the caller may open, newest change first: a viewer sees a ``workspace`` dashboard and not a
  ``managers`` one, and reads the first and gets 404 for the second, with the same sentence as for an id that is
  no dashboard's.
* Title and audience change; a save adds a row and shows it, the one before replaced; the history lists them
  newest first; compare names what changed; the approval routes answer 404 here.
* Delete removes the dashboard, every version and its stored feed values.
* Another workspace's dashboard answers 404 on every route that takes an id; a server key without a dashboards scope
  is refused on every route (403) before anything is read.
* Each act writes its audit row, and no audit row holds a document. The catalogue route answers core's catalog
  document and its words.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the request context stands in
for the caller.
"""
from __future__ import annotations

import copy
import json
import uuid

import pytest

from api import dashboards_common
from config import config
from core.models.dashboards import Dashboard, DashboardFeedValue
from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_REPLACED, PAGE_SHOWN, PageDocument
from services.a2ui_pages.catalogue import catalog_document, describe_catalogue
from services.a2ui_pages.document import dashboard_surface_id
from services.dashboards import access, audit, history, records, versions
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d

# PRD-300 W2 (US-201): a read answers can_approve, and the record names who made and last changed it.
ANSWER_KEYS = ["dashboard", "can_change", "needs_approval", "can_approve", "waiting", "document", "shown_version",
               "catalogue"]
RECORD_KEYS = ["id", "title", "described_as", "audience", "made_by_auto", "created_at", "updated_at",
               "created_by_name", "updated_by_name"]
BOARD = {"board": d.board_feed()}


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


@pytest.fixture
def client_for(db):
    return d.client_factory(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def manager(owner, client_for):
    return client_for(owner[0])


def _as(db, ws, role, client_for):
    return client_for(h.member(db, ws, role)[0])


def _versions(db, ws, dashboard_id):
    db.expire_all()
    return (db.query(PageDocument)
            .filter(PageDocument.workspace_id == ws, PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
                    PageDocument.owner_id == str(dashboard_id))
            .order_by(PageDocument.created_at).all())


def _stored(document, dashboard_id):
    expected = copy.deepcopy(document)
    expected["createSurface"]["surfaceId"] = dashboard_surface_id(dashboard_id)
    return expected


# --------------------------------------------------------------------------- making


def test_a_manager_makes_a_dashboard_and_its_first_version_is_shown_at_once(db, ws, manager, owner):
    document = d.document(BOARD)
    made = d.make_one(manager, document=document, described_as="  Our shop's week  ", audience="workspace",
                      note="First cut")

    assert list(made) == ANSWER_KEYS
    record = made["dashboard"]
    assert list(record) == RECORD_KEYS
    assert (record["title"], record["described_as"], record["audience"], record["made_by_auto"]) == (
        d.TITLE, "Our shop's week", "workspace", False)
    assert (made["can_change"], made["needs_approval"], made["waiting"]) == (True, False, None)
    assert made["document"] == _stored(document, record["id"])
    assert made["catalogue"] == d.CATALOG_ID
    rows = _versions(db, ws, record["id"])
    assert [(row.status, row.note, row.created_by, row.page_id) for row in rows] == [
        (PAGE_SHOWN, "First cut", owner[1], "main")]
    stored = db.get(Dashboard, uuid.UUID(record["id"]))
    assert (stored.workspace_id, stored.created_by, stored.updated_by) == (ws, owner[1], owner[1])


def test_the_audience_is_managers_when_left_out(manager):
    assert d.make_one(manager)["dashboard"]["audience"] == "managers"


@pytest.mark.parametrize("role", ["viewer", "editor"])
def test_a_viewer_and_an_editor_cannot_make_a_dashboard(db, ws, client_for, role):
    answer = _as(db, ws, role, client_for).post(d.DASHBOARDS, json={"title": d.TITLE, "document": d.document()})

    assert answer.status_code == 403
    assert db.query(Dashboard).filter(Dashboard.workspace_id == ws).count() == 0


@pytest.mark.parametrize("body,sentence", [
    ({"title": "   "}, records.BAD_TITLE),
    ({"title": "x" * 121}, records.BAD_TITLE),
    ({"audience": "everyone"}, records.BAD_AUDIENCE),
    ({"described_as": "y" * 2001}, records.BAD_DESCRIBED_AS),
])
def test_a_title_audience_or_sentence_that_does_not_fit_is_refused(db, ws, manager, body, sentence):
    answer = manager.post(d.DASHBOARDS, json={"title": d.TITLE, "document": d.document(), **body})

    assert (answer.status_code, answer.json()["detail"]) == (422, sentence)
    assert db.query(Dashboard).filter(Dashboard.workspace_id == ws).count() == 0


def test_a_refused_document_makes_nothing(db, ws, manager):
    document = d.document()
    document["createSurface"]["components"][0]["children"].append("nowhere")

    answer = manager.post(d.DASHBOARDS, json={"title": d.TITLE, "document": document})

    assert answer.status_code == 422 and answer.json()["detail"].startswith("the document")
    assert db.query(Dashboard).filter(Dashboard.workspace_id == ws).count() == 0
    assert d.audit_rows(db, ws) == []


def test_a_body_with_a_key_it_does_not_take_is_refused(manager):
    # PRD-300 W2 (US-201): the body takes made_by_auto now, so a key it never takes stands in.
    answer = manager.post(d.DASHBOARDS, json={"title": d.TITLE, "document": d.document(), "made_by_hand": True})
    assert answer.status_code == 422


# --------------------------------------------------------------------------- listing and reading


def test_the_list_holds_what_the_caller_may_open_newest_change_first(db, ws, manager, client_for):
    for_managers = d.make_one(manager, title="For managers")["dashboard"]["id"]
    for_everyone = d.make_one(manager, title="For everyone", audience="workspace")["dashboard"]["id"]

    listed = manager.get(d.DASHBOARDS).json()["dashboards"]
    assert [item["id"] for item in listed] == [for_everyone, for_managers]
    assert set(listed[0]) == set(RECORD_KEYS) | {"shown", "waiting", "can_approve"}
    assert (listed[0]["shown"], listed[0]["waiting"]) == (True, False)

    assert manager.patch(d.url(for_managers), json={"title": "Managers only"}).status_code == 200
    assert [item["id"] for item in manager.get(d.DASHBOARDS).json()["dashboards"]] == [for_managers, for_everyone]

    seen = _as(db, ws, "viewer", client_for).get(d.DASHBOARDS).json()["dashboards"]
    assert [(item["id"], item["waiting"]) for item in seen] == [(for_everyone, None)]


def test_a_viewer_reads_a_workspace_dashboard_and_gets_404_for_a_managers_one(db, ws, manager, client_for):
    document = d.document(BOARD)
    for_everyone = d.make_one(manager, audience="workspace", document=document)["dashboard"]["id"]
    for_managers = d.make_one(manager)["dashboard"]["id"]
    viewer = _as(db, ws, "viewer", client_for)

    read = viewer.get(d.url(for_everyone))
    assert read.status_code == 200, read.text
    body = read.json()
    assert (body["can_change"], body["waiting"], body["document"]) == (False, None, _stored(document, for_everyone))

    for address in (d.url(for_managers), d.url(d.NO_SUCH_ID), d.url("not-an-id")):
        answer = viewer.get(address)
        assert (answer.status_code, answer.json()["detail"]) == (404, access.NO_DASHBOARD)


def test_the_catalogue_is_core_s_catalog_document_and_its_words(db, ws, client_for):
    answer = _as(db, ws, "viewer", client_for).get(d.url("catalogue"))

    assert answer.status_code == 200, answer.text
    expected = {"catalogue": catalog_document(), "words": describe_catalogue()}
    assert answer.json() == json.loads(json.dumps(expected))


# --------------------------------------------------------------------------- changing and saving


def test_a_manager_changes_the_title_and_the_audience(db, ws, manager):
    dashboard_id = d.make_one(manager)["dashboard"]["id"]

    changed = manager.patch(d.url(dashboard_id), json={"title": "  Every order  ", "audience": "workspace"})

    assert changed.status_code == 200, changed.text
    assert (changed.json()["dashboard"]["title"], changed.json()["dashboard"]["audience"]) == (
        "Every order", "workspace")
    action, resource_id, name, details = d.audit_rows(db, ws)[-1]
    assert (action, resource_id, name) == (audit.DASHBOARD_CHANGED, dashboard_id, "Every order")
    assert details == {"changed": ["audience", "title"], "audience": "workspace"}


@pytest.mark.parametrize("body,sentence", [
    ({}, records.NOTHING_TO_CHANGE), ({"title": ""}, records.BAD_TITLE), ({"audience": "all"}, records.BAD_AUDIENCE),
])
def test_a_change_that_does_not_fit_is_refused(manager, body, sentence):
    dashboard_id = d.make_one(manager)["dashboard"]["id"]

    answer = manager.patch(d.url(dashboard_id), json=body)

    assert (answer.status_code, answer.json()["detail"]) == (422, sentence)


@pytest.mark.parametrize("role", ["viewer", "editor"])
def test_a_viewer_and_an_editor_cannot_change_save_or_delete(db, ws, manager, client_for, role):
    dashboard_id = d.make_one(manager, audience="workspace")["dashboard"]["id"]
    client = _as(db, ws, role, client_for)

    answers = [client.patch(d.url(dashboard_id), json={"title": "Theirs"}),
               client.put(d.url(dashboard_id, "/version"), json={"document": d.document(heading="Theirs")}),
               client.delete(d.url(dashboard_id))]

    assert [answer.status_code for answer in answers] == [403, 403, 403]
    assert len(_versions(db, ws, dashboard_id)) == 1


def test_a_save_adds_a_row_and_shows_it_and_the_history_lists_them_newest_first(db, ws, manager, owner):
    dashboard_id = d.make_one(manager)["dashboard"]["id"]
    second = d.document(BOARD, heading="Board this week")

    saved = manager.put(d.url(dashboard_id, "/version"), json={"document": second, "note": "With the board"})

    assert saved.status_code == 200, saved.text
    assert saved.json()["document"] == _stored(second, dashboard_id)
    rows = _versions(db, ws, dashboard_id)
    assert [row.status for row in rows] == [PAGE_REPLACED, PAGE_SHOWN]
    assert rows[0].decided_by == owner[1] and rows[1].default_digest != rows[0].default_digest
    listed = manager.get(d.url(dashboard_id, "/versions")).json()["versions"]
    assert [(item["version"], item["status"], item["note"], item["by_you"]) for item in listed] == [
        (str(rows[1].id), PAGE_SHOWN, "With the board", True), (str(rows[0].id), PAGE_REPLACED, None, True)]
    assert all(item["created_at"] for item in listed)


def test_a_note_longer_than_500_characters_is_refused(db, ws, manager):
    dashboard_id = d.make_one(manager)["dashboard"]["id"]

    answer = manager.put(d.url(dashboard_id, "/version"), json={"document": d.document(), "note": "n" * 501})

    assert answer.status_code == 422 and "501 characters" in answer.json()["detail"]
    assert len(_versions(db, ws, dashboard_id)) == 1


def test_compare_with_the_previous_version_names_what_changed(manager):
    first = d.document()
    dashboard_id = d.make_one(manager, document=first)["dashboard"]["id"]
    url = d.url(dashboard_id, "/compare")
    alone = manager.get(url, params={"against": "previous"})
    assert (alone.status_code, alone.json()["detail"]) == (404, history.NOTHING_BEFORE)

    second = d.document(BOARD, heading="Board this week")
    manager.put(d.url(dashboard_id, "/version"), json={"document": second})
    body = manager.get(url, params={"against": "previous"}).json()

    assert body["left"]["document"] == _stored(first, dashboard_id)
    assert body["right"]["document"] == _stored(second, dashboard_id)
    assert (body["left"]["status"], body["right"]["status"]) == (PAGE_REPLACED, PAGE_SHOWN)
    changes = {change["component"]: change for change in body["changes"]}
    assert changes["(page)"]["props"] == ["feeds"]
    assert changes["title"] == {"component": "title", "change": "changed", "props": ["text"]}
    assert (changes["tile_board"]["change"], changes["tile_fixed"]["change"]) == ("added", "removed")


def test_compare_with_a_waiting_version_is_404_here_and_422_for_another_word(manager):
    dashboard_id = d.make_one(manager)["dashboard"]["id"]
    url = d.url(dashboard_id, "/compare")

    waiting = manager.get(url, params={"against": "waiting"})
    assert (waiting.status_code, waiting.json()["detail"]) == (404, history.NOTHING_WAITS)
    other = manager.get(url, params={"against": "yesterday"})
    assert (other.status_code, other.json()["detail"]) == (422, history.UNKNOWN_AGAINST)
    assert manager.get(url).status_code == 422


@pytest.mark.parametrize("decision", ["approve", "refuse"])
def test_the_approval_routes_answer_404_where_changes_need_no_approval(db, ws, manager, decision):
    dashboard_id = d.make_one(manager)["dashboard"]["id"]
    version = str(_versions(db, ws, dashboard_id)[0].id)

    answer = manager.post(d.url(dashboard_id, f"/versions/{version}/{decision}"))

    assert (answer.status_code, answer.json()["detail"]) == (404, versions.NO_APPROVAL)


# --------------------------------------------------------------------------- deleting


def test_delete_removes_the_dashboard_its_versions_and_its_feed_values(db, ws, manager):
    dashboard_id = d.make_one(manager, audience="workspace")["dashboard"]["id"]
    manager.put(d.url(dashboard_id, "/version"), json={"document": d.document(BOARD)})
    db.add(DashboardFeedValue(dashboard_id=uuid.UUID(dashboard_id), feed_key="orders", workspace_id=ws,
                              definition_digest="0" * 64, status="pending", failures=0))
    db.flush()

    answer = manager.delete(d.url(dashboard_id))

    assert answer.status_code == 200, answer.text
    assert answer.json() == {"deleted": dashboard_id, "versions": 2}
    assert _versions(db, ws, dashboard_id) == []
    assert db.query(DashboardFeedValue).filter(DashboardFeedValue.workspace_id == ws).count() == 0
    assert db.query(Dashboard).filter(Dashboard.workspace_id == ws).count() == 0
    assert manager.get(d.url(dashboard_id)).status_code == 404


# --------------------------------------------------------------------------- tenancy, keys and audit


def test_another_workspaces_dashboard_answers_404_on_every_route_that_takes_an_id(db, ws, manager, client_for):
    dashboard_id = d.make_one(manager, audience="workspace")["dashboard"]["id"]
    version = str(_versions(db, ws, dashboard_id)[0].id)
    other = h.workspace(db)
    stranger = client_for(h.member(db, other, "owner")[0])

    answers = [
        stranger.get(d.url(dashboard_id)),
        stranger.patch(d.url(dashboard_id), json={"title": "Ours now"}),
        stranger.delete(d.url(dashboard_id)),
        stranger.put(d.url(dashboard_id, "/version"), json={"document": d.document(heading="Ours now")}),
        stranger.get(d.url(dashboard_id, "/versions")),
        stranger.get(d.url(dashboard_id, "/compare"), params={"against": "previous"}),
        stranger.post(d.url(dashboard_id, f"/versions/{version}/approve")),
        stranger.post(d.url(dashboard_id, f"/versions/{version}/refuse")),
    ]

    assert [answer.status_code for answer in answers] == [404] * 8
    assert stranger.get(d.DASHBOARDS).json() == {"dashboards": []}
    assert manager.get(d.url(dashboard_id)).json()["dashboard"]["title"] == d.TITLE
    assert len(_versions(db, ws, dashboard_id)) == 1


def test_a_server_key_without_a_dashboards_scope_is_refused_on_every_route(db, ws, manager, client_for):
    dashboard_id = d.make_one(manager)["dashboard"]["id"]
    client = client_for(h.server_key(ws))
    version = d.NO_SUCH_ID
    answers = [
        client.get(d.DASHBOARDS),
        client.post(d.DASHBOARDS, json={"title": d.TITLE, "document": d.document()}),
        client.get(d.url("catalogue")),
        client.get(d.url(dashboard_id)),
        client.patch(d.url(dashboard_id), json={"title": "Keyed"}),
        client.delete(d.url(dashboard_id)),
        client.put(d.url(dashboard_id, "/version"), json={"document": d.document()}),
        client.get(d.url(dashboard_id, "/versions")),
        client.get(d.url(dashboard_id, "/compare"), params={"against": "previous"}),
        client.post(d.url(dashboard_id, f"/versions/{version}/approve")),
        client.post(d.url(dashboard_id, f"/versions/{version}/refuse")),
    ]
    assert [a.status_code for a in answers] == [403] * 11
    # Deleting and deciding a version that waits stay a person's (the owner's decision of 15 Dec 2026).
    assert [answers[at].json()["detail"] for at in (5, 9, 10)] == [dashboards_common.SERVER_KEY_REFUSED] * 3
    assert len(_versions(db, ws, dashboard_id)) == 1


def test_each_act_writes_its_audit_row_and_none_holds_a_document(db, ws, manager):
    dashboard_id = d.make_one(manager, document=d.document(BOARD))["dashboard"]["id"]
    manager.put(d.url(dashboard_id, "/version"), json={"document": d.document(heading="Again")})
    manager.patch(d.url(dashboard_id), json={"audience": "workspace"})
    manager.delete(d.url(dashboard_id))

    rows = d.audit_rows(db, ws)

    assert [row[0] for row in rows] == [audit.DASHBOARD_MADE, audit.VERSION_SAVED, audit.DASHBOARD_CHANGED,
                                        audit.DASHBOARD_DELETED]
    assert {row[1] for row in rows} == {dashboard_id}
    made, saved = rows[0][3], rows[1][3]
    assert made["audience"] == "managers" and made["made_by_auto"] is False
    assert [item["status"] for item in made["versions"]] == [PAGE_SHOWN]
    assert [item["status"] for item in saved["versions"]] == [PAGE_REPLACED, PAGE_SHOWN]
    assert rows[3][3] == {"versions_deleted": 2}
    for row in rows:
        written = json.dumps(row[3])
        assert "createSurface" not in written and "components" not in written and "board.stats" not in written
