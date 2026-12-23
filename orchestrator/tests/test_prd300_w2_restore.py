"""PRD-300 Wave 2 (US-204): one version read, and going back to an older one.

* ``GET …/versions/{version_id}`` answers the history's row of that version and its ``document``.
* ``POST …/versions/{version_id}/restore`` saves a ``replaced`` version's document as a new version, through the
  same act as any save: it is shown (the one shown before is replaced), its note kept, and its audit row "version
  saved" names the version it came from. Where changes need approval it waits, its row "version waiting".
* Any other status is 409 with a sentence: the one shown, one that waits, one refused, one withdrawn.
* A version of another dashboard, or no version at all, is 404; so is another workspace's dashboard.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import copy

import pytest

from config import config
from core.models.module_host import PAGE_REFUSED, PAGE_REPLACED, PAGE_SHOWN, PAGE_WAITING, PAGE_WITHDRAWN
from services.a2ui_pages.document import dashboard_surface_id
from services.dashboards import audit, restore
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_w2_server as s

FIRST, SECOND = d.document(heading="First"), d.document(heading="Second")
ROW_KEYS = {"version", "status", "note", "created_at", "by_you", "saved_by_name", "can_restore", "document"}


def _session(test_engine, monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "true")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    return h.savepoint_session(test_engine)


@pytest.fixture
def db(test_engine, monkeypatch):
    session, finish = _session(test_engine, monkeypatch, "local")
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def manager(db, owner):
    return d.client_factory(db)(owner[0])


def _stored(document, dashboard_id):
    expected = copy.deepcopy(document)
    expected["createSurface"]["surfaceId"] = dashboard_surface_id(dashboard_id)
    return expected


def _two_versions(manager):
    """A dashboard whose first version was replaced by a second: ``(dashboard id, {status: version id})``."""
    dashboard_id = d.make_one(manager, document=FIRST, note="First cut")["dashboard"]["id"]
    assert manager.put(d.url(dashboard_id, "/version"), json={"document": SECOND}).status_code == 200
    listed = manager.get(d.url(dashboard_id, "/versions")).json()["versions"]
    return dashboard_id, {item["status"]: item["version"] for item in listed}


def test_one_version_is_its_history_row_and_its_document(db, ws, owner, manager):
    dashboard_id, versions = _two_versions(manager)

    answer = manager.get(d.url(dashboard_id, f"/versions/{versions[PAGE_REPLACED]}"))

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert set(body) == ROW_KEYS
    assert (body["version"], body["status"], body["note"], body["by_you"]) == (
        versions[PAGE_REPLACED], PAGE_REPLACED, "First cut", True)
    assert (body["saved_by_name"], body["can_restore"]) == (s.username_of(db, owner[1]), True)
    assert body["document"] == _stored(FIRST, dashboard_id)


def test_going_back_saves_the_old_document_as_a_new_version_and_names_where_it_came_from(db, ws, manager):
    dashboard_id, versions = _two_versions(manager)

    answer = manager.post(d.url(dashboard_id, f"/versions/{versions[PAGE_REPLACED]}/restore"),
                          json={"note": "Back to the first"})

    assert answer.status_code == 200, answer.text
    assert answer.json()["document"] == _stored(FIRST, dashboard_id)
    assert "messages" not in answer.json() and "refreshed_at" not in answer.json()
    listed = manager.get(d.url(dashboard_id, "/versions")).json()["versions"]
    assert [(item["status"], item["note"]) for item in listed] == [
        (PAGE_SHOWN, "Back to the first"), (PAGE_REPLACED, None), (PAGE_REPLACED, "First cut")]
    action, resource_id, _name, details = d.audit_rows(db, ws)[-1]
    assert (action, resource_id) == (audit.VERSION_SAVED, dashboard_id)
    assert details[audit.RESTORED_FROM] == versions[PAGE_REPLACED]
    assert [item["status"] for item in details["versions"]] == [PAGE_REPLACED, PAGE_SHOWN]


def test_going_back_takes_no_body(manager):
    dashboard_id, versions = _two_versions(manager)

    answer = manager.post(d.url(dashboard_id, f"/versions/{versions[PAGE_REPLACED]}/restore"))

    assert answer.status_code == 200, answer.text


def test_the_version_shown_now_cannot_be_gone_back_to(db, ws, manager):
    dashboard_id, versions = _two_versions(manager)
    before = s.stored_counts(db, ws)

    answer = manager.post(d.url(dashboard_id, f"/versions/{versions[PAGE_SHOWN]}/restore"), json={})

    assert (answer.status_code, answer.json()["detail"]) == (409, restore.not_replaced(PAGE_SHOWN))
    assert s.stored_counts(db, ws) == before


@pytest.mark.parametrize("version", ["not-an-id", d.NO_SUCH_ID])
def test_no_such_version_is_404(manager, version):
    dashboard_id, _ = _two_versions(manager)

    for answer in (manager.get(d.url(dashboard_id, f"/versions/{version}")),
                   manager.post(d.url(dashboard_id, f"/versions/{version}/restore"))):
        assert (answer.status_code, answer.json()["detail"]) == (404, restore.NO_VERSION)


def test_a_version_of_another_dashboard_is_404(manager):
    dashboard_id, _ = _two_versions(manager)
    _, others = _two_versions(manager)

    answer = manager.post(d.url(dashboard_id, f"/versions/{others[PAGE_REPLACED]}/restore"))

    assert (answer.status_code, answer.json()["detail"]) == (404, restore.NO_VERSION)


def test_another_workspaces_dashboard_and_version_are_404(db, manager):
    dashboard_id, versions = _two_versions(manager)
    stranger_ws = h.workspace(db)
    stranger = d.client_factory(db)(h.member(db, stranger_ws, "owner")[0])

    tail = f"/versions/{versions[PAGE_REPLACED]}"
    assert stranger.get(d.url(dashboard_id, tail)).status_code == 404
    assert stranger.post(d.url(dashboard_id, tail + "/restore")).status_code == 404
    assert len(manager.get(d.url(dashboard_id, "/versions")).json()["versions"]) == 2


def test_every_status_but_replaced_has_its_own_sentence():
    sentences = {status: restore.not_replaced(status)
                 for status in (PAGE_SHOWN, PAGE_WAITING, PAGE_REFUSED, PAGE_WITHDRAWN)}
    assert len(set(sentences.values())) == 4
    opening = "Only a version that was shown and then replaced"
    assert all(sentence.startswith(opening) for sentence in sentences.values())
    assert all("—" not in sentence for sentence in sentences.values())


# --------------------------------------------------------------------------- where changes need approval


@pytest.fixture
def approval(test_engine, monkeypatch):
    session, finish = _session(test_engine, monkeypatch, "enterprise")
    ws = h.workspace(session)
    author, approver = h.member(session, ws, "owner"), h.member(session, ws, "admin")
    make = d.client_factory(session)
    yield session, ws, make(author[0]), make(approver[0])
    finish()


def _decide(client, dashboard_id, version, decision):
    answer = client.post(d.url(dashboard_id, f"/versions/{version}/{decision}"))
    assert answer.status_code == 200, answer.text
    return answer.json()


def _shown_twice(author, approver):
    """Two versions shown one after the other: the first replaced. ``(dashboard id, first version id)``."""
    made = d.make_one(author, document=FIRST)
    dashboard_id, first = made["dashboard"]["id"], made["waiting"]["version"]
    _decide(approver, dashboard_id, first, "approve")
    second = author.put(d.url(dashboard_id, "/version"), json={"document": SECOND}).json()["waiting"]["version"]
    _decide(approver, dashboard_id, second, "approve")
    return dashboard_id, first


def test_where_changes_need_approval_going_back_waits(approval):
    db, ws, author, approver = approval
    dashboard_id, first = _shown_twice(author, approver)

    answer = author.post(d.url(dashboard_id, f"/versions/{first}/restore"))

    assert answer.status_code == 200, answer.text
    assert answer.json()["waiting"]["by_you"] is True
    action, _id, _name, details = d.audit_rows(db, ws)[-1]
    assert (action, details[audit.RESTORED_FROM]) == (audit.VERSION_WAITING, first)


@pytest.mark.parametrize("status", [PAGE_WAITING, PAGE_REFUSED, PAGE_WITHDRAWN])
def test_a_version_that_was_never_shown_cannot_be_gone_back_to(approval, status):
    db, ws, author, approver = approval
    made = d.make_one(author, document=FIRST)
    dashboard_id, version = made["dashboard"]["id"], made["waiting"]["version"]
    if status == PAGE_REFUSED:
        _decide(approver, dashboard_id, version, "refuse")
    if status == PAGE_WITHDRAWN:
        assert author.put(d.url(dashboard_id, "/version"), json={"document": SECOND}).status_code == 200
    before = s.stored_counts(db, ws)

    answer = approver.post(d.url(dashboard_id, f"/versions/{version}/restore"))

    assert (answer.status_code, answer.json()["detail"]) == (409, restore.not_replaced(status))
    assert s.stored_counts(db, ws) == before
