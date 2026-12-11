"""PRD-288 Wave 3 (§11.6, D42): approval of a workspace's version of a page, where the edition says page changes
need approval (``page_changes_need_approval``: the enterprise edition).

The edition is switched the way the editions read it, by ``config.AUTH_EDITION`` (``monkeypatch``, put back after),
and the code asks the capability, never the name.

* A saved version waits: everyone still sees what was shown, and only a manager is told that one waits
  (``by_you`` for its author).
* Its author cannot approve it (403) but may refuse it, which withdraws it; another manager approves it and it is
  shown, with who decided and when; refusing drops it; a second save withdraws the one that waits.
* The approver compares what is shown now with the version that waits (``against=waiting``).
* A version id that is not the one that waits, or is no id at all, is 404.
* Here a page is changed by a person: a manager's call with no person behind it saves nothing and does not go
  back to the default (403). A waiting version with no recorded author is never approved (409), by anyone, and
  may be refused.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the request context stands in
for the caller.
"""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text

from config import config
from core import editions
from core.models.module_host import PAGE_REFUSED, PAGE_REPLACED, PAGE_SHOWN, PAGE_WAITING, PAGE_WITHDRAWN
from services.page_documents import store
from services.module_host import entitlement, module_pages
from services.module_host.entitlement import ProviderRegistry
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p

OURS = p.list_page(columns=("summary", "status"), heading="Our incidents")
LATER = p.list_page(heading="Every incident")


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def client_for(db):
    return p.client_factory(db)


@pytest.fixture
def author(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def approver(db, ws):
    return h.member(db, ws, "admin")


@pytest.fixture
def mid(db, ws, author):
    return p.install_on(db, ws, author[1])


def _rows(db, ws, mid):
    db.expire_all()
    return store.history(db, store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE))


def _save(client, mid, document=OURS, note=None):
    body = {"document": document} if note is None else {"document": document, "note": note}
    answer = client.put(p.page_url(mid, tail="/version"), json=body)
    assert answer.status_code == 200, answer.text
    return answer.json()


def _decide(client, mid, version, decision):
    return client.post(p.page_url(mid, tail=f"/versions/{version}/{decision}"))


def test_the_capability_is_on_here_and_the_code_reads_it(db):
    assert editions.current().page_changes_need_approval is True
    assert [name for name in editions.KNOWN_EDITIONS
            if editions.capabilities_for(name).page_changes_need_approval] == ["enterprise"]


def test_a_saved_version_waits_and_everyone_still_sees_what_was_shown(db, ws, mid, client_for, author, approver):
    saved = _save(client_for(author[0]), mid, note="Fewer columns")

    assert saved["needs_approval"] is True
    assert (saved["source"], saved["document"]) == ("default", p.served(p.list_page(), mid))
    waiting = saved["waiting"]
    assert set(waiting) == {"version", "by_you", "created_at", "note"}
    assert (waiting["by_you"], waiting["note"]) == (True, "Fewer columns")
    assert uuid.UUID(waiting["version"]) == _rows(db, ws, mid)[0].id

    viewer = client_for(h.member(db, ws, "viewer")[0]).get(p.page_url(mid)).json()
    assert (viewer["source"], viewer["document"], viewer["waiting"]) == ("default", p.served(p.list_page(), mid), None)
    other = client_for(approver[0]).get(p.page_url(mid)).json()
    assert other["waiting"]["by_you"] is False and other["waiting"]["version"] == waiting["version"]
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_WAITING]


def test_the_author_cannot_approve_and_another_manager_does(db, ws, mid, client_for, author, approver):
    version = _save(client_for(author[0]), mid)["waiting"]["version"]

    own = _decide(client_for(author[0]), mid, version, "approve")
    assert (own.status_code, own.json()["detail"]) == (403, module_pages.OWN_VERSION)

    approved = _decide(client_for(approver[0]), mid, version, "approve")
    assert approved.status_code == 200, approved.text
    assert (approved.json()["source"], approved.json()["document"], approved.json()["waiting"]) == (
        "workspace", p.served(OURS, mid), None)
    seen = client_for(h.member(db, ws, "viewer")[0]).get(p.page_url(mid)).json()
    assert (seen["source"], seen["document"]) == ("workspace", p.served(OURS, mid))
    (row,) = _rows(db, ws, mid)
    assert (row.status, row.created_by, row.decided_by) == (PAGE_SHOWN, author[1], approver[1])
    assert row.decided_at is not None


def test_the_author_may_refuse_their_own_waiting_version_and_it_is_dropped(db, ws, mid, client_for, author):
    client = client_for(author[0])
    version = _save(client, mid)["waiting"]["version"]

    own = _decide(client, mid, version, "approve")
    assert (own.status_code, own.json()["detail"]) == (403, module_pages.OWN_VERSION)
    refused = _decide(client, mid, version, "refuse")

    assert refused.status_code == 200, refused.text
    assert (refused.json()["source"], refused.json()["waiting"]) == ("default", None)
    (row,) = _rows(db, ws, mid)
    assert (row.status, row.created_by, row.decided_by) == (PAGE_REFUSED, author[1], author[1])


def test_approving_replaces_the_version_shown_before(db, ws, mid, client_for, author, approver):
    first = _save(client_for(author[0]), mid)["waiting"]["version"]
    assert _decide(client_for(approver[0]), mid, first, "approve").status_code == 200
    second = _save(client_for(author[0]), mid, LATER)

    assert (second["source"], second["document"]) == ("workspace", p.served(OURS, mid))
    assert _decide(client_for(approver[0]), mid, second["waiting"]["version"], "approve").status_code == 200

    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_REPLACED, PAGE_SHOWN]
    assert client_for(author[0]).get(p.page_url(mid)).json()["document"] == p.served(LATER, mid)


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_a_version_that_waits_is_saved_by_a_person(db, ws, mid, role):
    nobody = module_pages.PageCaller(workspace_id=ws, user_id=None, role=role)

    with pytest.raises(module_pages.PageProblem) as refused:
        module_pages.save_page_version(db, nobody, mid, p.LIST_PAGE, OURS, None)

    assert (refused.value.status, refused.value.message) == (403, module_pages.NO_PERSON_CHANGES)
    assert _rows(db, ws, mid) == ()


def test_back_to_the_default_is_made_by_a_person_too(db, ws, mid, client_for, author, approver):
    version = _save(client_for(author[0]), mid)["waiting"]["version"]
    assert _decide(client_for(approver[0]), mid, version, "approve").status_code == 200
    nobody = module_pages.PageCaller(workspace_id=ws, user_id=None, role="owner")

    with pytest.raises(module_pages.PageProblem) as refused:
        module_pages.page_back_to_default(db, nobody, mid, p.LIST_PAGE)

    assert (refused.value.status, refused.value.message) == (403, module_pages.NO_PERSON_CHANGES)
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_SHOWN]


def test_a_waiting_version_with_no_recorded_author_is_refused_but_never_approved(db, ws, mid, client_for, author,
                                                                                 approver):
    key = store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE)
    version = str(store.add_row(db, key, document=OURS, default_digest="0" * 64, status=PAGE_WAITING, note=None,
                                created_by=None).id)
    db.commit()

    for person in (author, approver):
        answer = _decide(client_for(person[0]), mid, version, "approve")
        assert (answer.status_code, answer.json()["detail"]) == (409, module_pages.NO_KNOWN_AUTHOR)
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_WAITING]

    refused = _decide(client_for(approver[0]), mid, version, "refuse")
    assert refused.status_code == 200, refused.text
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_REFUSED]


def test_refusing_drops_the_version_that_waits(db, ws, mid, client_for, author, approver):
    version = _save(client_for(author[0]), mid)["waiting"]["version"]

    refused = _decide(client_for(approver[0]), mid, version, "refuse")

    assert refused.status_code == 200
    assert (refused.json()["source"], refused.json()["waiting"]) == ("default", None)
    (row,) = _rows(db, ws, mid)
    assert (row.status, row.decided_by) == (PAGE_REFUSED, approver[1])


def test_a_second_save_replaces_the_version_that_waits(db, ws, mid, client_for, author):
    client = client_for(author[0])
    first = _save(client, mid)["waiting"]["version"]
    second = _save(client, mid, LATER)["waiting"]["version"]

    assert first != second
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_WITHDRAWN, PAGE_WAITING]
    assert _decide(client, mid, first, "refuse").status_code == 404


def test_the_approver_compares_what_is_shown_with_the_version_that_waits(db, ws, mid, client_for, author,
                                                                         approver):
    _save(client_for(author[0]), mid)

    body = client_for(approver[0]).get(p.page_url(mid, tail="/compare"), params={"against": "waiting"}).json()

    assert body["left"] == {"name": "default", "document": p.served(p.list_page(), mid)}
    assert body["right"] == {"name": "waiting", "document": p.served(OURS, mid)}
    assert body["changes"]


@pytest.mark.parametrize("version", [str(uuid.uuid4()), "not-a-version"])
def test_a_version_that_is_not_the_one_that_waits_is_404(db, ws, mid, client_for, author, approver, version):
    _save(client_for(author[0]), mid)

    answer = _decide(client_for(approver[0]), mid, version, "approve")

    assert (answer.status_code, answer.json()["detail"]) == (404, module_pages.NOT_THE_WAITING)
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_WAITING]


def test_only_a_manager_answers_a_version(db, ws, mid, client_for, author):
    version = _save(client_for(author[0]), mid)["waiting"]["version"]

    editor = _decide(client_for(h.member(db, ws, "editor")[0]), mid, version, "approve")
    assert editor.status_code == 403
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_WAITING]


def test_back_to_the_default_withdraws_a_waiting_version_too(db, ws, mid, client_for, author, approver):
    version = _save(client_for(author[0]), mid)["waiting"]["version"]
    assert _decide(client_for(approver[0]), mid, version, "approve").status_code == 200
    _save(client_for(author[0]), mid, LATER)

    back = client_for(approver[0]).delete(p.page_url(mid, tail="/version"))

    assert back.status_code == 200
    assert (back.json()["source"], back.json()["waiting"]) == ("default", None)
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_WITHDRAWN, PAGE_WITHDRAWN]


def test_each_answer_leaves_one_audit_row_without_the_document(db, ws, mid, client_for, author, approver):
    version = _save(client_for(author[0]), mid)["waiting"]["version"]
    _decide(client_for(approver[0]), mid, version, "approve")

    rows = db.execute(text(
        "SELECT action, details::text FROM audit_logs WHERE workspace_id = CAST(:ws AS uuid) AND resource_id = :mid "
        "AND action LIKE 'module:page%' ORDER BY id"), {"ws": str(ws), "mid": mid}).all()
    assert [action for action, _ in rows] == [module_pages.PAGE_WAITS, module_pages.PAGE_APPROVED]
    assert all("Our incidents" not in details and "components" not in details for _, details in rows)
