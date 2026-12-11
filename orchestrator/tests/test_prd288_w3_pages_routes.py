"""PRD-288 Wave 3 (§11.6, D41): a module's described page and a workspace's own version of it, over HTTP, on an
edition where page changes need no approval (local).

* The default is served to a viewer and to a manager, with the flags §11.6 lists; only the manager may change it.
* A version a manager saves is shown to everyone at once, and ``source`` says so. A viewer and an editor cannot
  save. Each refusal of a save: an unknown module or page, the module off or read-only, a locked page, a document
  off the format (one that smuggles ``types``, ``permissions`` or ``actions``, in the message, its createSurface or
  a component), a lock (the ``app_automatos_page`` extension), a note that is too long. Since PRD-300 Wave 2 every
  page is an A2UI message, answered with core's surface id (``p.served``).
* Back to the default withdraws the version, and every row of the history is kept with its status.
* An upgrade with a changed default leaves the workspace's version shown and sets ``newer_default``; one that makes
  the version unfit shows the default with ``stale`` set and keeps the row.
* A locked page (said explicitly, or by showing an evidence type) refuses a save and serves the default even when
  an older workspace row exists. A version that shows an evidence type is refused (409) unless the module's
  default says ``locked: false`` in its extension.
* Back to the default is refused while the module is off or read-only, and allowed on a page that became locked.
* A module whose stored page documents no longer read answers 404 with a sentence on its page routes.
* Compare's two forms; a second workspace sees only the default; the approval routes answer 404 here; a server key
  is refused on every route, before anything else.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the request context stands in
for the caller.
"""
from __future__ import annotations

import inspect

import pytest
from sqlalchemy import text

from api import module_pages as pages_api
from config import config
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.models.module_host import PAGE_REPLACED, PAGE_SHOWN, PAGE_WITHDRAWN
from services.module_host.errors import ManifestRefused
from services.a2ui_pages.catalogue import CATALOG_ID
from services.a2ui_pages.document import digest_of
from services.page_documents import store
from services.module_host import entitlement, module_pages, states, switching
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.packages import Actor, package_of
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p

ANSWER_KEYS = ["module", "page", "document", "source", "locked", "can_change", "needs_approval", "default_digest",
               "newer_default", "stale", "waiting", "catalogue"]
OURS = p.list_page(columns=("summary", "status"), heading="Our incidents")


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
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
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def mid(db, ws, owner):
    return p.install_on(db, ws, owner[1])


def _as(db, ws, role, client_for):
    return client_for(h.member(db, ws, role)[0])


def _rows(db, ws, mid, page_id=p.LIST_PAGE):
    db.expire_all()
    return store.history(db, store.PageKey(workspace_id=ws, owner_id=mid, page_id=page_id))


def _audit_actions(db, ws, mid):
    return [action for (action,) in db.execute(text(
        "SELECT action FROM audit_logs WHERE workspace_id = CAST(:ws AS uuid) AND resource_id = :mid "
        "AND action LIKE 'module:page%' ORDER BY id"), {"ws": str(ws), "mid": mid})]


# --------------------------------------------------------------------------- the routes' shape


def _route(method, path):
    return next(r for r in pages_api.router.routes if r.path == path and method in r.methods)


PAGE = "/api/modules/{module_id}/pages/{page_id}"
CHANGES = [("PUT", PAGE + "/version"), ("DELETE", PAGE + "/version"),
           ("POST", PAGE + "/versions/{version_id}/approve"), ("POST", PAGE + "/versions/{version_id}/refuse")]


def test_the_routes_are_plain_def_and_refuse_a_server_key_first():
    for route in pages_api.router.routes:
        assert not inspect.iscoroutinefunction(route.endpoint), route.endpoint.__name__
        assert route.dependencies[0].dependency is pages_api.refuse_server_key


def test_each_change_carries_exactly_one_gate_the_sweep_knows_and_reads_need_a_member():
    for method, path in CHANGES:
        markers = [getattr(d.dependency, PERMISSION_MARKER_ATTR, None) for d in _route(method, path).dependencies]
        assert [m for m in markers if m] == ["workspace:manage"], (method, path)
    assert getattr(_route("GET", PAGE).dependencies[1].dependency, PERMISSION_MARKER_ATTR) == "members:read"
    assert getattr(_route("GET", PAGE + "/compare").dependencies[1].dependency,
                   PERMISSION_MARKER_ATTR) == "workspace:manage"


# --------------------------------------------------------------------------- the default


def test_a_viewer_is_served_the_default_and_may_not_change_it(db, ws, mid, client_for):
    answer = _as(db, ws, "viewer", client_for).get(p.page_url(mid))

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert list(body) == ANSWER_KEYS
    assert body["module"] == mid
    assert body["page"] == {"id": p.LIST_PAGE, "path": "", "label": "Incidents",
                            "href": f"/m/acme/{mid.split('.', 1)[1]}"}
    assert body["document"] == p.served(p.list_page(), mid)
    assert (body["source"], body["locked"], body["can_change"], body["needs_approval"]) == ("default", False,
                                                                                            False, False)
    assert body["default_digest"] == digest_of(p.list_page())
    assert (body["newer_default"], body["stale"], body["waiting"]) == (False, None, None)
    assert body["catalogue"] == CATALOG_ID


def test_a_manager_is_served_the_default_and_may_change_it(db, ws, mid, client_for, owner):
    body = client_for(owner[0]).get(p.page_url(mid, p.ONE_PAGE)).json()

    assert body["document"] == p.served(p.one_page(), mid, p.ONE_PAGE) and body["source"] == "default"
    assert body["page"]["path"] == "incident" and body["page"]["href"].endswith("/incident")
    assert body["can_change"] is True and body["locked"] is False


def test_a_page_the_module_does_not_have_and_a_module_the_install_does_not_know_are_404(db, ws, mid, client_for,
                                                                                         owner):
    client = client_for(owner[0])
    assert client.get(p.page_url(mid, "nowhere")).status_code == 404
    assert client.get(p.page_url("acme.unknown")).status_code == 404
    assert client.put(p.page_url(mid, "nowhere", "/version"), json={"document": OURS}).status_code == 404


def test_a_module_that_is_not_on_shows_no_page(db, ws, owner, client_for):
    mid = h.module_id()
    p.store_package(db, Actor(workspace_id=ws, user_id=owner[1]), mid)
    answer = _as(db, ws, "viewer", client_for).get(p.page_url(mid))
    assert answer.status_code == 404


# --------------------------------------------------------------------------- saving


def test_a_version_a_manager_saves_is_shown_to_everyone_at_once(db, ws, mid, client_for, owner):
    saved = client_for(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": OURS, "note": "Fewer columns"})

    assert saved.status_code == 200, saved.text
    assert (saved.json()["source"], saved.json()["document"]) == ("workspace", p.served(OURS, mid))
    seen = _as(db, ws, "viewer", client_for).get(p.page_url(mid)).json()
    assert (seen["source"], seen["document"], seen["newer_default"]) == ("workspace", p.served(OURS, mid), False)
    assert seen["default_digest"] == digest_of(p.list_page())
    rows = _rows(db, ws, mid)
    assert [(row.status, row.note, row.created_by) for row in rows] == [(PAGE_SHOWN, "Fewer columns", owner[1])]
    assert rows[0].default_digest == digest_of(p.list_page())
    assert _audit_actions(db, ws, mid) == [module_pages.PAGE_SAVED]


@pytest.mark.parametrize("role", ["viewer", "editor"])
def test_a_viewer_and_an_editor_cannot_save(db, ws, mid, client_for, role):
    answer = _as(db, ws, role, client_for).put(p.page_url(mid, tail="/version"), json={"document": OURS})

    assert answer.status_code == 403
    assert _rows(db, ws, mid) == ()


def test_a_second_save_replaces_the_first_and_the_history_is_kept(db, ws, mid, client_for, owner):
    client = client_for(owner[0])
    second = p.list_page(heading="Every incident")
    assert client.put(p.page_url(mid, tail="/version"), json={"document": OURS}).status_code == 200
    assert client.put(p.page_url(mid, tail="/version"), json={"document": second}).status_code == 200

    rows = _rows(db, ws, mid)
    assert [row.status for row in rows] == [PAGE_REPLACED, PAGE_SHOWN]
    assert rows[0].decided_by == owner[1] and rows[0].decided_at is not None
    assert client.get(p.page_url(mid)).json()["document"] == p.served(second, mid)


def test_the_module_switched_off_refuses_a_save_with_the_reason(db, ws, mid, client_for, owner):
    after = switching.switch_off(db, Actor(workspace_id=ws, user_id=owner[1]), package_of(db, mid))
    assert after.on.value is False

    answer = client_for(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": OURS})

    assert answer.status_code == 409 and states.SWITCHED_OFF in answer.json()["detail"]
    assert _rows(db, ws, mid) == ()


def test_a_read_only_module_refuses_a_save_with_the_reason(db, ws, mid, client_for, owner, monkeypatch):
    ended = "The contract for this module has ended."
    registry = ProviderRegistry()
    registry.register_provider("contract", lambda session, workspace_id, manifest: Answer(
        allowed=True, read_only=True, reason=ended))
    monkeypatch.setattr(entitlement, "REGISTRY", registry)
    client = client_for(owner[0])

    assert client.get(p.page_url(mid)).json()["can_change"] is False
    answer = client.put(p.page_url(mid, tail="/version"), json={"document": OURS})
    assert answer.status_code == 409 and ended in answer.json()["detail"]


def _with_component_key(key, value):
    """OURS with ``key`` added to its list of incidents."""
    components = p.components_of(OURS)
    return p.page([*components[:2], {**components[2], key: value}])


def _with_create_key(key, value):
    """OURS with ``key`` added to its createSurface."""
    return {**OURS, "createSurface": {**OURS["createSurface"], key: value}}


SMUGGLED = [
    {**OURS, "types": [{"name": "secret", "fields": []}]},
    {**OURS, "permissions": [{"name": "everyone"}]},
    {**OURS, "actions": [{"name": "close", "type": "incident", "set": {"status": "open"}}]},
    _with_create_key("types", [{"name": "secret", "fields": []}]),
    _with_create_key("permissions", [{"name": "everyone"}]),
    _with_component_key("types", ["incident"]),
    _with_component_key("permissions", ["manage"]),
    _with_component_key("actions", [{"name": "close"}]),
]


@pytest.mark.parametrize("document", SMUGGLED, ids=["types", "permissions", "actions", "surface-types",
                                                    "surface-permissions", "component-types",
                                                    "component-permissions", "component-actions"])
def test_a_record_type_a_key_or_an_action_through_a_page_is_refused(db, ws, mid, client_for, owner, document):
    answer = client_for(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": document})

    assert answer.status_code == 422
    assert isinstance(answer.json()["detail"], str) and answer.json()["detail"]
    assert _rows(db, ws, mid) == ()


@pytest.mark.parametrize("document", [
    p.list_page(columns=("summary", "owner")),               # a field the type does not have
    p.page([]),                                               # no component
    "not a page",                                            # not a document at all
])
def test_a_document_that_does_not_fit_the_module_is_422_with_its_sentence(db, ws, mid, client_for, owner,
                                                                          document):
    answer = client_for(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": document})

    assert answer.status_code == 422 and isinstance(answer.json()["detail"], str)
    assert _rows(db, ws, mid) == ()


@pytest.mark.parametrize("locked", [True, False])
def test_a_workspace_cannot_lock_or_unlock_a_page(db, ws, mid, client_for, owner, locked):
    answer = client_for(owner[0]).put(p.page_url(mid, tail="/version"),
                                      json={"document": p.list_page(columns=("summary", "status"),
                                                                    heading="Our incidents", locked=locked)})

    assert (answer.status_code, answer.json()["detail"]) == (422, module_pages.LOCK_IN_VERSION)


def test_a_note_longer_than_500_characters_is_refused(db, ws, mid, client_for, owner):
    url = p.page_url(mid, tail="/version")
    client = client_for(owner[0])

    long_note = client.put(url, json={"document": OURS, "note": "x" * 501})
    assert long_note.status_code == 422 and "501" in long_note.json()["detail"]
    assert client.put(url, json={"document": OURS, "note": "x" * 500}).status_code == 200


def test_a_body_with_another_key_or_no_document_is_refused(db, ws, mid, client_for, owner):
    client = client_for(owner[0])
    url = p.page_url(mid, tail="/version")
    assert client.put(url, json={"document": OURS, "types": []}).status_code == 422
    assert client.put(url, json={"note": "only a note"}).status_code == 422
    assert _rows(db, ws, mid) == ()


# --------------------------------------------------------------------------- back to the default


def test_back_to_the_default_withdraws_the_version_and_keeps_it(db, ws, mid, client_for, owner):
    client = client_for(owner[0])
    client.put(p.page_url(mid, tail="/version"), json={"document": OURS})

    back = client.delete(p.page_url(mid, tail="/version"))

    assert back.status_code == 200
    assert (back.json()["source"], back.json()["document"]) == ("default", p.served(p.list_page(), mid))
    rows = _rows(db, ws, mid)
    assert [row.status for row in rows] == [PAGE_WITHDRAWN] and rows[0].decided_by == owner[1]
    assert _audit_actions(db, ws, mid) == [module_pages.PAGE_SAVED, module_pages.PAGE_TO_DEFAULT]


def test_back_to_the_default_is_refused_while_the_module_is_off(db, ws, mid, client_for, owner):
    client = client_for(owner[0])
    assert client.put(p.page_url(mid, tail="/version"), json={"document": OURS}).status_code == 200
    switching.switch_off(db, Actor(workspace_id=ws, user_id=owner[1]), package_of(db, mid))

    answer = client.delete(p.page_url(mid, tail="/version"))

    assert answer.status_code == 409 and states.SWITCHED_OFF in answer.json()["detail"]
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_SHOWN]


def test_back_to_the_default_is_refused_while_the_module_is_read_only(db, ws, mid, client_for, owner, monkeypatch):
    client = client_for(owner[0])
    assert client.put(p.page_url(mid, tail="/version"), json={"document": OURS}).status_code == 200
    ended = "The contract for this module has ended."
    registry = ProviderRegistry()
    registry.register_provider("contract", lambda session, workspace_id, manifest: Answer(
        allowed=True, read_only=True, reason=ended))
    monkeypatch.setattr(entitlement, "REGISTRY", registry)

    answer = client.delete(p.page_url(mid, tail="/version"))

    assert answer.status_code == 409 and ended in answer.json()["detail"]
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_SHOWN]


def test_only_a_manager_goes_back_to_the_default(db, ws, mid, client_for, owner):
    client_for(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": OURS})

    assert _as(db, ws, "editor", client_for).delete(p.page_url(mid, tail="/version")).status_code == 403
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_SHOWN]


# --------------------------------------------------------------------------- upgrades


def test_an_upgrade_leaves_the_version_shown_and_says_a_newer_default_exists(db, ws, mid, client_for, owner):
    client = client_for(owner[0])
    client.put(p.page_url(mid, tail="/version"), json={"document": OURS})
    newer = p.list_page(heading="Incidents, newest first")

    p.store_package(db, Actor(workspace_id=ws, user_id=None), mid, version="0.2.0", listed=newer)

    body = client.get(p.page_url(mid)).json()
    assert (body["source"], body["document"], body["newer_default"]) == ("workspace", p.served(OURS, mid), True)
    assert body["default_digest"] == digest_of(newer) and body["stale"] is None


def test_an_upgrade_that_makes_the_version_unfit_shows_the_default_and_keeps_the_row(db, ws, mid, client_for,
                                                                                    owner):
    client = client_for(owner[0])
    with_severity = p.list_page(columns=("summary", "severity"))
    assert client.put(p.page_url(mid, tail="/version"), json={"document": with_severity}).status_code == 200
    default_now = p.list_page(columns=("summary", "status"))

    p.store_package(db, Actor(workspace_id=ws, user_id=None), mid, version="0.2.0",
                    records=p.records_file(severity=False), listed=default_now)

    body = client.get(p.page_url(mid)).json()
    assert (body["source"], body["document"], body["newer_default"]) == ("default", p.served(default_now, mid), False)
    assert isinstance(body["stale"], str) and body["stale"]
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_SHOWN]


# --------------------------------------------------------------------------- locked pages


def _old_row(db, ws, mid):
    """A workspace row stored before the page was locked (as an older install could have)."""
    key = store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE)
    store.add_row(db, key, document=OURS, default_digest="0" * 64, status=PAGE_SHOWN, note=None, created_by=None)
    db.commit()


@pytest.mark.parametrize("package", [
    {"listed": p.list_page(locked=True)},           # the module says so
    {"records": p.records_file(evidence=True)},      # the page shows an evidence type and says nothing
], ids=["explicit", "evidence"])
def test_a_locked_page_refuses_a_save_and_serves_the_default(db, ws, owner, client_for, package):
    mid = p.install_on(db, ws, owner[1], **package)
    _old_row(db, ws, mid)
    client = client_for(owner[0])

    body = client.get(p.page_url(mid)).json()
    assert (body["source"], body["locked"], body["can_change"]) == ("default", True, False)
    assert body["document"] != p.served(OURS, mid) and body["stale"] is None

    answer = client.put(p.page_url(mid, tail="/version"), json={"document": OURS})
    assert answer.status_code == 409 and "locks" in answer.json()["detail"]
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_SHOWN]


def test_an_evidence_page_the_module_unlocks_can_be_changed(db, ws, owner, client_for):
    mid = p.install_on(db, ws, owner[1], records=p.records_file(evidence=True), listed=p.list_page(locked=False))

    body = client_for(owner[0]).get(p.page_url(mid)).json()
    assert (body["locked"], body["can_change"]) == (False, True)


def test_a_version_that_shows_an_evidence_type_is_refused_on_a_page_the_module_did_not_unlock(db, ws, owner,
                                                                                               client_for):
    mid = p.install_on(db, ws, owner[1], records=p.records_file(audit=True))
    client = client_for(owner[0])
    assert client.get(p.page_url(mid)).json()["locked"] is False

    answer = client.put(p.page_url(mid, tail="/version"), json={"document": p.with_audit_list(OURS)})

    assert answer.status_code == 409
    assert '"audit"' in answer.json()["detail"] and "only on a page the module unlocked" in answer.json()["detail"]
    assert _rows(db, ws, mid) == ()


def test_a_version_may_show_an_evidence_type_on_a_page_the_module_unlocked(db, ws, owner, client_for):
    mid = p.install_on(db, ws, owner[1], records=p.records_file(audit=True), listed=p.list_page(locked=False))
    ours = p.with_audit_list(OURS)

    answer = client_for(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": ours})

    assert answer.status_code == 200, answer.text
    assert (answer.json()["source"], answer.json()["document"]) == ("workspace", p.served(ours, mid))


def test_an_upgrade_that_takes_back_the_unlock_stops_showing_a_version_with_evidence(db, ws, owner, client_for):
    mid = p.install_on(db, ws, owner[1], records=p.records_file(audit=True), listed=p.list_page(locked=False))
    client = client_for(owner[0])
    ours = p.with_audit_list(OURS)
    assert client.put(p.page_url(mid, tail="/version"), json={"document": ours}).status_code == 200
    default_now = p.list_page()

    p.store_package(db, Actor(workspace_id=ws, user_id=None), mid, version="0.2.0",
                    records=p.records_file(audit=True), listed=default_now)

    body = client.get(p.page_url(mid)).json()
    assert (body["source"], body["document"], body["locked"]) == ("default", p.served(default_now, mid), False)
    assert '"audit"' in body["stale"]
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_SHOWN]


def test_a_page_that_became_locked_can_still_go_back_to_the_default(db, ws, owner, client_for):
    mid = p.install_on(db, ws, owner[1], listed=p.list_page(locked=True))
    _old_row(db, ws, mid)

    back = client_for(owner[0]).delete(p.page_url(mid, tail="/version"))

    assert back.status_code == 200, back.text
    assert [row.status for row in _rows(db, ws, mid)] == [PAGE_WITHDRAWN]


# --------------------------------------------------------------------------- a default that no longer reads


def test_a_module_whose_pages_no_longer_read_answers_404_with_a_sentence(db, ws, mid, client_for, owner,
                                                                          monkeypatch):
    def refuse(package):
        raise ManifestRefused("page", "The page document pages/incidents.json is not one this core reads.")

    monkeypatch.setattr(module_pages, "default_pages_for", refuse)
    client = client_for(owner[0])
    sentence = module_pages.PAGES_UNREADABLE.format(module=mid)

    for answer in (client.get(p.page_url(mid)),
                   client.put(p.page_url(mid, tail="/version"), json={"document": OURS}),
                   client.delete(p.page_url(mid, tail="/version"))):
        assert (answer.status_code, answer.json()["detail"]) == (404, sentence)
    assert _rows(db, ws, mid) == ()


# --------------------------------------------------------------------------- compare


def test_compare_with_the_default_needs_a_version_and_shows_both(db, ws, mid, client_for, owner):
    client = client_for(owner[0])
    url = p.page_url(mid, tail="/compare")
    assert client.get(url, params={"against": "default"}).status_code == 404

    client.put(p.page_url(mid, tail="/version"), json={"document": OURS})
    body = client.get(url, params={"against": "default"}).json()

    assert body["left"] == {"name": "default", "document": p.served(p.list_page(), mid)}
    assert body["right"] == {"name": "workspace", "document": p.served(OURS, mid)}
    assert isinstance(body["changes"], list) and body["changes"]
    assert {change["component"] for change in body["changes"]} >= {"title", "open"}


def test_compare_with_a_waiting_version_is_404_when_none_waits_and_422_for_another_word(db, ws, mid, client_for,
                                                                                         owner):
    client = client_for(owner[0])
    url = p.page_url(mid, tail="/compare")
    assert client.get(url, params={"against": "waiting"}).status_code == 404
    assert client.get(url, params={"against": "yesterday"}).status_code == 422
    assert client.get(url).status_code == 422


def test_only_a_manager_compares(db, ws, mid, client_for):
    answer = _as(db, ws, "viewer", client_for).get(p.page_url(mid, tail="/compare"), params={"against": "default"})
    assert answer.status_code == 403


# --------------------------------------------------------------------------- workspaces, approval, keys


def test_a_second_workspace_sees_only_the_default(db, ws, mid, client_for, owner):
    client_for(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": OURS})
    other = h.workspace(db)
    other_owner = h.member(db, other, "owner")
    p.install_on(db, other, other_owner[1], mid=mid)

    body = _as(db, other, "viewer", client_for).get(p.page_url(mid)).json()
    assert (body["source"], body["document"]) == ("default", p.served(p.list_page(), mid))
    assert _rows(db, other, mid) == ()


@pytest.mark.parametrize("decision", ["approve", "refuse"])
def test_the_approval_routes_answer_404_where_changes_need_no_approval(db, ws, mid, client_for, owner, decision):
    client = client_for(owner[0])
    saved = client.put(p.page_url(mid, tail="/version"), json={"document": OURS}).json()
    assert saved["needs_approval"] is False and saved["waiting"] is None
    version = str(_rows(db, ws, mid)[0].id)

    answer = client.post(p.page_url(mid, tail=f"/versions/{version}/{decision}"))
    assert (answer.status_code, answer.json()["detail"]) == (404, module_pages.NO_APPROVAL)


def test_a_server_key_is_refused_on_every_route(db, ws, mid, client_for):
    client = client_for(h.server_key(ws))
    version = "00000000-0000-0000-0000-000000000000"
    answers = [
        client.get(p.page_url(mid)),
        client.put(p.page_url(mid, tail="/version"), json={"document": OURS}),
        client.delete(p.page_url(mid, tail="/version")),
        client.get(p.page_url(mid, tail="/compare"), params={"against": "default"}),
        client.post(p.page_url(mid, tail=f"/versions/{version}/approve")),
        client.post(p.page_url(mid, tail=f"/versions/{version}/refuse")),
    ]
    assert [(a.status_code, a.json()["detail"]) for a in answers] == [(403, pages_api.SERVER_KEY_REFUSED)] * 6
    assert _rows(db, ws, mid) == ()
