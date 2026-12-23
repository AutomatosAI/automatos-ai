"""PRD-300 §5.13: a change made from a version that is no longer the newest is refused, never stored over it.

* The read answers ``shown_version``, the shown version's id.
* A save or a restore that names ``base_version``:
  * is stored while that version is still the one shown;
  * is refused with 409, naming who saved since, once someone saved a newer one, and stores nothing.
* Where changes need approval, a save never withdraws another's waiting version (a person's, a key's or an agent's),
  whether or not it names a base: 409, and it keeps waiting. One's own waiting version is replaced, as before, a
  key's by that key too.
* A save that names no base is stored as before.
* The tools give and take the same field. A draft handed over for a dashboard that exists names the version it was
  made from: the one the model read, else the one shown now; a draft of a new dashboard names none.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from config import config
from core.models.module_host import PAGE_SHOWN, PAGE_WAITING, PAGE_WITHDRAWN
from modules.tools.discovery import dashboard_reads
from modules.tools.discovery.handlers_dashboards import base_version_of, based
from services.dashboards import access, base_version, tool_parameters
from services.page_documents import store
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f

NEWER = d.document(heading="Shop, the newer cut")
MINE = d.document(heading="Shop, my cut")


@pytest.fixture
def local_db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def approval_db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "true")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _two_managers(db):
    ws = h.workspace(db)
    client_for = d.client_factory(db)
    return ws, client_for(h.member(db, ws, "owner")[0]), client_for(h.member(db, ws, "admin")[0])


def _rows(db, ws, dashboard_id):
    db.expire_all()
    return [(str(row.id), row.status) for row in store.history(db, access.dashboard_key(ws, dashboard_id))]


def _save(client, dashboard_id, document, base=None):
    body = {"document": document, **({"base_version": base} if base is not None else {})}
    return client.put(d.url(dashboard_id, "/version"), json=body)


def test_the_read_answers_the_shown_version(local_db):
    ws, owner, _ = _two_managers(local_db)
    made = d.make_one(owner)
    shown = [row for row, status in _rows(local_db, ws, made["dashboard"]["id"]) if status == PAGE_SHOWN]
    assert made["shown_version"] == shown[0]
    assert owner.get(d.url(made["dashboard"]["id"])).json()["shown_version"] == shown[0]


def test_a_save_from_the_shown_version_is_stored(local_db):
    _, owner, _ = _two_managers(local_db)
    made = d.make_one(owner)
    saved = _save(owner, made["dashboard"]["id"], MINE, made["shown_version"])
    assert saved.status_code == 200, saved.text
    assert saved.json()["shown_version"] != made["shown_version"]


def test_a_save_made_before_someone_saved_is_refused_and_stores_nothing(local_db):
    ws, owner, admin = _two_managers(local_db)
    made = d.make_one(owner)
    dashboard_id, started_from = made["dashboard"]["id"], made["shown_version"]
    theirs = _save(admin, dashboard_id, NEWER, started_from)
    assert theirs.status_code == 200
    before = _rows(local_db, ws, dashboard_id)

    late = _save(owner, dashboard_id, MINE, started_from)

    assert late.status_code == 409
    assert "saved a newer version of this dashboard" in late.json()["detail"]
    assert _rows(local_db, ws, dashboard_id) == before
    assert owner.get(d.url(dashboard_id)).json()["shown_version"] == theirs.json()["shown_version"]


def test_a_save_that_names_no_base_is_stored_as_before(local_db):
    _, owner, admin = _two_managers(local_db)
    made = d.make_one(owner)
    assert _save(admin, made["dashboard"]["id"], NEWER).status_code == 200
    assert _save(owner, made["dashboard"]["id"], MINE).status_code == 200


def test_a_base_that_is_no_version_is_refused(local_db):
    _, owner, _ = _two_managers(local_db)
    made = d.make_one(owner)
    answer = _save(owner, made["dashboard"]["id"], MINE, "not-a-version")
    assert (answer.status_code, answer.json()["detail"]) == (409, base_version.NOT_A_VERSION)


def test_going_back_checks_the_version_it_was_chosen_from(local_db):
    ws, owner, admin = _two_managers(local_db)
    made = d.make_one(owner)
    dashboard_id, first = made["dashboard"]["id"], made["shown_version"]
    second = _save(owner, dashboard_id, NEWER, first).json()["shown_version"]
    restore = d.url(dashboard_id, f"/versions/{first}/restore")
    assert _save(admin, dashboard_id, MINE, second).status_code == 200

    stale = owner.post(restore, json={"base_version": second})
    assert stale.status_code == 409 and "saved a newer version" in stale.json()["detail"]

    third = owner.get(d.url(dashboard_id)).json()["shown_version"]
    assert owner.post(restore, json={"base_version": third}).status_code == 200


def test_a_save_never_withdraws_another_persons_waiting_version(approval_db):
    ws, owner, admin = _two_managers(approval_db)
    made = d.make_one(owner)
    dashboard_id = made["dashboard"]["id"]
    waiting = made["waiting"]["version"]
    assert admin.post(d.url(dashboard_id, f"/versions/{waiting}/approve")).status_code == 200
    shown = admin.get(d.url(dashboard_id)).json()["shown_version"]
    owners = _save(owner, dashboard_id, NEWER, shown)
    assert owners.status_code == 200 and owners.json()["waiting"] is not None

    refused = _save(admin, dashboard_id, MINE, shown)

    assert refused.status_code == 409
    assert "waits for approval. Approve it or refuse it first" in refused.json()["detail"]
    statuses = dict(_rows(approval_db, ws, dashboard_id))
    assert statuses[owners.json()["waiting"]["version"]] == PAGE_WAITING


def test_ones_own_waiting_version_is_replaced(approval_db):
    ws, owner, admin = _two_managers(approval_db)
    made = d.make_one(owner)
    dashboard_id = made["dashboard"]["id"]
    assert admin.post(d.url(dashboard_id, f"/versions/{made['waiting']['version']}/approve")).status_code == 200
    shown = owner.get(d.url(dashboard_id)).json()["shown_version"]
    first = _save(owner, dashboard_id, NEWER, shown).json()["waiting"]["version"]

    again = _save(owner, dashboard_id, MINE, shown)

    assert again.status_code == 200, again.text
    assert dict(_rows(approval_db, ws, dashboard_id))[first] == PAGE_WITHDRAWN


KEY_SCOPES = ("dashboards:read", "dashboards:write")


def _another_key(ws):
    """A second server key of the workspace: its own id, as ``core.auth.hybrid`` names each key ``sdk:<its id>``
    (``h.server_key`` gives every key the same one)."""
    from core.auth.dependencies import RequestContext, UserContext

    user = UserContext(id=f"sdk:{uuid.uuid4()}", email=None, system_role="service")
    return RequestContext(workspace_id=ws, user=user, auth_type="sdk_key", api_key_id=str(uuid.uuid4()))


def _approved_by_key(db, ws, owner):
    """A dashboard a server key made and the owner approved: the key's client, its id and its shown version. The key
    is another admin's, who is answerable for what it saves (23 Dec 2026), so the owner may approve it."""
    key = d.client_factory(db)(d.key_made_by(db, ws, h.member(db, ws, "admin")[1]), KEY_SCOPES)
    made = d.make_one(key)
    dashboard_id = made["dashboard"]["id"]
    assert owner.post(d.url(dashboard_id, f"/versions/{made['waiting']['version']}/approve")).status_code == 200
    return key, dashboard_id, owner.get(d.url(dashboard_id)).json()["shown_version"]


def test_a_key_replaces_its_own_waiting_version(approval_db):
    ws, owner, _ = _two_managers(approval_db)
    key, dashboard_id, shown = _approved_by_key(approval_db, ws, owner)
    first = _save(key, dashboard_id, NEWER, shown).json()["waiting"]["version"]

    again = _save(key, dashboard_id, MINE, shown)

    assert again.status_code == 200, again.text
    assert dict(_rows(approval_db, ws, dashboard_id))[first] == PAGE_WITHDRAWN


def test_another_keys_waiting_version_is_not_withdrawn(approval_db):
    ws, owner, _ = _two_managers(approval_db)
    key, dashboard_id, shown = _approved_by_key(approval_db, ws, owner)
    first = _save(key, dashboard_id, NEWER, shown).json()["waiting"]["version"]
    other = d.client_factory(approval_db)(_another_key(ws), KEY_SCOPES)

    for client in (other, owner):
        refused = _save(client, dashboard_id, MINE, shown)
        assert refused.status_code == 409 and "waits for approval" in refused.json()["detail"]
    assert dict(_rows(approval_db, ws, dashboard_id))[first] == PAGE_WAITING


def test_a_save_with_no_base_never_withdraws_another_persons_first_version(approval_db):
    ws, owner, admin = _two_managers(approval_db)
    made = d.make_one(owner)
    dashboard_id, waiting = made["dashboard"]["id"], made["waiting"]["version"]
    assert made["shown_version"] is None

    refused = _save(admin, dashboard_id, MINE)

    assert refused.status_code == 409 and "waits for approval" in refused.json()["detail"]
    assert _rows(approval_db, ws, dashboard_id) == [(waiting, PAGE_WAITING)]


def test_the_tools_give_and_take_the_base_version():
    save = tool_parameters.save_parameters()["properties"]
    restore = tool_parameters.restore_parameters()["properties"]
    assert save["base_version"]["description"] == restore["base_version"]["description"]
    assert "shown_version" in save["base_version"]["description"]
    assert base_version_of({"base_version": " v-3 "}) == "v-3"
    assert base_version_of({"base_version": ""}) is None and base_version_of({}) is None
    read = {"dashboard": {}, "can_change": True, "needs_approval": False, "waiting": None, "document": d.document(),
            "shown_version": "v-3"}
    assert dashboard_reads.dashboard_answer(read, 0)["shown_version"] == "v-3"


def test_a_draft_handed_over_names_the_version_it_was_made_from(local_db):
    ws, owner, _ = _two_managers(local_db)
    made = d.make_one(owner)
    dashboard_id, shown = made["dashboard"]["id"], made["shown_version"]
    caller = SimpleNamespace(workspace_id=ws)
    draft = {"title": "Shop", "described_as": None, "document": MINE, "dashboard_id": dashboard_id}

    assert based(local_db, caller, draft, {"base_version": " v-read "})["base_version"] == "v-read"
    assert based(local_db, caller, draft, {})["base_version"] == shown
    new = {**draft, "dashboard_id": None}
    assert based(local_db, caller, new, {"base_version": "v-read"}) == new


def test_the_draft_tools_take_the_version_read():
    for parameters in (tool_parameters.draft_parameters(), tool_parameters.change_parameters(),
                       tool_parameters.compose_parameters()):
        said = parameters["properties"]["base_version"]["description"]
        assert said == tool_parameters.DRAFT_BASE_WORDS and "shown_version" in said
