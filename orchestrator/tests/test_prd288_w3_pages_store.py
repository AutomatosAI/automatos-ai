"""PRD-288 Wave 3 (§11.6, D41): the rows of ``page_documents`` (``services/described_pages/store.py``), and the page
functions called directly with a ``PageCaller``, as Auto's tools call them.

* A row is added, retired with who decided and when, and promoted; nothing is deleted, and the history keeps
  every row, oldest first.
* Every read is filtered by the workspace: the same page of the same module in another workspace has rows of its
  own, and a row id from one workspace is not found in another.
* The page's two live rows are read together, with and without a lock.
* At most one row is shown: a second shown row is refused by the unique index, as ``PageRaced``.
* The functions answer and refuse with ``PageProblem`` (status and sentence), and change nothing until the caller
  commits.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import uuid

import pytest

from config import config
from core.models.module_host import PAGE_REPLACED, PAGE_SHOWN, PAGE_WAITING, PAGE_WITHDRAWN
from services.described_pages import store
from services.module_host import entitlement, module_pages
from services.module_host.entitlement import ProviderRegistry
from services.module_host.module_pages import PageCaller, PageProblem
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p

OURS = p.list_page(columns=("summary", "status"), heading="Our incidents")
DIGEST = "a" * 64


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


def _key(ws, mid="acme.pages", page_id=p.LIST_PAGE):
    return store.PageKey(workspace_id=ws, owner_id=mid, page_id=page_id)


def _add(db, key, status=PAGE_SHOWN, created_by=None):
    return store.add_row(db, key, document=OURS, default_digest=DIGEST, status=status, note=None,
                         created_by=created_by)


# --------------------------------------------------------------------------- the store


def test_a_row_is_added_retired_and_kept_with_its_history(db, ws):
    who = h.person(db)[0]
    key = _key(ws)
    first = _add(db, key, created_by=who)
    assert (first.owner_kind, first.status, first.default_digest) == ("module", PAGE_SHOWN, DIGEST)

    store.retire(db, first, PAGE_REPLACED, decided_by=who)
    second = _add(db, key)
    db.commit()

    history = store.history(db, key)
    assert [row.id for row in history] == [first.id, second.id]
    assert [row.status for row in history] == [PAGE_REPLACED, PAGE_SHOWN]
    assert (history[0].decided_by, history[0].created_by) == (who, who)
    assert history[0].decided_at is not None and history[1].decided_at is None
    assert store.live_rows(db, key) == store.LiveRows(shown=second, waiting=None)


def test_a_waiting_row_is_promoted_after_the_shown_one_is_retired(db, ws):
    key = _key(ws)
    shown, waiting = _add(db, key), _add(db, key, status=PAGE_WAITING)
    assert store.locked_live_rows(db, key) == store.LiveRows(shown=shown, waiting=waiting)

    store.retire(db, shown, PAGE_REPLACED, decided_by=None)
    store.promote(db, key, waiting, decided_by=None)
    db.commit()

    assert store.live_rows(db, key) == store.LiveRows(shown=waiting, waiting=None)
    assert waiting.decided_at is not None


def test_every_read_is_filtered_by_the_workspace(db, ws):
    other = h.workspace(db)
    mine, theirs = _add(db, _key(ws)), _add(db, _key(other))
    db.commit()

    assert store.history(db, _key(ws)) == (mine,)
    assert store.history(db, _key(other)) == (theirs,)
    assert store.row_by_id(db, _key(ws), theirs.id) is None
    assert store.row_by_id(db, _key(ws), mine.id) is mine
    assert store.history(db, _key(ws, page_id=p.ONE_PAGE)) == ()


def test_a_second_shown_row_of_a_page_is_refused_by_the_unique_index(db, ws):
    key = _key(ws)
    _add(db, key)
    db.commit()

    with pytest.raises(store.PageRaced):
        _add(db, key)
    db.rollback()
    assert [row.status for row in store.history(db, key)] == [PAGE_SHOWN]


# --------------------------------------------------------------------------- the functions, as a tool calls them


@pytest.fixture
def module(db, ws):
    owner = h.member(db, ws, "owner")
    return p.install_on(db, ws, owner[1]), owner[1]


def test_a_caller_with_no_role_sees_no_page(db, ws, module):
    mid, _ = module
    with pytest.raises(PageProblem) as refused:
        module_pages.read_page(db, PageCaller(workspace_id=ws, user_id=None, role=None), mid, p.LIST_PAGE)
    assert refused.value.status == 404 and refused.value.message


def test_a_save_through_a_caller_changes_nothing_until_it_commits(db, ws, module):
    mid, owner_pk = module
    caller = PageCaller(workspace_id=ws, user_id=owner_pk, role="owner")

    answer = module_pages.save_page_version(db, caller, mid, p.LIST_PAGE, OURS, None)
    assert (answer["source"], answer["document"]) == ("workspace", OURS)
    db.rollback()

    assert store.history(db, _key(ws, mid)) == ()
    assert module_pages.read_page(db, caller, mid, p.LIST_PAGE)["source"] == "default"


@pytest.mark.parametrize("role, status", [("viewer", 403), ("editor", 403), (None, 403)])
def test_only_a_manager_saves_through_a_caller(db, ws, module, role, status):
    mid, _ = module
    with pytest.raises(PageProblem) as refused:
        module_pages.save_page_version(db, PageCaller(workspace_id=ws, user_id=None, role=role), mid,
                                       p.LIST_PAGE, OURS, None)
    assert (refused.value.status, refused.value.message) == (status, module_pages.NOT_A_MANAGER)


def test_back_to_the_default_withdraws_and_a_note_is_kept(db, ws, module):
    mid, owner_pk = module
    caller = PageCaller(workspace_id=ws, user_id=owner_pk, role="admin")
    module_pages.save_page_version(db, caller, mid, p.LIST_PAGE, OURS, "Our own")

    answer = module_pages.page_back_to_default(db, caller, mid, p.LIST_PAGE)

    assert answer["source"] == "default"
    (row,) = store.history(db, _key(ws, mid))
    assert (row.status, row.note, row.decided_by) == (PAGE_WITHDRAWN, "Our own", owner_pk)


def test_a_decision_where_none_is_needed_is_404(db, ws, module):
    mid, owner_pk = module
    caller = PageCaller(workspace_id=ws, user_id=owner_pk, role="owner")
    with pytest.raises(PageProblem) as refused:
        module_pages.decide_page_version(db, caller, mid, p.LIST_PAGE, uuid.uuid4(), True)
    assert (refused.value.status, refused.value.message) == (404, module_pages.NO_APPROVAL)
