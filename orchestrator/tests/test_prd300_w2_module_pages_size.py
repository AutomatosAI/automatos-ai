"""PRD-300 Wave 2 (US-220): a module's page the old format took never stops showing because of A2UI's size cap.

The old format, ``automatos-page/v1``, had no cap on a document's bytes (a package's size and a request's body
bounded it); an A2UI page written now is at most 64 KiB (§5.3 step 1). So:

* a workspace's version stored in the old format and over 64 KiB as A2UI is still shown as the workspace's version,
  and one that waits is still approved;
* a package that ships such a page in the old format is taken while the old format is, and every page of it is
  answered, also once it is stored and read again;
* a save in A2UI of the same size, and a package whose files arrive with such a page in A2UI, are still refused with
  the size sentence.

Real Postgres, rolled back at the end; the module is stored and switched on through the module host.
"""
from __future__ import annotations

from datetime import date

import pytest

from config import config
from core.models.module_host import PAGE_SHOWN, PAGE_WAITING
from services.a2ui_pages.catalogue import DOCUMENT_MAX_BYTES
from services.a2ui_pages.convert import from_page_v1
from services.a2ui_pages.document import digest_of
from services.a2ui_pages.envelope import TOO_LARGE
from services.marketplace_bundles.canonical import canonical_bytes
from services.module_host import entitlement, page_defaults
from services.module_host.entitlement import ProviderRegistry
from services.module_host.errors import ManifestRefused
from services.module_host.module_pages import DOCUMENT_WHERE
from services.module_host.packages import Actor
from services.module_host.page_defaults import WHERE_FILE
from services.module_host.page_format import module_surface_id
from services.page_documents import store
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p

# A day far ahead, so a package in the old format is still taken whenever this runs.
UNTIL = date(9999, 12, 31)
# Twelve paragraphs of 2,000 three-byte characters: each within Text's cap, together over 64 KiB.
PARAGRAPHS = 12
WIDE_TEXT = "€" * 2000


def _texts(hyphen: str):
    ids = [f"para{hyphen}{index}" for index in range(PARAGRAPHS)]
    return ids, [{"id": item, "component": "Text", "text": WIDE_TEXT} for item in ids]


def big_v1_page():
    """The ``incidents`` page in ``automatos-page/v1``, its list under twelve long paragraphs: over 64 KiB."""
    ids, paragraphs = _texts("-")
    return {"format": "automatos-page/v1", "components": [
        {"id": "root", "component": "Stack", "children": ["page-title", "open", *ids]},
        {"id": "page-title", "component": "Heading", "text": "Our incidents"},
        {"id": "open", "component": "RecordList", "type": "incident", "columns": ["summary", "status"],
         "filters": ["status"], "open": p.ONE_PAGE},
        *paragraphs,
    ]}


def big_a2ui_page():
    """The same page written in A2UI."""
    ids, paragraphs = _texts("_")
    return p.page([
        {"id": "root", "component": "Stack", "children": ["title", "open", *ids]},
        {"id": "title", "component": "Heading", "text": "Our incidents"},
        {"id": "open", "component": "RecordList", "type": "incident", "columns": ["summary", "status"],
         "filters": ["status"], "open": p.ONE_PAGE},
        *paragraphs,
    ])


def _converted(mid, page_id=p.LIST_PAGE):
    return from_page_v1(big_v1_page(), surface_id=module_surface_id(mid, page_id))


def _setup(test_engine, monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "MODULE_PAGES_V1_UNTIL", UNTIL)
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    page_defaults.clear_cache()
    return h.savepoint_session(test_engine)


@pytest.fixture
def db(test_engine, monkeypatch):
    session, finish = _setup(test_engine, monkeypatch, "local")
    yield session
    finish()
    page_defaults.clear_cache()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


def _store_row(db, ws, mid, status, created_by=None):
    key = store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE)
    row = store.add_row(db, key, document=big_v1_page(), default_digest=digest_of(p.list_page()), status=status,
                        note=None, created_by=created_by)
    db.commit()
    return row


def test_the_pages_used_here_are_over_the_cap_as_a2ui():
    assert len(canonical_bytes(from_page_v1(big_v1_page(), surface_id="module_acme_incidents__incidents"))) \
        > DOCUMENT_MAX_BYTES
    assert len(canonical_bytes(big_a2ui_page())) > DOCUMENT_MAX_BYTES


def test_a_large_version_stored_in_the_old_format_is_still_shown(db, ws, owner):
    mid = p.install_on(db, ws, owner[1])
    _store_row(db, ws, mid, PAGE_SHOWN)

    answer = p.client_factory(db)(owner[0]).get(p.page_url(mid))

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body["source"], body["stale"]) == ("workspace", None)
    assert body["document"] == _converted(mid)


def test_a_large_v1_package_is_taken_and_every_page_answered_once_stored(db, ws, owner):
    mid = p.install_on(db, ws, owner[1], listed=big_v1_page())
    page_defaults.clear_cache()
    client = p.client_factory(db)(owner[0])

    listed = client.get(p.page_url(mid))
    one = client.get(p.page_url(mid, p.ONE_PAGE))

    assert (listed.status_code, one.status_code) == (200, 200), (listed.text, one.text)
    assert listed.json()["document"] == _converted(mid)
    assert listed.json()["default_digest"] == digest_of(big_v1_page())


def test_a_save_in_a2ui_of_that_size_is_refused_with_the_size_sentence(db, ws, owner):
    mid = p.install_on(db, ws, owner[1])

    answer = p.client_factory(db)(owner[0]).put(p.page_url(mid, tail="/version"),
                                                 json={"document": big_a2ui_page()})

    sentence = TOO_LARGE.format(where=DOCUMENT_WHERE, most=DOCUMENT_MAX_BYTES)
    assert (answer.status_code, answer.json()["detail"]) == (422, sentence)
    assert store.history(db, store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE)) == ()


def test_a_package_arriving_with_such_a_page_in_a2ui_is_refused_with_the_size_sentence(db, ws, owner):
    mid = h.module_id()

    with pytest.raises(ManifestRefused) as refused:
        p.store_package(db, Actor(workspace_id=ws, user_id=owner[1]), mid, listed=big_a2ui_page())

    where = WHERE_FILE.format(path=f'"{p.LIST_PATH}"')
    assert (refused.value.code, refused.value.message) == (
        "page", TOO_LARGE.format(where=where, most=DOCUMENT_MAX_BYTES))


# --------------------------------------------------------------------------- where changes need approval


@pytest.fixture
def approval_db(test_engine, monkeypatch):
    session, finish = _setup(test_engine, monkeypatch, "enterprise")
    yield session
    finish()
    page_defaults.clear_cache()


def test_a_large_waiting_version_in_the_old_format_is_still_approved(approval_db):
    db = approval_db
    ws = h.workspace(db)
    author, approver = h.member(db, ws, "owner"), h.member(db, ws, "admin")
    mid = p.install_on(db, ws, author[1])
    row = _store_row(db, ws, mid, PAGE_WAITING, created_by=author[1])

    answer = p.client_factory(db)(approver[0]).post(p.page_url(mid, tail=f"/versions/{row.id}/approve"))

    assert answer.status_code == 200, answer.text
    assert (answer.json()["source"], answer.json()["document"]) == ("workspace", _converted(mid))
