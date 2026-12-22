"""PRD-300 Wave 2 (US-220): a workspace's own version of a module's page, read and written as A2UI.

* A version stored in the old format (one the migration did not reach, or a row moved in from another install) is
  answered as A2UI: the one converter's output with the page's surface id, shown as the workspace's version.
* A version saved before the move is not out of date because of it: its ``default_digest`` is the digest of the page
  file as the module ships it, so ``newer_default`` stays false, before and after the migration converts the row.
* A stored version of neither form never stops the page showing: the default is served, with ``stale`` saying why.
* A write in the old format is refused (422) with the sentence that the page format is A2UI now, through the route
  and through the service Auto's tool calls; nothing is stored.
* An A2UI write that names a record type the module does not declare is refused by the meaning check with its
  sentence, naming the component by the id the document gives it.

Real Postgres (local edition), rolled back at the end; the module is stored and switched on through the module host.
"""
from __future__ import annotations

import importlib.util
import uuid
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from config import config
from core.models.module_host import PAGE_SHOWN
from services.a2ui_pages.convert import from_page_v1
from services.a2ui_pages.document import digest_of
from services.module_host import entitlement, module_pages, page_defaults
from services.module_host.entitlement import ProviderRegistry
from services.module_host.module_pages import DOCUMENT_WHERE, PageCaller, PageProblem
from services.module_host.page_format import OLD_FORMAT_WRITE, module_surface_id
from services.module_host.page_meaning import NO_TYPE
from services.page_documents import store
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p
from tests import helpers_prd300_w2_module_pages as w2

MIGRATION = (Path(__file__).resolve().parents[1] / "alembic" / "versions"
             / "prd300_w2_module_pages_a2ui_20261211.py")
OURS_V1 = w2.v1_list_page(heading="Our incidents")
# A day far ahead, so a package in the old format is still taken whenever this runs.
STILL_TAKEN = date(9999, 12, 31)


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "MODULE_PAGES_V1_UNTIL", STILL_TAKEN)
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    page_defaults.clear_cache()
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()
    page_defaults.clear_cache()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


def _stored(db, ws, mid, document, digest):
    """A shown row of the workspace's version, written as an older release wrote it."""
    key = store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE)
    row = store.add_row(db, key, document=document, default_digest=digest, status=PAGE_SHOWN, note=None,
                        created_by=None)
    db.commit()
    return row


def _read(db, owner, mid):
    answer = p.client_factory(db)(owner[0]).get(p.page_url(mid))
    assert answer.status_code == 200, answer.text
    return answer.json()


def _migrate(db) -> None:
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = SimpleNamespace(get_bind=db.connection)
    module.upgrade()


# --------------------------------------------------------------------------- stored versions


def test_a_version_stored_in_the_old_format_is_answered_as_a2ui(db, ws, owner):
    mid = p.install_on(db, ws, owner[1])
    _stored(db, ws, mid, OURS_V1, digest_of(p.list_page()))

    body = _read(db, owner, mid)

    assert (body["source"], body["stale"]) == ("workspace", None)
    assert body["document"] == from_page_v1(OURS_V1, surface_id=module_surface_id(mid, p.LIST_PAGE))


def test_a_version_saved_before_the_move_is_not_out_of_date(db, ws, owner):
    mid = p.install_on(db, ws, owner[1], listed=w2.v1_list_page(), one=w2.v1_one_page())
    row = _stored(db, ws, mid, OURS_V1, digest_of(w2.v1_list_page()))

    before = _read(db, owner, mid)
    _migrate(db)
    db.refresh(row)
    after = _read(db, owner, mid)

    assert (before["source"], before["newer_default"], before["stale"]) == ("workspace", False, None)
    assert (after["source"], after["newer_default"], after["stale"]) == ("workspace", False, None)
    assert after["document"] == before["document"]
    assert row.document == before["document"] and row.default_digest == digest_of(w2.v1_list_page())


def test_a_stored_version_of_neither_form_shows_the_default_and_says_why(db, ws, owner):
    mid = p.install_on(db, ws, owner[1])
    _stored(db, ws, mid, {"components": []}, digest_of(p.list_page()))

    body = _read(db, owner, mid)

    assert (body["source"], body["document"]) == ("default", p.served(p.list_page(), mid))
    assert isinstance(body["stale"], str) and body["stale"].startswith(f"{DOCUMENT_WHERE}: ")


# --------------------------------------------------------------------------- writes


def test_a_write_in_the_old_format_is_refused_with_the_sentence(db, ws, owner):
    mid = p.install_on(db, ws, owner[1])

    answer = p.client_factory(db)(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": OURS_V1})

    assert (answer.status_code, answer.json()["detail"]) == (422, OLD_FORMAT_WRITE)
    assert "the page format is A2UI now" in OLD_FORMAT_WRITE
    assert store.history(db, store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE)) == ()


def test_the_service_refuses_an_old_format_write_too(db, ws, owner):
    mid = p.install_on(db, ws, owner[1])
    caller = PageCaller(workspace_id=ws, user_id=owner[1], role="owner")

    with pytest.raises(PageProblem) as refused:
        module_pages.save_page_version(db, caller, mid, p.LIST_PAGE, OURS_V1, None)

    assert (refused.value.status, refused.value.message) == (422, OLD_FORMAT_WRITE)


def test_an_a2ui_write_naming_a_type_the_module_lacks_is_refused_with_the_meaning_sentence(db, ws, owner):
    mid = p.install_on(db, ws, owner[1])
    ours = p.page([
        {"id": "root", "component": "Stack", "children": ["title", "open"]},
        {"id": "title", "component": "Heading", "text": "Our tickets"},
        {"id": "open", "component": "RecordList", "type": "ticket", "columns": ["summary"]},
    ])

    answer = p.client_factory(db)(owner[0]).put(p.page_url(mid, tail="/version"), json={"document": ours})

    sentence = NO_TYPE.format(where=DOCUMENT_WHERE, prop="type", label='"open"', value='"ticket"')
    assert (answer.status_code, answer.json()["detail"]) == (422, sentence)
    assert store.history(db, store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE)) == ()
