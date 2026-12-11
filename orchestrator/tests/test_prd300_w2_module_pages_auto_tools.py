"""PRD-300 Wave 2 (US-220): Auto's two page tools on a module's page in A2UI, against the real page service.

* ``platform_read_module_page`` answers the page's document as one A2UI message with core's surface id (as
  ``document_data``), core's A2UI catalogue in words, and the module's types and actions.
* ``platform_change_module_page`` saves the read's document with one change; the next read answers it as the
  workspace's version. A document in the old format comes back as the sentence that the page format is A2UI now,
  and one naming a component the catalogue lacks as the check's sentence; nothing is saved either time.

Real Postgres (local edition, where a page change needs no approval), rolled back at the end.
"""
from __future__ import annotations

import asyncio
import copy

import pytest

from config import config
from modules.tools.discovery import handlers_module_pages as handlers
from services.a2ui_pages.catalogue import CATALOG_ID, describe_catalogue
from services.module_host import entitlement, page_defaults
from services.module_host.entitlement import ProviderRegistry
from services.module_host.page_format import OLD_FORMAT_WRITE
from services.page_documents import store
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p
from tests import helpers_prd300_w2_module_pages as w2


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    page_defaults.clear_cache()
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()
    page_defaults.clear_cache()


@pytest.fixture
def page(db):
    ws = h.workspace(db)
    owner_pk = h.member(db, ws, "owner")[1]
    mid = p.install_on(db, ws, owner_pk)
    return ws, owner_pk, mid


def _params(page, **more):
    _ws, owner_pk, mid = page
    return {"module_id": mid, "page_id": p.LIST_PAGE, "_driving_user_id": owner_pk, **more}


def _read(db, page):
    return asyncio.run(handlers.read_module_page(db, page[0], _params(page)))


def _change(db, page, document):
    return asyncio.run(handlers.change_module_page(db, page[0], _params(page, document=document)))


def _rows(db, page):
    ws, _owner_pk, mid = page
    return store.history(db, store.PageKey(workspace_id=ws, owner_id=mid, page_id=p.LIST_PAGE))


def test_the_read_answers_the_page_as_one_a2ui_message_and_core_s_catalogue(db, page):
    answer = _read(db, page)

    assert answer["success"] is True, answer
    assert answer["document_data"] == p.served(p.list_page(), page[2])
    assert answer["catalogue"] == describe_catalogue() and answer["catalogue"]["id"] == CATALOG_ID
    assert [entry["name"] for entry in answer["record_types"]] == ["incident"]
    assert answer["record_actions"] == [{"name": "close", "label": "Close", "type": "incident"}]
    assert (answer["source"], answer["locked"], answer["can_change"]) == ("default", False, True)


def test_the_change_saves_the_read_s_document_with_one_change_and_the_next_read_shows_it(db, page):
    document = copy.deepcopy(_read(db, page)["document_data"])
    w2.component(document, "title")["text"] = "Open incidents"

    saved = _change(db, page, document)

    assert saved == {"success": True, "message": "The new version of the page is saved and shown now.",
                     "waiting": False, "source": "workspace"}
    again = _read(db, page)
    assert (again["source"], again["document_data"]) == ("workspace", document)
    assert len(_rows(db, page)) == 1


def test_the_change_refuses_the_old_format_with_its_sentence(db, page):
    answer = _change(db, page, w2.v1_list_page(heading="Open incidents"))

    assert answer == {"success": False, "error": OLD_FORMAT_WRITE}
    assert _rows(db, page) == ()


def test_the_change_refuses_a_component_the_catalogue_lacks_with_the_check_s_sentence(db, page):
    document = copy.deepcopy(_read(db, page)["document_data"])
    w2.component(document, "title")["component"] = "Html"

    answer = _change(db, page, document)

    assert answer["success"] is False
    assert answer["error"].startswith('the document: the component "title" is a "Html"'), answer["error"]
    assert _rows(db, page) == ()
