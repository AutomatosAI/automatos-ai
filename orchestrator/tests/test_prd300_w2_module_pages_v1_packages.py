"""PRD-300 Wave 2 (US-220, D19): a module package whose pages ship in the old format, ``automatos-page/v1``.

* Taken at install until the end of ``MODULE_PAGES_V1_UNTIL`` (UTC): its pages are answered as A2UI, exactly the
  one converter's output with the page's surface id, and the default's digest is the digest of the file as the
  package ships it (the old-format file, never the converted one).
* After that day a package whose files arrive with a page in the old format is refused, at install and at update,
  with a sentence that names the file, the old format, the date and what to do; nothing is stored. A package in
  A2UI is still taken.
* A package stored before the day is still read after it: its page converted when read.
* The setting: a date, 2027-03-31 when unset; the day itself is still a day it is taken.

Real Postgres (local edition), rolled back at the end; the module is stored and switched on through the module host.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from config import Config, config
from services.a2ui_pages.catalogue import CATALOG_ID
from services.a2ui_pages.convert import from_page_v1
from services.a2ui_pages.document import digest_of
from services.module_host import entitlement, page_defaults
from services.module_host.entitlement import ProviderRegistry
from services.module_host.errors import ManifestRefused
from services.module_host.packages import Actor, package_of
from services.module_host.page_format import V1_NO_LONGER_TAKEN, check_v1_still_taken, module_surface_id
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p
from tests import helpers_prd300_w2_module_pages as w2

ORCH = Path(__file__).resolve().parents[1]
PAST = date(2026, 1, 31)
UNTIL_DEFAULT = date(2027, 3, 31)
# A day far ahead, so a package in the old format is still taken whenever this runs (after UNTIL_DEFAULT too).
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


def _v1_install(db, ws, owner, mid=None) -> str:
    return p.install_on(db, ws, owner[1], mid=mid, listed=w2.v1_list_page(), one=w2.v1_one_page())


def _converted(document, mid, page_id):
    return from_page_v1(document, surface_id=module_surface_id(mid, page_id))


# --------------------------------------------------------------------------- taken until the date


def test_a_v1_package_is_answered_as_a2ui_with_the_digest_of_the_file_it_ships(db, ws, owner):
    mid = _v1_install(db, ws, owner)
    client = p.client_factory(db)(owner[0])

    listed = client.get(p.page_url(mid)).json()
    one = client.get(p.page_url(mid, p.ONE_PAGE)).json()

    assert listed["document"] == _converted(w2.v1_list_page(), mid, p.LIST_PAGE)
    assert one["document"] == _converted(w2.v1_one_page(), mid, p.ONE_PAGE)
    assert w2.component(one["document"], "close_it")["action"] == w2.event("record_action", action="close")
    assert w2.component(one["document"], "go_back")["action"] == w2.event("open_page", page="incidents")
    assert listed["default_digest"] == digest_of(w2.v1_list_page())
    assert listed["default_digest"] != digest_of(listed["document"])
    assert (listed["source"], listed["catalogue"], listed["locked"]) == ("default", CATALOG_ID, False)


def test_the_last_day_is_still_a_day_it_is_taken():
    check_v1_still_taken(w2.v1_list_page(), '"pages/incidents.json"', today=UNTIL_DEFAULT)
    with pytest.raises(ManifestRefused):
        check_v1_still_taken(w2.v1_list_page(), '"pages/incidents.json"', today=date(2027, 4, 1))
    check_v1_still_taken(w2.example_page(), '"pages/incidents.json"', today=date(2027, 4, 1))


def test_the_setting_is_a_date_its_default_the_end_of_march_2027_and_its_name_in_the_config_surface():
    assert isinstance(Config.MODULE_PAGES_V1_UNTIL, date)
    source = (ORCH / "config.py").read_text(encoding="utf-8")
    assert f'os.getenv("MODULE_PAGES_V1_UNTIL", "{UNTIL_DEFAULT.isoformat()}")' in source
    surface = json.loads((ORCH / "reports" / "config-surface.json").read_text(encoding="utf-8"))
    assert "MODULE_PAGES_V1_UNTIL" in surface["settings"]


# --------------------------------------------------------------------------- refused after it


def _sentence(path: str) -> str:
    return V1_NO_LONGER_TAKEN.format(path=f'"{path}"', until=PAST.isoformat())


def test_after_the_date_a_v1_package_is_refused_at_install_naming_the_file_and_nothing_is_stored(
        db, ws, owner, monkeypatch):
    monkeypatch.setattr(config, "MODULE_PAGES_V1_UNTIL", PAST)
    mid = h.module_id()

    with pytest.raises(ManifestRefused) as refused:
        p.store_package(db, Actor(workspace_id=ws, user_id=owner[1]), mid, listed=w2.v1_list_page())

    assert (refused.value.code, refused.value.message) == ("page", _sentence(p.LIST_PATH))
    for words in ("automatos-page/v1", PAST.isoformat(), "Release the module with its pages in A2UI"):
        assert words in refused.value.message
    assert package_of(db, mid) is None


def test_after_the_date_an_update_that_ships_a_v1_page_is_refused(db, ws, owner, monkeypatch):
    mid = p.install_on(db, ws, owner[1])
    monkeypatch.setattr(config, "MODULE_PAGES_V1_UNTIL", PAST)

    with pytest.raises(ManifestRefused) as refused:
        p.store_package(db, Actor(workspace_id=ws, user_id=None), mid, version="0.2.0", one=w2.v1_one_page())

    assert refused.value.message == _sentence(p.ONE_PATH)
    assert package_of(db, mid).version == h.VERSION


def test_after_the_date_a_package_in_a2ui_is_still_taken(db, ws, owner, monkeypatch):
    monkeypatch.setattr(config, "MODULE_PAGES_V1_UNTIL", PAST)

    mid = p.install_on(db, ws, owner[1])

    body = p.client_factory(db)(owner[0]).get(p.page_url(mid)).json()
    assert body["document"] == p.served(p.list_page(), mid)


def test_a_v1_package_stored_before_the_date_is_still_read_after_it(db, ws, owner, monkeypatch):
    mid = _v1_install(db, ws, owner)
    monkeypatch.setattr(config, "MODULE_PAGES_V1_UNTIL", PAST)
    page_defaults.clear_cache()

    answer = p.client_factory(db)(owner[0]).get(p.page_url(mid))

    assert answer.status_code == 200, answer.text
    assert answer.json()["document"] == _converted(w2.v1_list_page(), mid, p.LIST_PAGE)
    assert answer.json()["default_digest"] == digest_of(w2.v1_list_page())
