"""platform_search_packages leaves the Socials package out while Socials is off for the workspace.

The Packages tab (GET /api/marketplace/packages) and platform_list_marketplace_packages drop the Socials package
while Socials is off (``services.marketplace_packages.visible_packages``). The package search ranked every package,
so Auto or a key was offered Socials, and an onboarding search stamped it as the offer, while Socials was off.
Stubbed DB reads, as in test_prd230_package_tools: no Postgres.
"""
from __future__ import annotations

import modules.tools.discovery.handlers_packages as hp
from modules.socials.settings import SOCIALS_PACKAGE_SLUG
from tests.test_prd230_onboarding_integration import _capture_events
from tests.test_prd230_package_tools import FakeDB, FakeWS, _pkg, _run

SHOPIFY = "shopify-management"


def _search(monkeypatch, socials_hidden: bool):
    packages = [_pkg(SOCIALS_PACKAGE_SLUG, name="Socials", showcase=True), _pkg(SHOPIFY, showcase=False)]
    monkeypatch.setattr("services.marketplace_packages.list_packages", lambda db: packages)
    monkeypatch.setattr("services.marketplace_packages.socials_package_hidden", lambda db, workspace_id: socials_hidden)
    monkeypatch.setattr(hp, "_load_workspace", lambda db, workspace_id: FakeWS(stage="proposal"))
    events = _capture_events(monkeypatch)
    out = _run(hp.search_packages(FakeDB(), "ws-1", {"platforms": ["shopify"]}))
    return out, events


def test_while_socials_is_off_the_search_neither_lists_nor_offers_the_socials_package(monkeypatch):
    out, events = _search(monkeypatch, socials_hidden=True)

    assert [m["slug"] for m in out["matches"]] == [SHOPIFY]       # before: socials first, then shopify
    assert out["count"] == 1
    assert events == [("package_offered", SHOPIFY)]                 # before: the offer stamped was socials


def test_while_socials_is_on_the_search_still_finds_it(monkeypatch):
    out, events = _search(monkeypatch, socials_hidden=False)

    assert [m["slug"] for m in out["matches"]] == [SOCIALS_PACKAGE_SLUG, SHOPIFY]
    assert events == [("package_offered", SOCIALS_PACKAGE_SLUG)]


def test_a_search_with_no_socials_match_never_reads_the_workspaces_switch(monkeypatch):
    def _never(db, workspace_id):
        raise AssertionError("the Socials switch is read only when the Socials package matched")

    monkeypatch.setattr("services.marketplace_packages.list_packages", lambda db: [_pkg(SHOPIFY)])
    monkeypatch.setattr("services.marketplace_packages.socials_package_hidden", _never)
    monkeypatch.setattr(hp, "_load_workspace", lambda db, workspace_id: None)

    out = _run(hp.search_packages(FakeDB(), "ws-1", {"platforms": ["shopify"]}))
    assert [m["slug"] for m in out["matches"]] == [SHOPIFY]
