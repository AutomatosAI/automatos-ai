"""POST /api/wizard/scrape/{profile_id} reads only pages the scan's map found.

The route holds the chosen pages to the profile's map as ``platform_scrape_intake_pages`` does
(``intake_scrape_key_writes.pages_refusal``): a page the map did not find, more pages than the install reads in one
go, or a profile whose pages are still being read is answered 422, and nothing is started. A sentence that names one
of Auto's actions is said in the route's own words; an install with no crawler set up is answered 503.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

MAPPED = ["https://acme.io/", "https://acme.io/about", "https://acme.io/pricing"]


def _wired(monkeypatch):
    """The wizard module with its profile lookup and background start stood in; the pages each start was given."""
    from api import wizard as wiz_mod
    from config import config
    from modules.intake import wizard_steps

    profile = NS(id=uuid4(), domain="acme.io", status="scanned", raw_map_urls=list(MAPPED))
    started = []

    async def _start(db, workspace_id, given_profile, pages):
        started.append(list(pages))
        return {"profile_id": str(given_profile.id), "status": "scraping", "pages_started": len(pages)}

    monkeypatch.setattr(config, "FIRECRAWL_API_KEY", "fc-test-key-000")
    monkeypatch.setattr(wiz_mod, "_get_profile_or_404", lambda db, pid, ws: profile)
    monkeypatch.setattr(wizard_steps, "start_selected_scrape", _start)
    return wiz_mod, profile, started


def _scrape(wiz_mod, profile, pages):
    body = wiz_mod.ScrapeBody(selected_urls=pages)
    ctx = NS(workspace_id=uuid4())
    return asyncio.run(wiz_mod.scrape_selected(profile_id=str(profile.id), body=body, ctx=ctx, db=MagicMock()))


def test_a_page_the_map_did_not_find_is_refused_and_nothing_starts(monkeypatch):
    from fastapi import HTTPException

    from modules.tools.discovery.intake_scrape_key_writes import OFF_THE_MAP

    wiz_mod, profile, started = _wired(monkeypatch)
    with pytest.raises(HTTPException) as refused:
        _scrape(wiz_mod, profile, [MAPPED[0], "https://elsewhere.example/pricing"])
    assert (refused.value.status_code, refused.value.detail) == (422, OFF_THE_MAP)
    assert started == []


def test_more_pages_than_the_install_reads_at_once_are_refused(monkeypatch):
    from fastapi import HTTPException

    from config import config
    from modules.tools.discovery.intake_scrape_key_writes import TOO_MANY

    wiz_mod, profile, started = _wired(monkeypatch)
    monkeypatch.setattr(config, "FIRECRAWL_MAX_PAGES_PER_SCAN", 2)
    with pytest.raises(HTTPException) as refused:
        _scrape(wiz_mod, profile, list(MAPPED))
    assert (refused.value.status_code, refused.value.detail) == (422, TOO_MANY.format(most=2))
    assert started == []


def test_pages_of_the_map_start_the_read(monkeypatch):
    wiz_mod, profile, started = _wired(monkeypatch)
    answer = _scrape(wiz_mod, profile, MAPPED[:2])
    assert started == [MAPPED[:2]]
    assert answer.status == "scraping" and answer.message == "Intake pipeline started for 2 pages"


def test_an_install_with_no_crawler_is_answered_503_and_nothing_starts(monkeypatch):
    from fastapi import HTTPException

    from config import config
    from modules.tools.discovery.intake_scrape_key_writes import NO_CRAWLER

    wiz_mod, profile, started = _wired(monkeypatch)
    monkeypatch.setattr(config, "FIRECRAWL_API_KEY", "")
    with pytest.raises(HTTPException) as refused:
        _scrape(wiz_mod, profile, MAPPED[:1])
    assert (refused.value.status_code, refused.value.detail) == (503, NO_CRAWLER)
    assert started == []


@pytest.mark.parametrize("unmapped, said", [(True, "SCRAPE_NOT_MAPPED"), (False, "SCRAPE_STILL_READING")])
def test_a_refusal_naming_one_of_autos_actions_is_said_in_the_routes_own_words(unmapped, said, monkeypatch):
    from fastapi import HTTPException

    from modules.intake import wizard_steps

    wiz_mod, profile, started = _wired(monkeypatch)
    if unmapped:
        profile.raw_map_urls = []
    else:
        profile.status = "scraping"
    with pytest.raises(HTTPException) as refused:
        _scrape(wiz_mod, profile, MAPPED[:1])
    assert (refused.value.status_code, refused.value.detail) == (422, getattr(wizard_steps, said))
    assert "platform_" not in refused.value.detail
    assert started == []
