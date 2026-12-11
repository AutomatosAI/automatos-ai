"""PRD-299 Wave 4 (onboarding): a server key asks for chosen pages of a mapped business site to be read, over MCP.

Through POST /api/v1/mcp with a real key, two workspaces each holding mapped profiles, the resolver stood in at its
seam (``core.security.web_access._getaddrinfo``), the pipeline's start stood in where the wizard starts it
(``api.wizard.launch_guarded``) and the progress feed finding no Redis:

- a key's call waits for a person, with one approval naming the site and its pages, and nothing else happens: the
  profile keeps its pages and stage, and no pipeline starts;
- a call the rule refuses (a page off the scan's map, an http page, a page of another host, a page named twice,
  too many pages, a profile with no map, another workspace's profile, an install with no crawler, a site that
  leads to a private address) is answered with the rule's sentence and nobody is asked;
- the granted run, entered on the key's turn, meets the rule again, records the pages, marks the profile scraping
  and starts its pipeline as the workspace's own later work;
- while that read still runs, a second call starts nothing, on a key's turn (before anybody is asked and again on
  the run) and on a person's;
- off a key's turn the pages are held to the scan's map and count, and a key without the scope is refused.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import intake_scrape_key_writes as rules
from tests.helpers_prd299 import drop_workspace, make_workspace, mint_server_key, route_client
from tests.helpers_prd299_w3_outside import grant, grants, on_a_keys_turn, quiet, refused, run, waits

WRITE = ("mcp:connect", "onboarding:write")
READ = ("mcp:connect", "onboarding:read")
SCRAPE = "platform_scrape_intake_pages"
TABLES = ("approval_grants", "tool_execution_logs", "business_profiles", "sdk_api_keys")
SITE = "https://acme-bakery.com"
ABOUT, MENU, HOME = f"{SITE}/about", f"{SITE}/menu", f"{SITE}/"
OLD, ELSEWHERE = "http://acme-bakery.com/old", "https://blog.elsewhere.test/post"
MAP = [HOME, ABOUT, MENU, OLD, ELSEWHERE]
PUBLIC_IP = "93.184.216.34"
PRIVATE = {"intranet.acme-bakery.com": "10.0.0.9"}
PROFILE = "SELECT status, selected_urls FROM business_profiles WHERE id = CAST(:p AS uuid)"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _profile(new_session, ws, domain="acme-bakery.com", mapped=MAP):
    s = new_session()
    try:
        made = str(s.execute(text(
            "INSERT INTO business_profiles (id, workspace_id, domain, archetype, raw_map_urls, selected_urls, status) "
            "VALUES (CAST(:id AS uuid), CAST(:w AS uuid), :domain, 'local_service', CAST(:mapped AS jsonb), "
            "CAST('[]' AS jsonb), 'scanned') RETURNING id"),
            {"id": str(uuid.uuid4()), "w": ws, "domain": domain, "mapped": json.dumps(mapped)}).scalar())
        s.commit()
        return made
    finally:
        s.close()


def _resolver(host, port, proto=None):
    return [(2, 1, 6, "", (PRIVATE.get(host, PUBLIC_IP), port))]


def _stand_in_for_the_outside(monkeypatch):
    """The resolver, the crawler's setting, the progress feed and the pipeline's start; each start recorded."""
    import api.wizard as wizard
    import core.security.web_access as wa
    from config import config
    from core.security.surface import server_key_turn

    monkeypatch.setattr(config, "FIRECRAWL_API_KEY", "set-for-this-test")
    monkeypatch.setattr(config, "FIRECRAWL_MAX_PAGES_PER_SCAN", 20)
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", ())
    monkeypatch.setattr(wa, "_getaddrinfo", _resolver)
    monkeypatch.setattr("modules.intake.progress._get_async_redis", AsyncMock(return_value=None))
    launched = []

    def launch(coro, **kwargs):
        launched.append({"on_a_keys_turn": server_key_turn(), **kwargs})
        coro.close()  # the pipeline itself is never run here

    monkeypatch.setattr(wizard, "launch_guarded", launch)
    return launched


@pytest.fixture
def desk(new_session, monkeypatch):
    quiet(monkeypatch)
    launched = _stand_in_for_the_outside(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-pages"), make_workspace(new_session, "prd299-w4-pages-other")
    writer = mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, ours=_profile(new_session, ws), theirs=_profile(new_session, other),
             unmapped=_profile(new_session, ws, mapped=[]),
             private=_profile(new_session, ws, "intranet.acme-bakery.com", ["https://intranet.acme-bakery.com/a"]),
             writer=writer["key"], writer_id=writer["id"], launched=launched, client=route_client(monkeypatch),
             new_session=new_session)
    for workspace in (ws, other):
        drop_workspace(new_session, workspace, TABLES)


def _stored(desk, profile_id):
    s = desk.new_session()
    try:
        return tuple(s.execute(text(PROFILE), {"p": profile_id}).first())
    finally:
        s.close()


def _handler(desk, params, scopes=None):
    from modules.tools.discovery.handlers_intake_profile import scrape_intake_pages

    s = desk.new_session()
    try:
        if scopes is None:
            return asyncio.run(scrape_intake_pages(s, uuid.UUID(desk.ws), params))
        with on_a_keys_turn(scopes):
            return asyncio.run(scrape_intake_pages(s, uuid.UUID(desk.ws), params))
    finally:
        s.close()


def test_a_keys_read_waits_for_a_person_and_nothing_else_happens(desk):
    approval_id = waits(run(desk.client, desk.writer, SCRAPE, {"profile_id": desk.ours, "pages": [ABOUT, MENU]}),
                        SCRAPE)
    assert grants(desk.new_session, desk.ws) == 1
    card = grant(desk.new_session, approval_id)
    assert card.details["asked_by"]["key"] == f"sdk:{desk.writer_id}"
    assert "'acme-bakery.com' (business site" in card.reason and f"2 pages: {ABOUT}, {MENU}" in card.reason
    assert _stored(desk, desk.ours) == ("scanned", []) and desk.launched == []


@pytest.mark.parametrize("pages, says", [
    ([f"{SITE}/secret"], "OFF_THE_MAP"),
    ([OLD], "OFF_THE_SITE"),
    ([ELSEWHERE], "OFF_THE_SITE"),
    ([ABOUT, ABOUT], "NAMED_TWICE"),
    (["x" * (rules.PAGE_MAX_CHARS + 1)], "NOT_A_PAGE"),
])
def test_pages_the_rule_refuses_are_answered_and_nobody_is_asked(desk, pages, says):
    said = refused(run(desk.client, desk.writer, SCRAPE, {"profile_id": desk.ours, "pages": pages}))
    assert said == getattr(rules, says)
    assert grants(desk.new_session, desk.ws) == 0 and desk.launched == []


def test_more_pages_than_the_install_reads_are_refused(desk, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "FIRECRAWL_MAX_PAGES_PER_SCAN", 1)
    said = refused(run(desk.client, desk.writer, SCRAPE, {"profile_id": desk.ours, "pages": [ABOUT, MENU]}))
    assert said == rules.TOO_MANY.format(most=1) and grants(desk.new_session, desk.ws) == 0


def test_a_profile_the_key_cannot_read_from_is_refused_and_nobody_is_asked(desk, monkeypatch):
    from config import config
    from modules.tools.discovery.intake_key_writes import ADDRESS_REFUSED

    for profile_id in (desk.theirs, str(uuid.uuid4())):
        said = refused(run(desk.client, desk.writer, SCRAPE, {"profile_id": profile_id, "pages": [ABOUT]}))
        assert said == rules.PROFILE_NOT_FOUND
    assert refused(run(desk.client, desk.writer, SCRAPE, {"profile_id": desk.unmapped, "pages": [ABOUT]})) == rules.NO_MAP
    said = refused(run(desk.client, desk.writer, SCRAPE, {"profile_id": desk.private,
                                                          "pages": ["https://intranet.acme-bakery.com/a"]}))
    assert said == ADDRESS_REFUSED
    monkeypatch.setattr(config, "FIRECRAWL_API_KEY", None)
    assert refused(run(desk.client, desk.writer, SCRAPE, {"profile_id": desk.ours, "pages": [ABOUT]})) == rules.NO_CRAWLER
    assert grants(desk.new_session, desk.ws) == 0


def test_the_granted_read_starts_its_pipeline_as_the_workspaces_own(desk):
    answer = _handler(desk, {"profile_id": desk.ours, "pages": [ABOUT, MENU]}, scopes=WRITE)
    assert answer == {"success": True, "data": {"profile_id": desk.ours, "status": "scraping", "pages_started": 2}}
    [launched] = desk.launched
    assert launched["on_a_keys_turn"] is False and launched["workspace_id"] == desk.ws
    assert _stored(desk, desk.ours) == ("scraping", [ABOUT, MENU])


def test_a_second_read_while_the_first_still_runs_starts_nothing(desk):
    first = _handler(desk, {"profile_id": desk.ours, "pages": [ABOUT]}, scopes=WRITE)
    assert first["success"] is True and len(desk.launched) == 1
    again = {"profile_id": desk.ours, "pages": [MENU]}
    assert refused(run(desk.client, desk.writer, SCRAPE, again)) == rules.STILL_SCRAPING
    assert _handler(desk, again, scopes=WRITE) == {"success": False, "error": rules.STILL_SCRAPING}
    assert _handler(desk, again) == {"success": False, "error": rules.STILL_SCRAPING}
    assert grants(desk.new_session, desk.ws) == 0 and len(desk.launched) == 1
    assert _stored(desk, desk.ours) == ("scraping", [ABOUT])


def test_the_granted_read_meets_the_rule_again(desk):
    answer = _handler(desk, {"profile_id": desk.ours, "pages": [OLD]}, scopes=WRITE)
    assert answer == {"success": False, "error": rules.OFF_THE_SITE}
    assert desk.launched == [] and _stored(desk, desk.ours) == ("scanned", [])


def test_off_a_keys_turn_the_pages_are_held_to_the_map(desk):
    assert _handler(desk, {"profile_id": desk.ours, "pages": [f"{SITE}/secret"]}) == {
        "success": False, "error": rules.OFF_THE_MAP}
    assert desk.launched == []
    answer = _handler(desk, {"profile_id": desk.ours, "pages": [OLD]})  # on the map: a person's choice
    assert answer["success"] is True and len(desk.launched) == 1


def test_the_card_names_the_first_twenty_pages_and_how_many_more(desk):
    pages = [f"{SITE}/p{n}" for n in range(25)]
    called = rules._pages_called(pages)
    assert called.startswith(f"25 pages: {SITE}/p0, ") and called.endswith(f"{SITE}/p19 and 5 more")


def test_a_key_without_the_scope_is_refused(desk, new_session):
    reader = mint_server_key(new_session, desk.ws, READ)["key"]
    said = refused(run(desk.client, reader, SCRAPE, {"profile_id": desk.ours, "pages": [ABOUT]}))
    assert said == SERVER_KEY_REFUSAL and grants(desk.new_session, desk.ws) == 0
