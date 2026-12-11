"""PRD-299 Wave 3 (onboarding): a server key reads a business site scan's state and asks for a scan over MCP.

Through POST /api/v1/mcp with real keys, two workspaces each holding scans, the outside crawler and the resolver
stood in at their seams (``api.wizard._firecrawl_client``, ``core.security.web_access._getaddrinfo``) and the
pipeline's start stood in where the wizard starts it (``api.wizard.launch_guarded``):

- a key holding onboarding:read reads a scan's id, stage, domain, archetype, company name and page counts, and
  never its stored notes or quality findings; a failed scan reads one fixed sentence; another workspace's scan
  answers as one that does not exist; off a key's turn the read answers as before;
- a key holding onboarding:write asks for a scan: the call waits for a person, with one approval row naming the
  key and a card naming the site, and nothing else: no scan row, and the crawler is not reached;
- a scan the key's rule refuses (no host name, an address, a port, a name that leads to a private address, an
  install with no crawler) is answered with the rule's sentence and nobody is asked;
- the granted run, entered on the key's turn, meets the rule again, starts the scan in the key's workspace and
  starts its pipeline as the workspace's own later work (no key's turn inside the launcher); a scan that does not
  start reads one fixed sentence;
- a key without the scope is refused both, and off a key's turn the scan runs as before.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w3_outside import grant, grants, on_a_keys_turn, quiet, refused, run, scalar, waits

READ = ("mcp:connect", "onboarding:read")
WRITE = ("mcp:connect", "onboarding:write")
DOCUMENTS_ONLY = ("mcp:connect", "documents:read")
STATUS, SCAN = "platform_get_intake_status", "platform_scan_business_site"
TABLES = ("approval_grants", "tool_execution_logs", "business_profiles", "sdk_api_keys")
PUBLIC_IP = "93.184.216.34"
PRIVATE = {"intranet.acme-bakery.com": "10.0.0.9"}
STORED_FAILURE = "Pipeline failed: connection to 10.1.2.3:5432 refused for user acme_admin"
KEY_READS = {"profile_id", "stage", "domain", "archetype", "company_name", "pages_found", "pages_selected"}
PROFILES = "SELECT count(*) FROM business_profiles WHERE workspace_id = CAST(:w AS uuid)"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _profile(new_session, ws, status, findings):
    s = new_session()
    try:
        made = str(s.execute(text(
            "INSERT INTO business_profiles (id, workspace_id, domain, archetype, company_name, raw_map_urls, "
            "selected_urls, quality_findings, voice_notes, status) VALUES (CAST(:id AS uuid), CAST(:w AS uuid), "
            "'acme-bakery.com', 'local_service', 'Acme Bakery', CAST(:found AS jsonb), CAST(:picked AS jsonb), "
            "CAST(:findings AS jsonb), 'Warm, plain words.', :status) RETURNING id"),
            {"id": str(uuid.uuid4()), "w": ws, "found": '["a", "b", "c"]', "picked": '["a"]',
             "findings": findings, "status": status}).scalar())
        s.commit()
        return made
    finally:
        s.close()


class _Crawler:
    """The outside crawler, stood in: it records each site it is asked to map."""

    def __init__(self, mapped, outcome=None):
        self.mapped, self.outcome = mapped, outcome

    async def map(self, domain):
        self.mapped.append(domain)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return [f"https://{domain}/", f"https://{domain}/services", f"https://{domain}/contact"]


def _resolver(host, port, proto=None):
    return [(2, 1, 6, "", (PRIVATE.get(host, PUBLIC_IP), port))]


def _stand_in_for_the_outside(monkeypatch, crawler_outcome=None):
    """The crawler, the resolver and the pipeline's start, stood in; what each was asked is recorded."""
    import api.wizard as wizard
    import core.security.web_access as wa
    from config import config
    from core.security.surface import server_key_turn

    monkeypatch.setattr(config, "FIRECRAWL_API_KEY", "set-for-this-test")
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", ())
    monkeypatch.setattr(wa, "_getaddrinfo", _resolver)
    seen = NS(mapped=[], built=[], launched=[])

    def crawler():
        seen.built.append(True)
        return _Crawler(seen.mapped, crawler_outcome)

    def launch(coro, **kwargs):
        seen.launched.append({"on_a_keys_turn": server_key_turn(), **kwargs})
        coro.close()  # the pipeline itself is never run here

    monkeypatch.setattr(wizard, "_firecrawl_client", crawler)
    monkeypatch.setattr(wizard, "launch_guarded", launch)
    return seen


@pytest.fixture
def desk(new_session, monkeypatch):
    quiet(monkeypatch)
    seen = _stand_in_for_the_outside(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-intake"), make_workspace(new_session, "prd299-intake-other")
    ours = _profile(new_session, ws, "profiled", '{"errors": [], "notes": ["Menu page is thin."]}')
    failed = _profile(new_session, ws, "failed", '{"errors": ["%s"]}' % STORED_FAILURE)
    theirs = _profile(new_session, other, "profiled", '{"errors": []}')
    reader, writer = mint_server_key(new_session, ws, READ), mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, other=other, ours=ours, failed=failed, theirs=theirs, reader=reader["key"],
             writer=writer["key"], writer_id=writer["id"], seen=seen, client=route_client(monkeypatch),
             new_session=new_session)
    for workspace in (ws, other):
        drop_workspace(new_session, workspace, TABLES)


def _read(desk, profile_id, key=None):
    reply = run(desk.client, key or desk.reader, STATUS, {"profile_id": profile_id})
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)["data"]


def test_a_key_reads_a_scans_state_and_counts_and_nothing_else(desk):
    read = _read(desk, desk.ours)
    assert set(read) == KEY_READS
    assert (read["stage"], read["domain"], read["archetype"], read["company_name"]) == (
        "profiled", "acme-bakery.com", "local_service", "Acme Bakery")
    assert (read["pages_found"], read["pages_selected"]) == (3, 1)
    assert "Menu page is thin." not in str(read) and "Warm, plain words." not in str(read)


def test_a_failed_scan_reads_one_fixed_sentence_never_the_stored_text(desk):
    from modules.tools.discovery.intake_key_view import SCAN_FAILED

    read = _read(desk, desk.failed)
    assert (read["stage"], read["failure"]) == ("failed", SCAN_FAILED)
    assert "10.1.2.3" not in str(read) and "acme_admin" not in str(read)


def test_another_workspaces_scan_answers_as_one_that_does_not_exist(desk):
    for profile_id in (desk.theirs, str(uuid.uuid4())):
        assert refused(run(desk.client, desk.reader, STATUS, {"profile_id": profile_id})) == "intake profile not found"


def test_off_a_keys_turn_the_read_answers_as_before(desk):
    from modules.tools.discovery.handlers_intake import get_intake_status

    s = desk.new_session()
    try:
        answer = asyncio.run(get_intake_status(s, uuid.UUID(desk.ws), {"profile_id": desk.failed}))
    finally:
        s.close()
    assert answer["data"]["quality_findings"] == {"errors": [STORED_FAILURE]} and "failure" not in answer["data"]


def test_a_keys_scan_waits_for_a_person_and_nothing_else_happens(desk):
    approval_id = waits(run(desk.client, desk.writer, SCAN, {"domain": "https://www.Acme-Bakery.com/about"}), SCAN)
    assert grants(desk.new_session, desk.ws) == 1
    card = grant(desk.new_session, approval_id)
    assert card.details["asked_by"]["key"] == f"sdk:{desk.writer_id}"
    assert "'acme-bakery.com' (business site" in card.reason
    assert scalar(desk.new_session, PROFILES, w=desk.ws) == 2  # the two the test made, and no scan's
    assert desk.seen.built == [] and desk.seen.mapped == [] and desk.seen.launched == []


@pytest.mark.parametrize("domain, says", [
    ("", "DOMAIN_REQUIRED"), ("localhost", "NOT_A_HOST_NAME"), ("10.0.0.5", "NOT_A_HOST_NAME"),
    ("acme-bakery.com:8080", "NOT_A_HOST_NAME"), ("owner@acme-bakery.com", "NOT_A_HOST_NAME"),
    ("intranet.acme-bakery.com", "ADDRESS_REFUSED"),
])
def test_a_scan_the_keys_rule_refuses_is_answered_and_nobody_is_asked(desk, domain, says):
    from modules.tools.discovery import intake_key_writes

    assert refused(run(desk.client, desk.writer, SCAN, {"domain": domain})) == getattr(intake_key_writes, says)
    assert grants(desk.new_session, desk.ws) == 0 and desk.seen.built == []


def test_with_no_crawler_set_up_a_keys_scan_is_refused_and_nobody_is_asked(desk, monkeypatch):
    from config import config
    from modules.tools.discovery.intake_key_writes import NO_CRAWLER

    monkeypatch.setattr(config, "FIRECRAWL_API_KEY", None)
    assert refused(run(desk.client, desk.writer, SCAN, {"domain": "acme-bakery.com"})) == NO_CRAWLER
    assert grants(desk.new_session, desk.ws) == 0


def _scan_on_a_keys_turn(desk, domain):
    from modules.tools.discovery.handlers_intake import scan_business_site

    s = desk.new_session()
    try:
        with on_a_keys_turn(WRITE):
            return asyncio.run(scan_business_site(s, uuid.UUID(desk.ws), {"domain": domain}))
    finally:
        s.close()


def test_the_granted_scan_starts_its_pipeline_as_the_workspaces_own(desk):
    answer = _scan_on_a_keys_turn(desk, "https://www.acme-bakery.com")
    assert answer["success"] is True and set(answer["data"]) == {"profile_id", "started", "archetype",
                                                                  "selected_count"}
    assert desk.seen.mapped == ["acme-bakery.com"]
    [launched] = desk.seen.launched
    assert launched["on_a_keys_turn"] is False and launched["workspace_id"] == desk.ws
    stored = scalar(desk.new_session, "SELECT status FROM business_profiles WHERE id = CAST(:p AS uuid) "
                    "AND workspace_id = CAST(:w AS uuid)", p=answer["data"]["profile_id"], w=desk.ws)
    assert stored == "scraping"


def test_the_granted_scan_meets_the_rule_again(desk):
    from modules.tools.discovery.intake_key_writes import ADDRESS_REFUSED

    answer = _scan_on_a_keys_turn(desk, "intranet.acme-bakery.com")
    assert answer == {"success": False, "error": ADDRESS_REFUSED}
    assert desk.seen.built == [] and scalar(desk.new_session, PROFILES, w=desk.ws) == 2


def test_a_granted_scan_that_does_not_start_reads_one_fixed_sentence(desk, monkeypatch):
    from modules.tools.discovery.intake_key_view import SCAN_NOT_STARTED

    _stand_in_for_the_outside(monkeypatch, RuntimeError("crawler account acme-42 is out of credits"))
    assert _scan_on_a_keys_turn(desk, "acme-bakery.com") == {"success": False, "error": SCAN_NOT_STARTED}


def test_a_key_without_the_scope_is_refused_both(desk):
    other = mint_server_key(desk.new_session, desk.ws, DOCUMENTS_ONLY)["key"]
    assert refused(run(desk.client, other, STATUS, {"profile_id": desk.ours})) == SERVER_KEY_REFUSAL
    assert refused(run(desk.client, other, SCAN, {"domain": "acme-bakery.com"})) == SERVER_KEY_REFUSAL
    assert refused(run(desk.client, desk.reader, SCAN, {"domain": "acme-bakery.com"})) == SERVER_KEY_REFUSAL
    assert grants(desk.new_session, desk.ws) == 0


def test_off_a_keys_turn_the_scan_runs_as_before(desk, monkeypatch):
    from config import config
    from modules.tools.discovery.handlers_intake import scan_business_site

    monkeypatch.setattr(config, "FIRECRAWL_API_KEY", None)
    answer = asyncio.run(scan_business_site(None, uuid.UUID(desk.ws), {"domain": "localhost"}))
    assert answer == {"success": True, "data": {"configured": False, "alternatives": "doc upload / conversation"}}
