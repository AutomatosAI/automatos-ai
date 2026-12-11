"""PRD-299 Wave 4 (widgets): a server key reads the workspace's Sites, adds one and renames one.

Through POST /api/v1/mcp with real keys, and the handlers entered directly for other turns and for the run after
a person's yes:

- widgets:read: platform_list_sites lists the workspace's own Sites, newest first, marking the oldest (the one
  the widget is served from) as the default; platform_get_site reads one by id. A key reads each Site's
  documented fields, and its settings without the callback block or any undocumented key (the AI notice's line
  alone); never its secrets or the workspace's id. Another workspace's Site answers "Site not found", as none
  does. Off a key's turn the settings are given whole, as the route gives them;
- widgets:write: platform_create_site adds a Site with empty settings and runs on the call when the workspace
  already has one; a first Site (it would become the default) waits for a person and makes nothing.
  platform_update_site renames another Site, or sets a status, on the call; a rename of the default Site waits.
  The rule refuses, before anybody is asked, an unknown type, a blank name, a duplicate store id, a key's new
  Site past the cap, a call that changes nothing, an unknown status and a Site that is not the workspace's,
  each in its sentence, with no approval made and nothing changed;
- the run after a yes meets the rule again; the card names the Site and what the call does to it;
- a key without the scope is refused each action.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.site_key_view import SITE_FIELDS, SITE_ID_NOT_A_UUID, SITE_NOT_FOUND
from modules.tools.discovery.site_key_writes import (MAX_SITES_FOR_A_KEY, NAME_REQUIRED, NO_FIELDS, SITE_EXISTS,
                                                     STATUS_UNKNOWN, TOO_MANY_SITES, TYPE_UNKNOWN)
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

READ = ("mcp:connect", "widgets:read")
WRITE = ("mcp:connect", "widgets:read", "widgets:write")
OTHER = ("mcp:connect", "analytics:read")
LIST, GET, CREATE, UPDATE = "platform_list_sites", "platform_get_site", "platform_create_site", "platform_update_site"
TABLES = ("sites", "approval_grants", "tool_execution_logs", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
SITES = "SELECT count(*) FROM sites WHERE workspace_id = CAST(:w AS uuid)"
A_KEY = "sdk:00000000-0000-4000-8000-000000000401"
HOOK = "https://hooks.example.invalid/prd299-site-callbacks"
NOTICE = "You are chatting with an AI assistant for Acme Doors."
SETTINGS = {"widget_proactive": {"enabled": True}, "cart_idle": {"enabled": False, "idle_seconds": 60},
            "callback": {"enabled": True, "destinations": [{"type": "webhook", "webhook_url": HOOK}]},
            "ai_disclosure": {"line": NOTICE, "badge_note": "stored beside the line"},
            "internal_note": "kept for the owner"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.sites import Site

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    Site.__table__.create(eng, checkfirst=True)  # a test database built before the table
    yield eng
    eng.dispose()


def _site(new_session, ws, name, *, days_old, settings=None, site_type="custom", external_id=None):
    """A Site of ``ws`` made ``days_old`` days ago; its id."""
    site_id = str(uuid4())
    s = new_session()
    s.execute(text(
        "INSERT INTO sites (id, workspace_id, type, external_id, display_name, settings, secrets, created_at, "
        "updated_at) VALUES (CAST(:id AS uuid), CAST(:w AS uuid), :t, :x, :n, CAST(:s AS jsonb), "
        "CAST(:secret AS jsonb), :at, :at)"),
        {"id": site_id, "w": ws, "t": site_type, "x": external_id, "n": name, "s": json.dumps(settings or {}),
         "secret": json.dumps({"token": "kept-server-side"}), "at": datetime.utcnow() - timedelta(days=days_old)})
    s.commit()
    s.close()
    return site_id


def _count(new_session, sql, **values):
    s = new_session()
    try:
        return int(s.execute(text(sql), values).scalar() or 0)
    finally:
        s.close()


def _name_of(new_session, site_id):
    s = new_session()
    try:
        return s.execute(text("SELECT display_name FROM sites WHERE id = CAST(:id AS uuid)"), {"id": site_id}).scalar()
    finally:
        s.close()


@pytest.fixture
def shop(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    ws, other, bare = (make_workspace(new_session, f"prd299-sites-{name}") for name in ("own", "other", "bare"))
    ids = {"first": _site(new_session, ws, "Acme Doors", days_old=30, settings=SETTINGS, site_type="shopify",
                          external_id="acme-doors.myshopify.com"),
           "second": _site(new_session, ws, "Acme Outlet", days_old=2),
           "theirs": _site(new_session, other, "Elsewhere Shop", days_old=40)}
    yield NS(ws=ws, other=other, bare=bare, ids=ids, client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, other, bare):
        drop_workspace(new_session, each, TABLES)


def _run(shop, key, action, params):
    return call_tool(shop.client, key, "run_action", {"action": action, "params": params})


def _key(shop, scopes, ws=None):
    return mint_server_key(shop.new_session, ws or shop.ws, scopes)["key"]


# ── platform_list_sites / platform_get_site ─────────────────────────────────────


def test_a_key_lists_its_own_sites_newest_first_marking_the_default(shop):
    reply = _run(shop, _key(shop, READ), LIST, {})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert [site["id"] for site in answer["sites"]] == [shop.ids["second"], shop.ids["first"]]
    assert answer["count"] == 2 and answer["default_site_id"] == shop.ids["first"]
    first, second = answer["sites"][1], answer["sites"][0]
    assert set(first) == set(SITE_FIELDS) | {"settings"}
    assert (first["is_default"], second["is_default"]) == (True, False)
    assert (first["type"], first["external_id"], first["display_name"]) == ("shopify", "acme-doors.myshopify.com",
                                                                            "Acme Doors")


def test_a_key_reads_a_sites_widget_blocks_and_notice_line_and_nothing_else(shop):
    reply = _run(shop, _key(shop, READ), GET, {"site_id": shop.ids["first"]})
    assert reply["isError"] is False, tool_text(reply)
    site = tool_json(reply)["site"]
    assert site["settings"] == {"widget_proactive": SETTINGS["widget_proactive"], "cart_idle": SETTINGS["cart_idle"],
                                "ai_disclosure": {"line": NOTICE}}
    said = tool_text(reply)
    for hidden in (HOOK, "callback", "internal_note", "badge_note", "kept-server-side", "secrets", shop.ws):
        assert hidden not in said


def test_another_workspaces_site_and_a_bad_id_are_refused_in_their_sentences(shop):
    key = _key(shop, READ)
    for params, sentence in (({"site_id": shop.ids["theirs"]}, SITE_NOT_FOUND),
                             ({"site_id": str(uuid4())}, SITE_NOT_FOUND),
                             ({"site_id": "acme"}, SITE_ID_NOT_A_UUID)):
        reply = _run(shop, key, GET, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), params
    listed = tool_json(_run(shop, key, LIST, {}))
    assert shop.ids["theirs"] not in [site["id"] for site in listed["sites"]]


def test_off_a_keys_turn_a_site_reads_with_its_settings_whole(shop):
    from modules.tools.discovery.handlers_sites import get_workspace_site, list_workspace_sites

    s = shop.new_session()
    try:
        one = asyncio.run(get_workspace_site(s, UUID(shop.ws), {"site_id": shop.ids["first"]}))
        listed = asyncio.run(list_workspace_sites(s, UUID(shop.ws), {}))
    finally:
        s.close()
    assert one["site"]["settings"] == SETTINGS and one["site"]["workspace_id"] == shop.ws
    assert "secrets" not in one["site"] and listed["count"] == 2


def test_the_list_runs_no_shopify_self_heal(shop, monkeypatch):
    import services.sites as sites

    monkeypatch.setattr(sites, "ensure_shopify_site_for_workspace", lambda *a, **k: pytest.fail("a read heals"))
    assert _run(shop, _key(shop, READ), LIST, {})["isError"] is False


# ── platform_create_site ──────────────────────────────────────────────────────


def test_a_keys_second_site_is_made_on_the_call_with_empty_settings(shop):
    reply = _run(shop, _key(shop, WRITE), CREATE, {"type": "woocommerce", "display_name": "  Acme Spares  ",
                                                   "external_id": "spares.acme.example"})
    assert reply["isError"] is False, tool_text(reply)
    site = tool_json(reply)["site"]
    assert (site["type"], site["display_name"], site["external_id"]) == ("woocommerce", "Acme Spares",
                                                                         "spares.acme.example")
    assert site["settings"] == {} and site["is_default"] is False
    assert _count(shop.new_session, SITES, w=shop.ws) == 3 and _count(shop.new_session, GRANTS, w=shop.ws) == 0


def test_a_keys_first_site_waits_for_a_person_and_makes_nothing(shop):
    reply = _run(shop, _key(shop, WRITE, shop.bare), CREATE, {"type": "custom", "display_name": "Bare Shop"})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, CREATE)
    assert _count(shop.new_session, GRANTS, w=shop.bare) == 1
    assert _count(shop.new_session, SITES, w=shop.bare) == 0


def test_a_new_site_the_rule_refuses_is_answered_in_its_sentence_and_nobody_is_asked(shop):
    key = _key(shop, WRITE)
    cases = ((TYPE_UNKNOWN, {"type": "magento", "display_name": "Acme"}),
             (NAME_REQUIRED, {"type": "custom", "display_name": "   "}),
             (NAME_REQUIRED, {"type": "custom", "display_name": "x" * 256}),
             (SITE_EXISTS, {"type": "shopify", "display_name": "Again", "external_id": "acme-doors.myshopify.com"}))
    for sentence, params in cases:
        reply = _run(shop, key, CREATE, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), params
    assert _count(shop.new_session, SITES, w=shop.ws) == 2 and _count(shop.new_session, GRANTS, w=shop.ws) == 0


def test_a_new_site_with_settings_is_refused_by_the_executor(shop):
    reply = _run(shop, _key(shop, WRITE), CREATE, {"type": "custom", "display_name": "Acme",
                                                   "settings": {"callback": {"enabled": True}}})
    assert reply["isError"] is True and "settings" in tool_text(reply)
    assert _count(shop.new_session, SITES, w=shop.ws) == 2


def test_a_key_adds_no_site_past_the_cap(shop):
    for n in range(MAX_SITES_FOR_A_KEY - 2):
        _site(shop.new_session, shop.ws, f"Filler {n}", days_old=1)
    reply = _run(shop, _key(shop, WRITE), CREATE, {"type": "custom", "display_name": "One too many"})
    assert (reply["isError"], tool_text(reply)) == (True, TOO_MANY_SITES)
    assert _count(shop.new_session, SITES, w=shop.ws) == MAX_SITES_FOR_A_KEY


# ── platform_update_site ──────────────────────────────────────────────────────


def test_a_key_renames_another_site_and_sets_a_status_on_the_call(shop):
    key = _key(shop, WRITE)
    renamed = _run(shop, key, UPDATE, {"site_id": shop.ids["second"], "display_name": "Acme Clearance"})
    paused = _run(shop, key, UPDATE, {"site_id": shop.ids["first"], "status": "paused"})
    assert renamed["isError"] is False and paused["isError"] is False, (tool_text(renamed), tool_text(paused))
    assert tool_json(renamed)["site"]["display_name"] == "Acme Clearance"
    assert tool_json(paused)["site"]["status"] == "paused"
    assert _name_of(shop.new_session, shop.ids["second"]) == "Acme Clearance"
    assert _count(shop.new_session, GRANTS, w=shop.ws) == 0


def test_a_keys_rename_of_the_default_site_waits_and_changes_nothing(shop):
    reply = _run(shop, _key(shop, WRITE), UPDATE, {"site_id": shop.ids["first"], "display_name": "Acme Renamed"})
    assert reply["isError"] is False, tool_text(reply)
    assert tool_json(reply)["waiting_on_a_person"] is True
    assert _count(shop.new_session, GRANTS, w=shop.ws) == 1
    assert _name_of(shop.new_session, shop.ids["first"]) == "Acme Doors"


def test_a_change_the_rule_refuses_is_answered_in_its_sentence_and_nobody_is_asked(shop):
    key = _key(shop, WRITE)
    cases = ((NO_FIELDS, {"site_id": shop.ids["second"]}),
             (STATUS_UNKNOWN, {"site_id": shop.ids["second"], "status": "error"}),
             (NAME_REQUIRED, {"site_id": shop.ids["first"], "display_name": ""}),
             (SITE_NOT_FOUND, {"site_id": shop.ids["theirs"], "display_name": "Mine now"}),
             (SITE_ID_NOT_A_UUID, {"site_id": None, "display_name": "Acme"}))
    for sentence, params in cases:
        reply = _run(shop, key, UPDATE, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), params
    assert _count(shop.new_session, GRANTS, w=shop.ws) == 0
    assert _name_of(shop.new_session, shop.ids["theirs"]) == "Elsewhere Shop"


def test_a_key_without_the_scope_is_refused_each_action(shop):
    other, reader = _key(shop, OTHER), _key(shop, READ)
    calls = ((LIST, {}), (GET, {"site_id": shop.ids["first"]}),
             (CREATE, {"type": "custom", "display_name": "Acme"}),
             (UPDATE, {"site_id": shop.ids["second"], "status": "paused"}))
    for action, params in calls:
        reply = _run(shop, other, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    for action, params in calls[2:]:
        reply = _run(shop, reader, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert _count(shop.new_session, SITES, w=shop.ws) == 2


# ── the run after a yes, the card, and when a call waits ──────────────────────


def _on_a_keys_turn(shop, call):
    from core.security.surface import SERVER_KEY, turn_surface

    s = shop.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
            return call(s)
    finally:
        s.close()


def test_the_granted_run_makes_the_first_site_and_meets_the_rule_again(shop):
    from modules.tools.discovery.handlers_sites import create_workspace_site

    made = _on_a_keys_turn(shop, lambda s: asyncio.run(create_workspace_site(
        s, UUID(shop.bare), {"type": "wix", "display_name": "Bare Shop"})))
    assert made["success"] is True and made["site"]["is_default"] is True
    assert "workspace_id" not in made["site"] and _count(shop.new_session, SITES, w=shop.bare) == 1
    again = _on_a_keys_turn(shop, lambda s: asyncio.run(create_workspace_site(
        s, UUID(shop.bare), {"type": "wix", "display_name": "", "external_id": None})))
    assert again == {"success": False, "error": NAME_REQUIRED}


def test_when_a_keys_call_waits(shop):
    from modules.tools.discovery.site_key_writes import key_waits

    def waits(ws, action, params):
        return _on_a_keys_turn(shop, lambda s: key_waits(s, UUID(ws), action, params))

    assert waits(shop.bare, CREATE, {"type": "custom", "display_name": "First"}) is True
    assert waits(shop.ws, CREATE, {"type": "custom", "display_name": "Third"}) is False
    assert waits(shop.ws, UPDATE, {"site_id": shop.ids["first"], "display_name": "New"}) is True
    assert waits(shop.ws, UPDATE, {"site_id": shop.ids["second"], "display_name": "New"}) is False
    assert waits(shop.ws, UPDATE, {"site_id": shop.ids["first"], "status": "paused"}) is False


def test_the_card_names_the_site_and_what_the_call_does(shop):
    from modules.tools.discovery.site_key_writes import site_targets
    from modules.tools.execution.subject_targets import named_subject

    def card(ws, action, params):
        return named_subject(_on_a_keys_turn(shop, lambda s: site_targets(s, UUID(ws), params, action)))

    first = card(shop.bare, CREATE, {"type": "custom", "display_name": "Bare Shop"})
    assert first.startswith(" on 'Bare Shop' (new custom Site") and "AI notice names it" in first
    rename = card(shop.ws, UPDATE, {"site_id": shop.ids["first"], "display_name": "Acme Renamed"})
    assert rename.startswith(" on 'Acme Doors' (shopify Site") and "renamed to 'Acme Renamed'" in rename
    assert card(shop.ws, UPDATE, {"site_id": shop.ids["theirs"], "display_name": "X"}) == ""
    s = shop.new_session()
    try:
        assert site_targets(s, UUID(shop.ws), {"type": "custom", "display_name": "Off"}, CREATE) == []
    finally:
        s.close()


def test_the_approval_reads_the_site_through_the_shared_card_namer(shop):
    """An approval's subject comes from ``resolve_targets``, which asks every category's namer in turn: the
    Site is the one thing it names for these two calls, and nothing is reported missing."""
    from modules.tools.execution.subject_targets import named_subject, resolve_targets

    def asked(ws, action, params):
        return _on_a_keys_turn(shop, lambda s: resolve_targets(s, UUID(ws), params, action))

    found, missing = asked(shop.bare, CREATE, {"type": "custom", "display_name": "Bare Shop"})
    assert missing == [] and [t.param for t in found] == ["display_name"]
    assert named_subject(found).startswith(" on 'Bare Shop' (new custom Site")
    found, missing = asked(shop.ws, UPDATE, {"site_id": shop.ids["first"], "display_name": "Acme Renamed"})
    assert missing == [] and [(t.param, t.ident) for t in found] == [("site_id", shop.ids["first"])]
    assert named_subject(found).startswith(" on 'Acme Doors' (shopify Site")
