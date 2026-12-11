"""PRD-299 wave 3 (widgets): a server key reads and sets the chat widget's visitor settings.

Through POST /api/v1/mcp, with real keys:

- platform_get_widget_config (widgets:read) gives the two visitor settings as stored and the AI notice as the handler
  builds it, without the callback block (where a visitor's callback request goes), and names the two settings a key
  may set;
- platform_update_widget_config (widgets:write) runs on the call for ``widget_proactive`` and ``cart_idle`` alone, in
  the widget's own shape, recorded in the key's workspace and no other, and answers with the previous value as stored;
- ``callback`` and ``ai_disclosure`` are refused by name, as is any other setting, a name the widget does not read, a
  value of another type or past its bound, switching the opener's consent check off, and a value too long;
- a key without the scope is refused each;
- where a Site's settings serve the widget, a key's change is written to that Site and a key reads what the public
  config route then serves; where no Site's settings do, the workspace's settings, as before;
- a key's object is merged over the stored block, whose other fields stay, and the opener's block always keeps
  ``respect_consent``;
- any other turn reads and sets as before.
"""
from __future__ import annotations

import asyncio
import json
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.widget_key_writes import (
    KEY_WIDGET_CONFIG_CHARS,
    KEYS_SETTINGS,
    NOT_A_NAME,
    NOT_A_SETTING,
    NOT_A_VALUE,
    OWNERS_SETTING,
    OWNERS_SETTINGS,
    SHAPES,
    TOO_LARGE,
)
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

KEY_SCOPES = ("mcp:connect", "widgets:read", "widgets:write")
GET, UPDATE = "platform_get_widget_config", "platform_update_widget_config"
TABLES = ("sites", "approval_grants", "tool_execution_logs", "sdk_api_keys")
HOOK = "https://hooks.example.invalid/prd299-callbacks"
PROACTIVE = {"enabled": False, "page_types": ["product"], "triggers": [{"type": "time_on_page", "seconds": 20}],
             "frequency_cap": {"scope": "product_session", "max_pops": 1}, "respect_consent": True}
CART_IDLE = {"enabled": False, "idle_seconds": 60, "greeting": "Any questions?",
             "frequency_cap": {"scope": "session", "max_pops": 1}}
# The destination is in the shape the dispatcher sends to and the Sites route accepts: named by ``platform``.
CALLBACK = {"enabled": True, "intent_phrases": ["call me"],
            "destinations": [{"platform": "webhook", "webhook_url": HOOK}]}
STORED = {"widget_proactive": PROACTIVE, "cart_idle": CART_IDLE, "callback": CALLBACK}
NEW_CART_IDLE = {"enabled": True, "idle_seconds": 45, "greeting": "Need a hand before you check out?",
                 "frequency_cap": {"scope": "day", "max_pops": 2}}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.sites import Site

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    Site.__table__.create(eng, checkfirst=True)  # a test database built before the table
    yield eng
    eng.dispose()


def _store(new_session, ws, settings=None):
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps(STORED if settings is None else settings), "w": ws})
    s.commit()
    s.close()


@pytest.fixture
def shopfront(new_session, monkeypatch):
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-widgets"), make_workspace(new_session, "prd299-widgets-other")
    for each in (ws, other):
        _store(new_session, each)
    key = mint_server_key(new_session, ws, KEY_SCOPES)
    yield {"ws": ws, "other": other, "key": key["key"], "client": route_client(monkeypatch), "new_session": new_session}
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _stored(shopfront, ws=None):
    s = shopfront["new_session"]()
    try:
        return s.execute(text("SELECT settings FROM workspaces WHERE id = CAST(:w AS uuid)"),
                         {"w": ws or shopfront["ws"]}).scalar() or {}
    finally:
        s.close()


def _grants(shopfront):
    s = shopfront["new_session"]()
    try:
        return s.execute(text("SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": shopfront["ws"]}).scalar()
    finally:
        s.close()


def _set(shopfront, key_name, config, key=None):
    return call_tool(shopfront["client"], key or shopfront["key"], "run_action",
                     {"action": UPDATE, "params": {"key": key_name, "config": config}})


def _refused(shopfront, key_name, config):
    reply = _set(shopfront, key_name, config)
    assert reply["isError"] is True, tool_text(reply)
    assert _stored(shopfront) == STORED
    return tool_text(reply)


def _handler(name, ws, params):
    from modules.tools.discovery import handlers_widgets

    return asyncio.run(getattr(handlers_widgets, name)(*ws, params))


def test_a_key_reads_the_visitor_settings_and_the_notice_without_the_callback_block(shopfront):
    reply = call_tool(shopfront["client"], shopfront["key"], GET, {})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    config = answer["widget_config"]
    assert set(config) == {"widget_proactive", "cart_idle", "ai_disclosure"}
    assert (config["widget_proactive"], config["cart_idle"]) == (PROACTIVE, CART_IDLE)
    assert config["ai_disclosure"]["badge"] and config["ai_disclosure"]["line"]
    assert answer["configurable_keys"] == list(KEYS_SETTINGS)
    assert HOOK not in tool_text(reply) and "call me" not in tool_text(reply)


def test_any_other_turn_reads_the_widget_settings_as_before(shopfront):
    s = shopfront["new_session"]()
    try:
        answer = _handler("get_widget_config", (s, UUID(shopfront["ws"])), {})
    finally:
        s.close()
    assert answer["widget_config"]["callback"] == CALLBACK
    assert "callback" in answer["configurable_keys"] and "ai_disclosure" in answer["configurable_keys"]


def test_a_key_sets_a_visitor_setting_on_the_call_in_its_own_workspace(shopfront):
    reply = _set(shopfront, "cart_idle", NEW_CART_IDLE)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)  # the route says a success by isError: its answer carries no "success"
    assert (answer["key"], answer["config"], answer["previous"]) == ("cart_idle", NEW_CART_IDLE, CART_IDLE)
    assert _stored(shopfront) == {**STORED, "cart_idle": NEW_CART_IDLE}
    assert _stored(shopfront, shopfront["other"]) == STORED and _grants(shopfront) == 0


def test_a_key_sets_the_product_page_opener_in_the_widgets_shape(shopfront):
    opener = {**PROACTIVE, "enabled": True, "triggers": [{"type": "scroll_depth", "percent": 50}],
              "greeting_source": "canned", "canned_fallback": "Looking for a size?", "agent_timeout_ms": 1500,
              "popup_style": "slide_in_card", "dismissal_persistence": "day"}
    assert _set(shopfront, "widget_proactive", opener)["isError"] is False
    assert _stored(shopfront)["widget_proactive"] == opener


@pytest.mark.parametrize("key_name", sorted(OWNERS_SETTINGS))
def test_the_owners_widget_settings_are_refused_by_name(shopfront, key_name):
    config = {"line": "You are chatting with an AI."} if key_name == "ai_disclosure" else CALLBACK
    said = _refused(shopfront, key_name, config)
    assert said == OWNERS_SETTING.format(key=key_name, why=OWNERS_SETTINGS[key_name])


def _what(setting, name):
    return SHAPES[setting][name].what


@pytest.mark.parametrize(("key_name", "config", "said"), [
    ("theme", {"colour": "red"}, NOT_A_SETTING.format(key="theme")),
    ("cart_idle", {**NEW_CART_IDLE, "webhook_url": HOOK}, NOT_A_NAME.format(name="cart_idle.webhook_url")),
    ("cart_idle", {"idle_seconds": "45"}, NOT_A_VALUE.format(name="cart_idle.idle_seconds",
                                                             what=_what("cart_idle", "idle_seconds"))),
    ("cart_idle", {"idle_seconds": 5}, NOT_A_VALUE.format(name="cart_idle.idle_seconds",
                                                          what=_what("cart_idle", "idle_seconds"))),
    ("cart_idle", {"greeting": "x" * 501}, NOT_A_VALUE.format(name="cart_idle.greeting",
                                                              what=_what("cart_idle", "greeting"))),
    ("widget_proactive", {"respect_consent": False}, NOT_A_VALUE.format(
        name="widget_proactive.respect_consent", what=_what("widget_proactive", "respect_consent"))),
    ("widget_proactive", {"triggers": [{"type": "on_load"}]}, NOT_A_VALUE.format(
        name="widget_proactive.triggers[0].type", what=SHAPES["widget_proactive"]["triggers"].item["type"].what)),
    ("widget_proactive", {"frequency_cap": {"scope": "day", "max_pops": 1, "per": "ip"}},
     NOT_A_NAME.format(name="widget_proactive.frequency_cap.per")),
    ("widget_proactive", {"enabled": 1}, NOT_A_VALUE.format(name="widget_proactive.enabled",
                                                            what=_what("widget_proactive", "enabled"))),
    ("cart_idle", {"colour": "x" * (KEY_WIDGET_CONFIG_CHARS + 1)}, TOO_LARGE.format(limit=KEY_WIDGET_CONFIG_CHARS)),
], ids=["another-setting", "a-name-it-does-not-read", "a-number-as-text", "below-its-range", "a-long-greeting",
        "consent-check-off", "an-unknown-trigger", "an-unknown-inner-name", "a-number-for-a-switch", "too-long"])
def test_anything_outside_the_widgets_shape_is_refused_by_name_and_nothing_is_stored(shopfront, key_name, config,
                                                                                      said):
    assert _refused(shopfront, key_name, config) == said


def test_a_key_without_the_widget_scopes_is_refused_each(shopfront):
    key = mint_server_key(shopfront["new_session"], shopfront["ws"], ("mcp:connect", "settings:read"))["key"]
    for reply in (call_tool(shopfront["client"], key, GET, {}), _set(shopfront, "cart_idle", NEW_CART_IDLE, key=key)):
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    reader = mint_server_key(shopfront["new_session"], shopfront["ws"], ("mcp:connect", "widgets:read"))["key"]
    reply = _set(shopfront, "cart_idle", NEW_CART_IDLE, key=reader)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _stored(shopfront) == STORED


def test_any_other_turn_sets_a_widget_setting_as_before(shopfront):
    s = shopfront["new_session"]()
    try:
        out = _handler("update_widget_config", (s, UUID(shopfront["ws"])), {"key": "callback", "config": CALLBACK})
    finally:
        s.close()
    assert out["success"] is True and out["previous"] == CALLBACK


SITE_PROACTIVE = {**PROACTIVE, "enabled": True, "popup_style": "corner_bubble"}
SITE_CART_IDLE = {**CART_IDLE, "idle_seconds": 120, "greeting": "Still deciding?"}
SITE_STORED = {"widget_proactive": SITE_PROACTIVE, "cart_idle": SITE_CART_IDLE, "callback": CALLBACK}


def _add_site(shopfront, settings, ws=None):
    s = shopfront["new_session"]()
    s.execute(text("INSERT INTO sites (id, workspace_id, type, display_name, settings) VALUES "
                   "(CAST(:id AS uuid), CAST(:w AS uuid), 'custom', 'Acme Fire Doors', CAST(:s AS jsonb))"),
              {"id": str(uuid4()), "w": ws or shopfront["ws"], "s": json.dumps(settings)})
    s.commit()
    s.close()


def _site_settings(shopfront, ws=None):
    s = shopfront["new_session"]()
    try:
        return s.execute(text("SELECT settings FROM sites WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": ws or shopfront["ws"]}).scalar()
    finally:
        s.close()


def _served(shopfront):
    from api.widgets.config import resolve_widget_config

    s = shopfront["new_session"]()
    try:
        return resolve_widget_config(s, UUID(shopfront["ws"]))
    finally:
        s.close()


def _read(shopfront):
    reply = call_tool(shopfront["client"], shopfront["key"], GET, {})
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)["widget_config"]


def test_a_key_reads_what_the_widget_is_served_from_its_site(shopfront):
    _add_site(shopfront, SITE_STORED)
    config = _read(shopfront)
    assert (config["widget_proactive"], config["cart_idle"]) == (SITE_PROACTIVE, SITE_CART_IDLE)
    assert config == {name: value for name, value in _served(shopfront).items() if name != "callback"}


def test_a_keys_change_is_written_to_the_site_the_widget_is_served_from(shopfront):
    _add_site(shopfront, SITE_STORED)
    _add_site(shopfront, SITE_STORED, ws=shopfront["other"])
    answer = tool_json(_set(shopfront, "cart_idle", NEW_CART_IDLE))
    assert (answer["config"], answer["previous"]) == (NEW_CART_IDLE, SITE_CART_IDLE)
    assert _served(shopfront)["cart_idle"] == NEW_CART_IDLE
    assert _read(shopfront)["cart_idle"] == NEW_CART_IDLE
    assert _site_settings(shopfront) == {**SITE_STORED, "cart_idle": NEW_CART_IDLE}
    assert _stored(shopfront) == STORED
    assert _site_settings(shopfront, shopfront["other"]) == SITE_STORED


def test_a_site_with_no_settings_leaves_a_keys_change_on_the_workspace_as_before(shopfront):
    _add_site(shopfront, {})
    assert _set(shopfront, "cart_idle", NEW_CART_IDLE)["isError"] is False
    assert _stored(shopfront) == {**STORED, "cart_idle": NEW_CART_IDLE}
    assert _site_settings(shopfront) == {}
    assert _served(shopfront)["cart_idle"] == NEW_CART_IDLE == _read(shopfront)["cart_idle"]


def test_a_keys_change_keeps_the_stored_blocks_other_fields(shopfront):
    stored_block = {**PROACTIVE, "launcher_label": "Ask us", "dismissal_persistence": "day"}
    _store(shopfront["new_session"], shopfront["ws"], {**STORED, "widget_proactive": stored_block})
    answer = tool_json(_set(shopfront, "widget_proactive", {"enabled": True}))
    assert answer["previous"] == stored_block
    assert _stored(shopfront)["widget_proactive"] == {**stored_block, "enabled": True}
    assert _stored(shopfront)["widget_proactive"]["respect_consent"] is True


def test_a_key_never_leaves_the_openers_block_without_its_consent_check(shopfront):
    without = {name: value for name, value in PROACTIVE.items() if name != "respect_consent"}
    _store(shopfront["new_session"], shopfront["ws"], {**STORED, "widget_proactive": without})
    assert _set(shopfront, "widget_proactive", {"enabled": True})["isError"] is False
    assert _stored(shopfront)["widget_proactive"] == {**without, "enabled": True, "respect_consent": True}
