"""PRD-286 Wave 4 (US-401, §4.6) — what Auto may say after connecting or disconnecting an app,
and where the two new actions are offered.

- A "connected" claim is backed by a connect that connected. ``platform_connect_app`` answering
  ``sign_in_needed`` only handed over a link, so "I've connected Gmail" after it gets the not-done
  line, and its receipt says "sign-in link given, not connected yet".
- A "disconnected" claim is backed only by a disconnect.
- A blank reply's account says what the call did in plain words ("App connected", the sign-in
  message), never "connected" for a link.
- Both actions are registered with their handlers, admin-only (so an editor's chat is never offered
  them), in the dispatcher's enum and the prompt catalogue for an owner or admin, refused on a how-to
  question, and the disconnect's card names the app and the agents that keep it.
- ``platform_list_connected_apps`` points Auto at both.
"""
from __future__ import annotations

import pytest

from consumers.chatbot.claims_backed import claims
from consumers.chatbot.receipts import DONE, WRITE, build_receipts
from tests.helpers_receipts_rule import call, line, tracker_of

CONNECT, DISCONNECT = "platform_connect_app", "platform_disconnect_app"
PARAMS = {"app_name": "gmail"}
SIGN_IN = {"success": True, "app_name": "GMAIL", "display_name": "Gmail", "status": "sign_in_needed",
           "connect_url": "https://connect.composio.example/link", "expires_in_minutes": 10,
           "message": "Gmail needs a sign-in: open the link to connect it. The link works for 10 minutes.",
           "note": "Give the person connect_url."}
CONNECTED = {"success": True, "app_name": "GMAIL", "display_name": "Gmail", "status": "connected",
             "message": "Gmail is connected for this workspace."}
DISCONNECTED = {"success": True, "status": "disconnected", "app_name": "GMAIL", "display_name": "Gmail",
                "agents": [], "message": "Gmail is disconnected. No agent has it assigned."}


def _named(verb):
    return f"Just to be clear: I haven't {verb} anything in this reply. Ask me again if you want it done."


def _done(*calls):
    return [r for r in build_receipts(tracker_of(calls)) if r["kind"] == WRITE and r["status"] == DONE]


# --- E: the claim rules ---------------------------------------------------------------------


@pytest.mark.parametrize("answer", ["I've connected Gmail.", "I've connected your Gmail account for the workspace."])
def test_a_sign_in_link_never_backs_connected(answer):
    assert [verb for verb, _ in claims(answer)] == ["connected"]
    assert line(answer, call(CONNECT, PARAMS, SIGN_IN)) == _named("connected")


def test_a_connect_that_connected_backs_connected():
    assert line("I've connected Gmail.", call(CONNECT, PARAMS, CONNECTED)) is None


def test_a_channel_connect_still_backs_connected():
    assert line("I've connected your Instagram account.", call("platform_connect_channel", {"channel": "instagram"})) is None


def test_a_disconnect_backs_disconnected():
    assert [verb for verb, _ in claims("I've disconnected Gmail.")] == ["disconnected"]
    assert line("I've disconnected Gmail.", call(DISCONNECT, PARAMS, DISCONNECTED)) is None


@pytest.mark.parametrize("other", [
    call("platform_create_task", {"title": "Reorder oat milk"}),
    call(CONNECT, PARAMS, CONNECTED),
    call("platform_store_memory", {"content": "Gmail is for orders."}),
], ids=["a-card", "a-connect", "a-memory"])
def test_disconnected_is_not_backed_by_another_write(other):
    assert line("I've disconnected Gmail.", other) == _named("disconnected")


def test_a_disconnect_never_backs_connected():
    assert line("I've connected Gmail.", call(DISCONNECT, PARAMS, DISCONNECTED)) == _named("connected")


def test_the_sign_in_receipt_says_not_connected_yet():
    from modules.tools.execution.call_effects import SIGN_IN_LINK_ONLY

    (receipt,) = _done(call(CONNECT, PARAMS, SIGN_IN))
    assert SIGN_IN_LINK_ONLY in receipt["effect"] and SIGN_IN_LINK_ONLY == "sign-in link given, not connected yet"
    (connected,) = _done(call(CONNECT, PARAMS, CONNECTED))
    assert SIGN_IN_LINK_ONLY not in connected["effect"]


def test_a_blank_reply_tells_the_person_what_happened_in_plain_words():
    from modules.tools.execution.turn_account import account_of, what_it_did

    assert what_it_did(CONNECT) == "App connected" and what_it_did(DISCONNECT) == "App disconnected"
    signed = account_of([(CONNECT, PARAMS, SIGN_IN)])
    assert SIGN_IN["message"] in signed and "App connected" not in signed
    assert CONNECTED["message"] in account_of([(CONNECT, PARAMS, CONNECTED)])
    assert DISCONNECTED["message"] in account_of([(DISCONNECT, PARAMS, DISCONNECTED)])


# --- Registered, and offered where Auto's tool list is built --------------------------------


def _registry():
    from modules.tools.discovery import get_action_registry

    return get_action_registry()


def _enum(schema):
    return set(schema["function"]["parameters"]["properties"]["action"].get("enum", []))


def test_both_actions_are_registered_with_their_handlers():
    from modules.tools.discovery import handlers_connections
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS

    registry = _registry()
    connect, disconnect = registry.get(CONNECT), registry.get(DISCONNECT)
    assert (connect.permission_level, connect.requires_confirmation, connect.admin_only) == ("write", False, True)
    assert (disconnect.permission_level, disconnect.requires_confirmation, disconnect.admin_only) == (
        "destructive", True, True)
    for action in (connect, disconnect):
        assert action.category == "integrations" and not action.super_admin_only and not action.promoted
        assert action.parameters["required"] == ["app_name"]
    assert PLATFORM_HANDLERS[CONNECT] is handlers_connections.connect_app
    assert PLATFORM_HANDLERS[DISCONNECT] is handlers_connections.disconnect_app


def test_an_owner_or_admin_is_offered_both_and_an_editor_neither():
    """tool_router builds the dispatcher with ``exclude_admin=not is_admin``."""
    registry = _registry()
    for_admins = _enum(registry.to_dispatcher_schema(exclude_admin=False, exclude_promoted=False))
    for_editors = _enum(registry.to_dispatcher_schema(exclude_admin=True, exclude_promoted=False))
    assert {CONNECT, DISCONNECT} <= for_admins
    assert not {CONNECT, DISCONNECT} & for_editors


def test_the_prompt_catalogue_describes_both_for_an_admin_surface():
    registry = _registry()
    full = registry.build_prompt_summary(exclude_admin=False)
    assert CONNECT in full and DISCONNECT in full
    narrowed = registry.build_filtered_prompt_summary([CONNECT, DISCONNECT], exclude_admin=False)
    assert CONNECT in narrowed and DISCONNECT in narrowed
    # Without the admin-only actions, neither has an entry of its own. Their names still appear
    # where another action's description points at them (the connection list, the assignment).
    without_admin = registry.build_prompt_summary(exclude_admin=True)
    assert f"- `{CONNECT}`:" not in without_admin and f"- `{DISCONNECT}`:" not in without_admin


def test_both_are_refused_on_a_how_to_question_and_only_disconnect_waits_for_the_click():
    from modules.tools.discovery import owner_only
    from modules.tools.discovery.question_turns import REFUSED_ON_A_QUESTION

    assert {CONNECT, DISCONNECT} <= set(REFUSED_ON_A_QUESTION)
    assert DISCONNECT in owner_only.OWNER_ONLY_ACTIONS and CONNECT not in owner_only.OWNER_ONLY_ACTIONS
    assert owner_only.VERBS[DISCONNECT] == "disconnect an app from the workspace"


def test_the_disconnect_card_names_the_app_and_the_agents_that_keep_it(monkeypatch):
    import core.composio.workspace_apps as workspace_apps
    from modules.tools.discovery.card_question import READERS, platform_question

    seen = []

    def agents_who_can_use_apps(db, workspace_id, app_names):
        seen.append(workspace_id)
        return {"GMAIL": [{"id": 4, "name": "Inbox Agent"}, {"id": 5, "name": "Orders"}]}
    monkeypatch.setattr(workspace_apps, "agents_who_can_use_apps", agents_who_can_use_apps)

    asked = platform_question(None, "ws-1", DISCONNECT, {"app_name": " gmail"}, "disconnect an app from the workspace")

    assert READERS[DISCONNECT] is not None and seen == ["ws-1"]
    assert "GMAIL, disconnected for the whole workspace" in asked
    assert "agents that keep it assigned and cannot use it until it is connected again: Inbox Agent, Orders" in asked
    monkeypatch.setattr(workspace_apps, "agents_who_can_use_apps", lambda db, ws, apps: {})
    assert "no agent has it assigned" in platform_question(None, "ws-1", DISCONNECT, PARAMS, "disconnect")


def test_the_hierarchy_audit_still_passes():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_hierarchy_gate.py"
    spec = importlib.util.spec_from_file_location("check_hierarchy_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0


# --- D: the listing points at both ----------------------------------------------------------


def test_the_listing_names_both_actions():
    from modules.tools.discovery.handlers_workspace import CONNECTED_APPS_NOTE

    description = _registry().get("platform_list_connected_apps").description
    assert CONNECT in description and DISCONNECT in description
    assert "before saying an app is connected after a sign-in" in description
    assert CONNECT in CONNECTED_APPS_NOTE


def test_the_assign_description_offers_the_connect():
    assert CONNECT in _registry().get("platform_assign_tool_to_agent").description
