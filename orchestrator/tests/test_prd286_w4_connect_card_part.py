"""PRD-286 Wave 4 (US-401: "Web chat draws the connect card for a connect answer").

A turn whose ``platform_connect_app`` answered ``sign_in_needed`` saves, after its text, one
``{type: 'connect_app@1', app_name, display_name}`` part per app, and sends it live on the turn's
``turn_parts`` frame, as ``follow_up@1`` goes (``consumers/chatbot/turn_parts.py``). The web chat
draws the connect card from it; the card starts its own sign-in, so the part never carries the link.
An app connected already, or a refused call, gets no part. (Since then an assignment of an app that
is not connected gives the same part: test_prd286_connect_card_on_assign.py.)

The turn is driven through the same harness as the follow-up's (test_prd268w3_turn_parts.py).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace as NS

from tests.test_prd268w3_turn_parts import (  # noqa: F401 (_chat_budgets: an autouse fixture)
    WS, _call, _chat_budgets, _live_parts, _Provider, _Router, _turn, _types,
)

CONNECT = "platform_connect_app"
LINK = "https://connect.composio.example/link"
SIGN_IN = {"success": True, "app_name": "GMAIL", "display_name": "Gmail", "status": "sign_in_needed",
           "connect_url": LINK, "expires_in_minutes": 10,
           "message": "Gmail needs a sign-in: open the link to connect it. The link works for 10 minutes.",
           "note": "Give the person connect_url."}
CONNECTED = {"success": True, "app_name": "GMAIL", "display_name": "Gmail", "status": "connected",
             "message": "Gmail is connected for this workspace."}
REFUSED = {"success": False, "error": "Could not start connecting Gmail. Nothing was changed; try again in a moment."}
CARD = {"type": "connect_app@1", "app_name": "GMAIL", "display_name": "Gmail"}
REPLY = "Here is the sign-in for Gmail: use the card below."


def _tracker(*outcomes):
    return NS(outcomes=list(outcomes))


def _parts(*outcomes):
    from consumers.chatbot.turn_parts import turn_parts

    return turn_parts(NS(content=REPLY, reply_chips=None), _tracker(*outcomes))


# ── the builder ─────────────────────────────────────────────────────────────

def test_a_sign_in_answer_gives_the_card_without_its_link():
    from consumers.chatbot.turn_parts import connect_app_part

    assert connect_app_part(CONNECT, SIGN_IN) == CARD
    assert connect_app_part(CONNECT, {"success": True, "raw_result": SIGN_IN}) == CARD   # the chat's envelope
    assert LINK not in json.dumps(_parts((CONNECT, {"app_name": "gmail"}, SIGN_IN)))


def test_an_app_connected_already_or_a_refusal_gives_none():
    assert _parts((CONNECT, {"app_name": "gmail"}, CONNECTED)) == ()
    assert _parts((CONNECT, {"app_name": "gmail"}, REFUSED)) == ()
    assert _parts((CONNECT, {}, {"success": False, "raw_result": {**SIGN_IN, "success": False}})) == ()


def test_another_call_or_an_answer_naming_no_app_gives_none():
    from consumers.chatbot.turn_parts import connect_app_part

    assert connect_app_part("platform_list_connected_apps", SIGN_IN) is None
    assert connect_app_part(CONNECT, {**SIGN_IN, "app_name": "  "}) is None
    assert connect_app_part(CONNECT, {**SIGN_IN, "display_name": None}) == {**CARD, "display_name": "GMAIL"}


def test_two_asks_for_one_app_are_one_card_and_each_app_has_its_own_in_order():
    slack = {**SIGN_IN, "app_name": "SLACK", "display_name": "Slack"}
    parts = _parts((CONNECT, {}, SIGN_IN), (CONNECT, {}, slack), (" platform_connect_app", {}, SIGN_IN),
                   (CONNECT, {}, CONNECTED))

    assert parts == (CARD, {"type": "connect_app@1", "app_name": "SLACK", "display_name": "Slack"})


def test_the_cards_come_after_the_chips_and_the_follow_ups():
    from consumers.chatbot.turn_parts import turn_parts

    at = "2026-10-30T15:10:00+00:00"
    tracker = _tracker((CONNECT, {}, SIGN_IN),
                       ("platform_schedule_follow_up", {}, {"success": True, "follow_up_id": 9, "at": at}))
    parts = turn_parts(NS(content=REPLY, reply_chips=["Done", "Not yet"]), tracker)

    assert _types(parts) == ["reply_chips@1", "follow_up@1", "connect_app@1"] and parts[-1] == CARD


# ── through the chat's turn ─────────────────────────────────────────────────

CONNECT_CALL = _call(CONNECT, {"app_name": "gmail"})


def test_a_connecting_turn_saves_the_card_after_its_text_and_sends_it_live():
    provider = _Provider(("", [CONNECT_CALL]), ([REPLY], None))
    frames, parts = _turn(provider, _Router(platform_connect_app=SIGN_IN))

    assert _types(parts) == ["receipts", "text", "connect_app@1"] and parts[-1] == CARD
    assert _live_parts(frames) == [[CARD]]
    assert LINK not in json.dumps(parts)


def test_a_turn_whose_app_was_connected_already_saves_no_card():
    provider = _Provider(("", [CONNECT_CALL]), (["Gmail is ready to use."], None))
    frames, parts = _turn(provider, _Router(platform_connect_app=CONNECTED))

    assert "connect_app@1" not in _types(parts) and _live_parts(frames) == []


def test_a_refused_connect_saves_no_card():
    provider = _Provider(("", [CONNECT_CALL]), (["I could not start that."], None))
    frames, parts = _turn(provider, _Router(platform_connect_app=REFUSED))

    assert "connect_app@1" not in _types(parts) and _live_parts(frames) == []


# ── the parts, read back ────────────────────────────────────────────────────

def test_history_returns_the_card_unchanged(monkeypatch):
    import api.chat as chat_api

    _frames, parts = _turn(_Provider(("", [CONNECT_CALL]), ([REPLY], None)), _Router(platform_connect_app=SIGN_IN))
    message = NS(id="7c1f", role="assistant", parts=parts, attachments=None, source=None,
                 created_at=datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc))

    class _Chats:
        def __init__(self, db):
            pass

        def get_chat(self, chat_id, workspace_id=None):
            return NS(user_id=7)

        def get_messages_by_chat_id(self, chat_id):
            return [message]
    monkeypatch.setattr(chat_api, "ChatService", _Chats)
    monkeypatch.setattr(chat_api, "get_user_id", lambda db, ctx: 7)

    (got,) = chat_api.get_chat_messages("chat-1", ctx=NS(workspace_id=WS), db=None)
    assert got["parts"] == parts and got["parts"][-1] == CARD


def test_the_card_is_never_read_as_the_reply():
    from api.chat import _parts_text
    from modules.context.sections.conversation import _parts_to_text

    parts = [{"type": "text", "text": REPLY}, CARD]
    assert _parts_to_text(parts) == REPLY and _parts_text(parts) == REPLY


# ── the seams ───────────────────────────────────────────────────────────────

def test_the_names_are_the_tools():
    from consumers.chatbot import turn_parts
    from modules.tools.discovery import handlers_connections
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS
    from modules.tools.execution.call_effects import SIGN_IN_NEEDED

    assert PLATFORM_HANDLERS[turn_parts.CONNECT_APP] is handlers_connections.connect_app
    assert turn_parts.SIGN_IN_NEEDED is SIGN_IN_NEEDED, "one definition, in call_effects"
    assert not hasattr(handlers_connections, "STATUS_SIGN_IN_NEEDED")
    answer = handlers_connections._connect_answer("GMAIL", "Gmail", {"redirect_url": LINK})
    assert answer["status"] == SIGN_IN_NEEDED
    assert turn_parts.CONNECT_APP_PART == "connect_app@1"
