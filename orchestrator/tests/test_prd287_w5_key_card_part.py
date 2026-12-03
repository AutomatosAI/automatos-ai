"""PRD-287 US-502 (backend): a successful ``platform_show_key_card`` puts one ``model_key@1`` part on the reply.

- The part is ``{type, provider, label, needs_address, reason}`` and nothing else: never a key, nor any of
  one. It is built from the answer and checked again; an answer whose card is not one gives none.
- One per provider per turn, in the order first asked, after the connect cards; a refused call gives none.
- Through the chat's turn it is saved after the text and sent live on the ``turn_parts`` frame; history
  returns it unchanged, and the model's history, previews and voice never read it as the reply.
- No key reaches a message, a log or the model: a call that carries a key is refused by the handler, and
  neither the saved parts, the tool's answer the model reads, nor the logs hold any of it.

The turn is driven through the follow-up's harness (test_prd268w3_turn_parts.py).
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace as NS

from tests.test_prd268w3_turn_parts import (  # noqa: F401 (_chat_budgets: an autouse fixture)
    WS, _call, _chat_budgets, _live_parts, _Provider, _Router, _turn, _types,
)

SHOW = "platform_show_key_card"
CARD_ANSWER = {"success": True, "name": "the key card",
               "key_card": {"provider": "openai", "label": "OpenAI", "needs_address": False,
                            "reason": "So Analyst can run on GPT-5."},
               "message": "The key card for OpenAI is on the reply."}
CARD = {"type": "model_key@1", "provider": "openai", "label": "OpenAI", "needs_address": False,
        "reason": "So Analyst can run on GPT-5."}
REFUSED = {"success": False, "name": "the key card", "error_code": "keys_kept_to_install",
           "error": "This install does not allow a workspace's own model keys."}
REPLY = "Add your OpenAI key in the card below and Analyst can run."
MADE_UP_KEY = "sk-" + "cd34" * 4   # made up at run time: the shape of a key, never one


def _parts(*outcomes, chips=None):
    from consumers.chatbot.turn_parts import turn_parts

    return turn_parts(NS(content=REPLY, reply_chips=chips), NS(outcomes=list(outcomes)))


# ── the builder ─────────────────────────────────────────────────────────────

def test_a_shown_card_gives_the_part_and_only_its_fields():
    from consumers.chatbot.turn_parts import model_key_part

    assert model_key_part(SHOW, CARD_ANSWER) == CARD
    assert model_key_part(SHOW, {"success": True, "raw_result": CARD_ANSWER}) == CARD   # the chat's envelope
    assert set(CARD) == {"type", "provider", "label", "needs_address", "reason"}


def test_a_refusal_another_call_or_a_card_that_is_not_one_gives_none():
    from consumers.chatbot.turn_parts import model_key_part

    assert _parts((SHOW, {"provider": "openai"}, REFUSED)) == ()
    assert model_key_part("platform_list_llms", CARD_ANSWER) is None
    for broken in ({"provider": "Open AI!"}, {"needs_address": "no"}, {"label": ""}, {"label": MADE_UP_KEY},
                   {"reason": f"use {MADE_UP_KEY}"}):
        card = {**CARD_ANSWER["key_card"], **broken}
        assert model_key_part(SHOW, {**CARD_ANSWER, "key_card": card}) is None, broken


def test_an_answer_carrying_more_than_the_card_puts_only_the_cards_fields_on_the_part():
    from consumers.chatbot.turn_parts import model_key_part

    stuffed = {**CARD_ANSWER, "key_card": {**CARD_ANSWER["key_card"], "api_key": MADE_UP_KEY, "last4": "cd34"}}
    assert model_key_part(SHOW, stuffed) == CARD


def test_one_card_per_provider_in_order_after_the_connect_cards():
    google = {**CARD_ANSWER, "key_card": {**CARD_ANSWER["key_card"], "provider": "google", "label": "Google"}}
    sign_in = {"success": True, "app_name": "GMAIL", "display_name": "Gmail", "status": "sign_in_needed"}

    parts = _parts((SHOW, {}, CARD_ANSWER), ("platform_connect_app", {}, sign_in), (SHOW, {}, google),
                   (SHOW, {}, CARD_ANSWER), chips=["Done", "Not yet"])

    assert _types(parts) == ["reply_chips@1", "connect_app@1", "model_key@1", "model_key@1"]
    assert [part["provider"] for part in parts[2:]] == ["openai", "google"] and parts[2] == CARD


# ── through the chat's turn ─────────────────────────────────────────────────

SHOW_CALL = _call(SHOW, {"provider": "openai", "reason": "So Analyst can run on GPT-5."})


def test_a_turn_that_shows_the_card_saves_it_after_its_text_and_sends_it_live():
    frames, parts = _turn(_Provider(("", [SHOW_CALL]), ([REPLY], None)), _Router(platform_show_key_card=CARD_ANSWER))

    assert _types(parts) == ["receipts", "text", "model_key@1"] and parts[-1] == CARD
    assert _live_parts(frames) == [[CARD]]


def test_a_refused_card_saves_no_part():
    frames, parts = _turn(_Provider(("", [SHOW_CALL]), (["I can't add keys here."], None)),
                          _Router(platform_show_key_card=REFUSED))

    assert "model_key@1" not in _types(parts) and _live_parts(frames) == []


class _Seeing(_Provider):
    """The scripted provider, keeping every message the model is given."""

    def __init__(self, *rounds):
        super().__init__(*rounds)
        self.seen = []

    async def stream(self, messages, tools, on_delta):
        self.seen.extend(json.loads(json.dumps(messages, default=str)))
        return await super().stream(messages, tools, on_delta)


def test_no_key_reaches_a_saved_message_the_models_tool_answer_or_a_log(monkeypatch, caplog):
    from modules.tools.discovery.handlers_model_keys import show_key_card
    from tests.helpers_prd287_w3_read import open_world

    open_world(monkeypatch)
    refused = asyncio.run(show_key_card(None, uuid.uuid4(), {"provider": "openai", "reason": f"it is {MADE_UP_KEY}"}))
    provider = _Seeing(("", [_call(SHOW, {"provider": "openai", "reason": f"it is {MADE_UP_KEY}"})]),
                       (["Type the key into the card, not the chat."], None))

    with caplog.at_level(logging.INFO):
        frames, parts = _turn(provider, _Router(platform_show_key_card=refused))

    tool_answers = [message for message in provider.seen if message.get("role") == "tool"]
    assert tool_answers and MADE_UP_KEY not in json.dumps(tool_answers)
    assert MADE_UP_KEY not in json.dumps(parts) and "model_key@1" not in _types(parts)
    assert MADE_UP_KEY not in caplog.text and _live_parts(frames) == []


# ── the parts, read back ────────────────────────────────────────────────────

def test_history_returns_the_card_unchanged(monkeypatch):
    import api.chat as chat_api

    _frames, parts = _turn(_Provider(("", [SHOW_CALL]), ([REPLY], None)), _Router(platform_show_key_card=CARD_ANSWER))
    message = NS(id="7c1f", role="assistant", parts=parts, attachments=None, source=None,
                 created_at=datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc))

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


def test_the_names_are_the_tools():
    from consumers.chatbot import turn_parts
    from modules.tools.discovery.handlers_model_keys import show_key_card
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS
    from modules.tools.execution.key_card import SHOW_KEY_CARD

    assert PLATFORM_HANDLERS[SHOW_KEY_CARD] is show_key_card and SHOW_KEY_CARD == SHOW
    assert turn_parts.MODEL_KEY_PART == "model_key@1"
