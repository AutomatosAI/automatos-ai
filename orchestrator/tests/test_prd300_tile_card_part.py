"""PRD-300 (the owner's decision of 13 Dec 2026): the dashboard card is saved with the reply as ``dashboard_card@1``.

The shared contract with the web chat: ``{type: "dashboard_card@1", title, described_as, document}``, one card per
reply (the last tile the turn showed), at most 16 KiB of compact JSON, the document one tile's layout and feed
definition and never a figure.

* The part is built from a successful ``platform_show_dashboard_tile``'s answer, directly or through
  ``platform_execute`` (the chat's envelope), and checked again: a refused call, another tool, an oversize card, a
  data model anywhere, more than one tile or feed, a title or a sentence out of bounds give no part, logged.
* The last call of the turn wins; it rides after the key cards.
* Through the chat's turn it is saved after the text and sent live once on the ``turn_parts`` frame; a widget
  visitor gets no frame; history returns it unchanged, and the model's history never reads it as the reply.
* The names it writes are the tool's, the catalogue's and the dashboards service's.
"""
from __future__ import annotations

import copy
import logging
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from modules.tools.execution import dashboard_card
from tests.test_prd268w3_turn_parts import (  # noqa: F401 (_chat_budgets: an autouse fixture)
    WS, _call, _chat_budgets, _live_parts, _Provider, _Router, _turn, _types,
)

SHOW = "platform_show_dashboard_tile"
DOCUMENT = {"version": "1.0", "createSurface": {
    "surfaceId": "dashboard_draft", "catalogId": "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json",
    "components": [{"id": "root", "component": "Stack", "children": ["orders_this_week"]},
                   {"id": "orders_this_week", "component": "Chart", "label": "Orders this week", "kind": "bar",
                    "series": [{"label": "Orders this week",
                                "points": {"@path": "/feeds/orders_this_week/data/points"}}],
                    "feed": "orders_this_week"}],
    "metadata": {"extensions": {"app_automatos_feeds": {"orders_this_week": {
        "source": {"kind": "tool", "app": "SHOP", "action": "SHOP_LIST_ORDERS", "params": {}},
        "shape": {"kind": "series", "rows": "/orders", "x": {"field": "/created_at", "bucket": "day"},
                  "y": {"agg": "count"}},
        "every": 3600}}}}}}
CARD = {"title": "Orders this week", "described_as": "Chart our orders this week.", "document": DOCUMENT}
ANSWER = {"success": True, "status": "ok", "shown_as": "Chart", "label": "Orders this week", "data_outline": None,
          "message": "The tile is drawn under your reply.", "frontend_data": {"dashboard_card": CARD}}
PART = {"type": "dashboard_card@1", **CARD}
REFUSED = {"success": False, "error": "The tile was not shown: the feed did not read."}
REPLY = "Here are this week's orders, day by day."


def _parts(*outcomes):
    from consumers.chatbot.turn_parts import turn_parts

    return turn_parts(NS(content=REPLY, reply_chips=None), NS(outcomes=list(outcomes)))


def _answer(**card):
    return {**ANSWER, "frontend_data": {"dashboard_card": {**CARD, **card}}}


def _with_create(**create):
    document = copy.deepcopy(DOCUMENT)
    document["createSurface"].update(create)
    return document


# ── the builder ───────────────────────────────────────────────────────────────

def test_a_shown_tile_gives_the_part_and_only_its_fields():
    from consumers.chatbot.turn_parts import dashboard_card_part

    assert dashboard_card_part(SHOW, ANSWER) == PART
    assert dashboard_card_part(SHOW, {"success": True, "raw_result": ANSWER}) == PART      # the chat's envelope
    assert set(PART) == {"type", "title", "described_as", "document"}


def test_the_part_shares_nothing_with_the_answer():
    from consumers.chatbot.turn_parts import dashboard_card_part

    part = dashboard_card_part(SHOW, ANSWER)
    part["document"]["createSurface"]["components"].clear()
    assert DOCUMENT["createSurface"]["components"]


def test_a_refusal_or_another_call_gives_none():
    from consumers.chatbot.turn_parts import dashboard_card_part

    assert _parts((SHOW, {}, REFUSED)) == ()
    assert dashboard_card_part("platform_draft_dashboard", ANSWER) is None
    assert dashboard_card_part(SHOW, {**ANSWER, "frontend_data": None}) is None


@pytest.mark.parametrize("card", [
    {"title": ""}, {"title": "x" * 121}, {"title": 7}, {"described_as": "x" * 2001}, {"described_as": 5},
    {"document": None}, {"document": {"version": "1.0"}},
    {"document": _with_create(components=[*DOCUMENT["createSurface"]["components"],
                                          {"id": "more", "component": "Text", "text": "More"}])},
    {"document": _with_create(metadata={"extensions": {"app_automatos_feeds": {"a": {}, "b": {}}}})},
    {"document": {**DOCUMENT, "dataModel": {"feeds": {}}}},
    {"document": _with_create(components=[{"id": "root", "component": "Stack", "children": ["t"]},
                                          {"id": "t", "component": "Stat", "label": "T",
                                           "value": {"updateDataModel": 4}}])},
    {"document": _with_create(catalogId="nul \x00 inside")},
    {"document": _with_create(catalogId="x" * (16 * 1024))},
    {"document": _with_create(catalogId=float("nan"))}])
def test_a_card_that_is_not_one_gives_none_and_is_logged(card, caplog):
    from consumers.chatbot.turn_parts import dashboard_card_part

    with caplog.at_level(logging.WARNING):
        assert dashboard_card_part(SHOW, _answer(**card)) is None
    assert "holds no card that fits" in caplog.text


def test_a_title_is_trimmed_and_an_empty_sentence_is_none():
    from consumers.chatbot.turn_parts import dashboard_card_part

    part = dashboard_card_part(SHOW, _answer(title="  Orders this week ", described_as="   "))
    assert (part["title"], part["described_as"]) == ("Orders this week", None)


def test_one_card_the_last_after_the_key_cards():
    second = _answer(title="Orders by day")
    key_card = {"success": True, "key_card": {"provider": "openai", "label": "OpenAI", "needs_address": False,
                                              "reason": "So Analyst can run."}}

    parts = _parts((SHOW, {}, ANSWER), ("platform_show_key_card", {}, key_card), (SHOW, {}, second),
                   (SHOW, {}, REFUSED))

    assert _types(parts) == ["model_key@1", "dashboard_card@1"] and parts[-1]["title"] == "Orders by day"


# ── through the chat's turn ───────────────────────────────────────────────────

SHOW_CALL = _call(SHOW, {"label": "Orders this week", "feed": {}})


def test_a_turn_that_shows_a_tile_saves_it_after_its_text_and_sends_it_live_once():
    frames, parts = _turn(_Provider(("", [SHOW_CALL]), ([REPLY], None)), _Router(platform_show_dashboard_tile=ANSWER))

    assert _types(parts) == ["receipts", "text", "dashboard_card@1"] and parts[-1] == PART
    assert _live_parts(frames) == [[PART]]


def test_a_refused_tile_saves_no_part():
    frames, parts = _turn(_Provider(("", [SHOW_CALL]), (["The feed did not read."], None)),
                          _Router(platform_show_dashboard_tile=REFUSED))

    assert "dashboard_card@1" not in _types(parts) and _live_parts(frames) == []


def test_a_widget_visitors_turn_sends_no_frame():
    frames, _parts_saved = _turn(_Provider(("", [SHOW_CALL]), ([REPLY], None)),
                                 _Router(platform_show_dashboard_tile=ANSWER), widget=True)

    assert _live_parts(frames) == []


def test_history_returns_the_card_unchanged(monkeypatch):
    import api.chat as chat_api

    _frames, parts = _turn(_Provider(("", [SHOW_CALL]), ([REPLY], None)), _Router(platform_show_dashboard_tile=ANSWER))
    message = NS(id="7c1f", role="assistant", parts=parts, attachments=None, source=None,
                 created_at=datetime(2026, 12, 13, 15, 0, tzinfo=timezone.utc))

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
    assert got["parts"] == parts and got["parts"][-1] == PART


def test_the_card_is_never_read_as_the_reply():
    from api.chat import _parts_text
    from modules.context.sections.conversation import _parts_to_text

    parts = [{"type": "text", "text": REPLY}, PART]
    assert _parts_to_text(parts) == REPLY and _parts_text(parts) == REPLY


# ── the names ─────────────────────────────────────────────────────────────────

def test_the_names_are_the_tools_the_catalogues_and_the_services():
    from consumers.chatbot import turn_parts
    from core.models.dashboards import DASHBOARD_TITLE_MAX
    from modules.tools.discovery.handlers_dashboards import show_dashboard_tile_tool
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS
    from modules.tools.formatting import dashboard_draft
    from services.a2ui_pages.catalogue import FEEDS_EXTENSION
    from services.dashboards.records import DESCRIBED_AS_MAX

    assert PLATFORM_HANDLERS[dashboard_card.SHOW_TILE] is show_dashboard_tile_tool and dashboard_card.SHOW_TILE == SHOW
    assert turn_parts.DASHBOARD_CARD_PART == dashboard_card.DASHBOARD_CARD_PART == "dashboard_card@1"
    assert dashboard_card.CARD_KEY == dashboard_draft.CARD_KEY == "dashboard_card"
    assert dashboard_card.FEEDS_EXTENSION == FEEDS_EXTENSION
    assert (dashboard_card.TITLE_MAX, dashboard_card.DESCRIBED_AS_MAX) == (DASHBOARD_TITLE_MAX, DESCRIBED_AS_MAX)
    assert dashboard_card.CARD_MAX_BYTES == 16 * 1024
