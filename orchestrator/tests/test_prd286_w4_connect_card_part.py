"""PRD-286 Wave 4 (US-401: "Web chat draws the connect card for a connect answer").

A turn whose ``platform_connect_app`` answered ``sign_in_needed`` saves, after its text, one
``{type: 'connect_app@1', app_name, display_name}`` part per app, and sends it live on the turn's
``turn_parts`` frame, as ``follow_up@1`` goes (``consumers/chatbot/turn_parts.py``). The web chat
draws the connect card from it; the card starts its own sign-in, so the part never carries the link.
An app connected already, or a refused call, gets no part.

Since then the card also comes from an assignment of an app that is not connected (the last section
here). It was drawn only when Auto followed the assignment with ``platform_connect_app`` and that
call answered with a sign-in; whether the second call was made was the model's choice, so "give this
agent DocuSign" could end with no card. Now an assignment whose answer says ``connected`` False
saves the same part (and sends it live). The assignment is made under the catalogue's name for the
app ('google drive' is GOOGLEDRIVE), so it and a connect of the same turn name the app alike and are
one card. An app the catalogue does not hold cannot be connected and gets no card. A connect of the
same turn that connected the app outright (it needed no sign-in) takes the assignment's card away.

The turn is driven through the same harness as the follow-up's (test_prd268w3_turn_parts.py).
"""
from __future__ import annotations

import asyncio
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


# ── the card from an assignment of an app that is not connected ──────────────────────────────

ASSIGN = "platform_assign_tool_to_agent"
DOCU_NOT_CONNECTED = {"success": True, "agent": {"id": 7, "name": "Contracts"}, "app_name": "DOCUSIGN", "connected": False,
                      "display_name": "DocuSign", "message": "Assigned, but DOCUSIGN is NOT connected.",
                      "next_step": "Offer platform_connect_app with app_name DOCUSIGN in this same reply."}
DOCU_ASSIGNED = {"success": True, "agent": {"id": 7, "name": "Contracts"}, "app_name": "DOCUSIGN", "connected": True,
                 "message": "Tool 'DOCUSIGN' assigned to agent 'Contracts'."}
DOCU_SIGN_IN = {"success": True, "app_name": "DOCUSIGN", "display_name": "DocuSign", "status": "sign_in_needed",
                "connect_url": LINK, "expires_in_minutes": 10}
DOCU_CONNECTED = {"success": True, "app_name": "DOCUSIGN", "display_name": "DocuSign", "status": "connected"}
DOCU_CARD = {"type": "connect_app@1", "app_name": "DOCUSIGN", "display_name": "DocuSign"}


def test_an_assignment_of_an_app_that_is_not_connected_gives_the_card():
    assert _parts((ASSIGN, {"app_name": "docusign"}, DOCU_NOT_CONNECTED)) == (DOCU_CARD,)
    assert _parts((ASSIGN, {}, {"success": True, "raw_result": DOCU_NOT_CONNECTED})) == (DOCU_CARD,)   # the chat's envelope


def test_a_connected_or_refused_assignment_gives_none():
    assert _parts((ASSIGN, {}, DOCU_ASSIGNED)) == ()
    assert _parts((ASSIGN, {}, {"success": False, "error": "Agent not found"})) == ()
    assert _parts((ASSIGN, {}, {k: v for k, v in DOCU_NOT_CONNECTED.items() if k != "connected"})) == ()
    assert _parts(("platform_assign_skill_to_agent", {}, DOCU_NOT_CONNECTED)) == ()


def test_an_assignment_and_its_connect_are_one_card():
    assert _parts((ASSIGN, {}, DOCU_NOT_CONNECTED), (CONNECT, {}, DOCU_SIGN_IN)) == (DOCU_CARD,)


def test_a_connect_that_connected_the_app_outright_takes_the_assignments_card_away():
    assert _parts((ASSIGN, {}, DOCU_NOT_CONNECTED), (CONNECT, {}, DOCU_CONNECTED)) == ()
    other = {**DOCU_CONNECTED, "app_name": "SLACK", "display_name": "Slack"}
    assert _parts((ASSIGN, {}, DOCU_NOT_CONNECTED), (CONNECT, {}, other)) == (DOCU_CARD,)


def test_each_assigned_app_has_its_own_card_in_the_order_first_asked():
    gmail = {**DOCU_NOT_CONNECTED, "app_name": "GMAIL", "display_name": "Gmail"}
    parts = _parts((ASSIGN, {}, gmail), (ASSIGN, {}, DOCU_NOT_CONNECTED), (ASSIGN, {}, gmail))

    assert parts == (CARD, DOCU_CARD)


def test_an_assigned_app_the_catalogue_does_not_hold_gets_no_card():
    """Its answer carries no ``display_name``: the card's Connect could only fail."""
    bare = {k: v for k, v in DOCU_NOT_CONNECTED.items() if k != "display_name"}

    assert _parts((ASSIGN, {}, bare)) == ()
    assert _parts((ASSIGN, {}, {**DOCU_NOT_CONNECTED, "display_name": "  "})) == ()


class _CatalogueQuery:
    def __init__(self, found):
        self.found = found

    def filter(self, *a, **k):
        return self

    def order_by(self, *a):
        return self

    def first(self):
        return self.found


class _CatalogueDb:
    """No assignment yet; the catalogue holds the app under its display name, or does not hold it."""

    def __init__(self, catalogue):
        self.catalogue, self.added = catalogue, []

    def query(self, model, *a):
        from core.models.composio_cache import ComposioAppCache

        return _CatalogueQuery(self.catalogue if model is ComposioAppCache else None)

    def add(self, obj):
        self.added.append(obj)

    def flush(self):
        pass


def _assign(monkeypatch, catalogue, app="docusign"):
    import core.composio.entity_manager as em
    from modules.tools.discovery import handlers_assignments

    agent = NS(id=7, name="Contracts")
    monkeypatch.setattr(handlers_assignments, "resolve_agent", lambda db, ws, params: (agent, None))
    monkeypatch.setattr(em.EntityManager, "get_connected_apps", lambda self, ws: [])
    db = _CatalogueDb(catalogue)
    answer = asyncio.run(handlers_assignments.assign_tool_to_agent(db, WS, {"agent_name": "Contracts", "app_name": app}))
    return answer, db


def test_the_assign_answer_carries_the_catalogues_name_and_gives_the_card(monkeypatch):
    answer, _db = _assign(monkeypatch, NS(app_name="DOCUSIGN", display_name="DocuSign"))

    assert (answer["connected"], answer["display_name"]) == (False, "DocuSign")
    assert "Tools & Integrations → DocuSign → Connect" in answer["message"]
    assert _parts((ASSIGN, {"app_name": "docusign"}, answer)) == (DOCU_CARD,)


def test_an_app_asked_for_by_its_display_name_is_assigned_under_the_catalogues_name(monkeypatch):
    """'google drive' is GOOGLEDRIVE: the row, the answer and the card name it as a connect does,
    so the two calls of one turn are one card, and a connect that connected it takes the card away."""
    answer, db = _assign(monkeypatch, NS(app_name="googledrive", display_name="Google Drive"), app=" google drive ")
    drive = {"type": "connect_app@1", "app_name": "GOOGLEDRIVE", "display_name": "Google Drive"}
    sign_in = {**DOCU_SIGN_IN, "app_name": "GOOGLEDRIVE", "display_name": "Google Drive"}

    assert answer["app_name"] == "GOOGLEDRIVE" and [row.app_name for row in db.added] == ["GOOGLEDRIVE"]
    assert "GOOGLEDRIVE" in answer["next_step"]
    assert _parts((ASSIGN, {}, answer)) == (drive,)
    assert _parts((ASSIGN, {}, answer), (CONNECT, {}, sign_in)) == (drive,)
    assert _parts((ASSIGN, {}, answer), (CONNECT, {}, {**DOCU_CONNECTED, "app_name": "GOOGLEDRIVE"})) == ()


def test_an_app_the_catalogue_does_not_hold_is_refused_with_no_card(monkeypatch):
    """PRD-318 US-302.6: an unknown app name is refused with closest catalogue names and no DB row."""
    from modules.tools.discovery import handlers_assignments, handlers_connections

    monkeypatch.setattr(handlers_connections, "_catalogue_synced", lambda db: True)
    monkeypatch.setattr(handlers_assignments, "_closest_catalogue_names", lambda db, raw: ["DOCUSIGN"])
    answer, db = _assign(monkeypatch, None, app="docusgn")

    assert answer["success"] is False
    assert db.added == []
    assert "DOCUSIGN" in answer["error"] and answer["closest_matches"] == ["DOCUSIGN"]
    assert _parts((ASSIGN, {}, answer)) == ()


def test_the_assignments_names_are_the_tools():
    from modules.tools.discovery import get_action_registry, handlers_connections
    from modules.tools.execution.call_effects import APP_CONNECTED, ASSIGN_APP

    assert get_action_registry().get(ASSIGN_APP) is not None and ASSIGN_APP == ASSIGN
    assert handlers_connections.STATUS_CONNECTED == APP_CONNECTED
