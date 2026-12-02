"""PRD-286 — the connect card also comes from an assignment of an app that is not connected.

The card under Auto's reply was drawn only when Auto followed the assignment with
``platform_connect_app`` and that call answered with a sign-in. Whether the second call was made
was the model's choice, so "give this agent DocuSign" could end with no card. Now an assignment
whose answer says ``connected`` False saves the same ``connect_app@1`` part (and sends it live).
The assignment is made under the catalogue's name for the app ('google drive' is GOOGLEDRIVE), so
the assignment and a connect of the same turn name it alike and are one card. An app the catalogue
does not hold cannot be connected and gets no card. A connect of the same turn that connected the
app outright (it needed no sign-in) takes the card away again; a connect's own sign-in card is as before.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

ASSIGN, CONNECT = "platform_assign_tool_to_agent", "platform_connect_app"
WS = "dacae30f-7840-40c1-8d03-25c3910affd0"
NOT_CONNECTED = {"success": True, "agent": {"id": 7, "name": "Contracts"}, "app_name": "DOCUSIGN", "connected": False,
                 "display_name": "DocuSign", "message": "Assigned, but DOCUSIGN is NOT connected.",
                 "next_step": "Offer platform_connect_app with app_name DOCUSIGN in this same reply."}
ASSIGNED = {"success": True, "agent": {"id": 7, "name": "Contracts"}, "app_name": "DOCUSIGN", "connected": True,
            "message": "Tool 'DOCUSIGN' assigned to agent 'Contracts'."}
SIGN_IN = {"success": True, "app_name": "DOCUSIGN", "display_name": "DocuSign", "status": "sign_in_needed",
           "connect_url": "https://connect.composio.example/link", "expires_in_minutes": 10}
CONNECTED = {"success": True, "app_name": "DOCUSIGN", "display_name": "DocuSign", "status": "connected"}
CARD = {"type": "connect_app@1", "app_name": "DOCUSIGN", "display_name": "DocuSign"}


def _parts(*outcomes):
    from consumers.chatbot.turn_parts import turn_parts

    return turn_parts(NS(content="Done.", reply_chips=None), NS(outcomes=list(outcomes)))


def test_an_assignment_of_an_app_that_is_not_connected_gives_the_card():
    assert _parts((ASSIGN, {"app_name": "docusign"}, NOT_CONNECTED)) == (CARD,)
    assert _parts((ASSIGN, {}, {"success": True, "raw_result": NOT_CONNECTED})) == (CARD,)   # the chat's envelope


def test_a_connected_or_refused_assignment_gives_none():
    assert _parts((ASSIGN, {}, ASSIGNED)) == ()
    assert _parts((ASSIGN, {}, {"success": False, "error": "Agent not found"})) == ()
    assert _parts((ASSIGN, {}, {k: v for k, v in NOT_CONNECTED.items() if k != "connected"})) == ()
    assert _parts(("platform_assign_skill_to_agent", {}, NOT_CONNECTED)) == ()


def test_an_assignment_and_its_connect_are_one_card():
    assert _parts((ASSIGN, {}, NOT_CONNECTED), (CONNECT, {}, SIGN_IN)) == (CARD,)


def test_a_connect_that_connected_the_app_outright_takes_the_assignments_card_away():
    assert _parts((ASSIGN, {}, NOT_CONNECTED), (CONNECT, {}, CONNECTED)) == ()
    other = {**CONNECTED, "app_name": "SLACK", "display_name": "Slack"}
    assert _parts((ASSIGN, {}, NOT_CONNECTED), (CONNECT, {}, other)) == (CARD,)


def test_each_app_has_its_own_card_in_the_order_first_asked():
    gmail = {**NOT_CONNECTED, "app_name": "GMAIL", "display_name": "Gmail"}
    parts = _parts((ASSIGN, {}, gmail), (ASSIGN, {}, NOT_CONNECTED), (ASSIGN, {}, gmail))

    assert parts == ({"type": "connect_app@1", "app_name": "GMAIL", "display_name": "Gmail"}, CARD)


def test_an_app_the_catalogue_does_not_hold_gets_no_card():
    """Its answer carries no ``display_name``: the card's Connect could only fail."""
    bare = {k: v for k, v in NOT_CONNECTED.items() if k != "display_name"}

    assert _parts((ASSIGN, {}, bare)) == ()
    assert _parts((ASSIGN, {}, {**NOT_CONNECTED, "display_name": "  "})) == ()


# --- the assignment is made, and answered, under the catalogue's name -------------------------


class _Query:
    def __init__(self, found):
        self.found = found

    def filter(self, *a, **k):
        return self

    def order_by(self, *a):
        return self

    def first(self):
        return self.found


class _Db:
    """No assignment yet; the catalogue holds the app under its display name."""

    def __init__(self, catalogue):
        self.catalogue, self.added = catalogue, []

    def query(self, model, *a):
        from core.models.composio_cache import ComposioAppCache

        return _Query(self.catalogue if model is ComposioAppCache else None)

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
    db = _Db(catalogue)
    answer = asyncio.run(handlers_assignments.assign_tool_to_agent(db, WS, {"agent_name": "Contracts", "app_name": app}))
    return answer, db


def test_the_assign_answer_carries_the_catalogues_name_and_gives_the_card(monkeypatch):
    answer, _db = _assign(monkeypatch, NS(app_name="DOCUSIGN", display_name="DocuSign"))

    assert (answer["connected"], answer["display_name"]) == (False, "DocuSign")
    assert "Tools & Integrations → DocuSign → Connect" in answer["message"]
    assert _parts((ASSIGN, {"app_name": "docusign"}, answer)) == (CARD,)


def test_an_app_asked_for_by_its_display_name_is_assigned_under_the_catalogues_name(monkeypatch):
    """'google drive' is GOOGLEDRIVE: the row, the answer and the card name it as a connect does,
    so the two calls of one turn are one card, and a connect that connected it takes the card away."""
    answer, db = _assign(monkeypatch, NS(app_name="googledrive", display_name="Google Drive"), app=" google drive ")
    drive = {"type": "connect_app@1", "app_name": "GOOGLEDRIVE", "display_name": "Google Drive"}
    sign_in = {**SIGN_IN, "app_name": "GOOGLEDRIVE", "display_name": "Google Drive"}

    assert answer["app_name"] == "GOOGLEDRIVE" and [row.app_name for row in db.added] == ["GOOGLEDRIVE"]
    assert "GOOGLEDRIVE" in answer["next_step"]
    assert _parts((ASSIGN, {}, answer)) == (drive,)
    assert _parts((ASSIGN, {}, answer), (CONNECT, {}, sign_in)) == (drive,)
    assert _parts((ASSIGN, {}, answer), (CONNECT, {}, {**CONNECTED, "app_name": "GOOGLEDRIVE"})) == ()


def test_an_app_the_catalogue_does_not_hold_is_assigned_as_typed_with_no_card(monkeypatch):
    answer, db = _assign(monkeypatch, None, app="docusgn")

    assert answer["success"] is True and answer["connected"] is False and "display_name" not in answer
    assert [row.app_name for row in db.added] == ["DOCUSGN"]
    assert "Tools & Integrations → Docusgn → Connect" in answer["message"]
    assert _parts((ASSIGN, {}, answer)) == ()


def test_the_names_are_the_tools():
    from modules.tools.discovery import get_action_registry, handlers_connections
    from modules.tools.execution.call_effects import APP_CONNECTED, ASSIGN_APP

    assert get_action_registry().get(ASSIGN_APP) is not None and ASSIGN_APP == ASSIGN
    assert handlers_connections.STATUS_CONNECTED == APP_CONNECTED
