"""PRD-286 Wave 4, the review's fixes.

1. A disconnect never says "disconnected" when nothing was connected. ``disconnect_workspace_app``
   says what it did (the accounts Composio removed, whether the workspace held the app); with no
   row held and no account removed it is a 404 in plain words and nothing is written or switched
   off. Auto's ``platform_disconnect_app`` checks the same before the owner is asked to approve, so
   no card is raised for a disconnect that would change nothing. The route's answer for a real
   disconnect stays ``{"status", "app_name"}``.
2. What Auto says after a sign-in link: "sent you the sign-in link", "started the sign-in" stand;
   "connected", "set up" and any other send or start are still replaced; "removed" is backed by a disconnect.
3. An empty catalogue is not "no such app": it was never synced, and the answer says who can sync it.
4. Only ``platform_connect_app`` has the sign-in effect, whatever another call's ``status`` says.
"""
from __future__ import annotations

import logging
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from modules.tools.discovery import handlers_connections as connections
from tests.helpers_receipts_rule import call, line
from tests.test_prd286_w1_connected_means_connected import (  # noqa: F401 (routes: a fixture)
    C1, CTX, ENTITY, WS, _Client, _Workspace, routes,
)
from tests.test_prd286_w4_auto_connects import (  # noqa: F401 (cafe, keeping, switched, wired: fixtures)
    CONNECT, DISCONNECT, _ask, _chat, _executor, _holds_gmail, _run, cafe, keeping, switched, wired,
)

NOT_HELD = "Gmail is not connected to this workspace, so nothing was disconnected."
ROUTE_NOT_HELD = "GMAIL is not connected to this workspace, so nothing was disconnected."
NOT_SYNCED = ("The app catalogue has not been synced on this Automatos server yet, so GMAIL cannot be connected. "
              "A system admin can press Sync on Tools & Integrations.")
GMAIL_ROW = {"app_name": "GMAIL", "status": "active", "connection_id": "ca_gmail"}


# --- 1. Disconnect: what it did, and nothing when nothing was connected ------------------------


@pytest.mark.parametrize("rows", [
    (),
    ({"app_name": "GMAIL", "status": "disconnected"},),
    ({"app_name": "GITHUB", "status": "active", "connection_id": "ca_gh"},),
], ids=["no-row", "disconnected-row", "another-app"])
def test_auto_refuses_to_disconnect_an_app_the_workspace_does_not_hold(wired, switched, keeping, rows):  # noqa: F811
    workspace, client = wired.wire(_Workspace(*rows), _Client(removed=0))

    answer = _ask(connections.disconnect_app, {"app_name": "gmail"})

    assert answer == {"success": False, "error": NOT_HELD}
    assert client.disconnected == [] and workspace.writes == [] and switched == [] and keeping == []


def test_an_app_waiting_on_its_sign_in_is_held_and_disconnected(wired, switched, keeping):  # noqa: F811
    workspace, client = wired.wire(_Workspace({"app_name": "GMAIL", "status": "pending"}), _Client(removed=1))

    answer = _ask(connections.disconnect_app, {"app_name": "gmail"})

    assert answer["success"] is True and answer["status"] == "disconnected"
    assert client.disconnected == [(C1, "GMAIL")] and workspace.rows["GMAIL"]["status"] == "disconnected"


def test_the_route_answers_404_in_plain_words_when_nothing_was_connected(wired, switched):  # noqa: F811
    workspace, client = wired.wire(_Workspace(), _Client(removed=0))

    with pytest.raises(HTTPException) as refused:
        wired.routes.composio.disconnect_app(app_name="gmail", ctx=CTX, db=None)

    assert (refused.value.status_code, refused.value.detail) == (404, ROUTE_NOT_HELD)
    assert client.disconnected == [(C1, "GMAIL")], "Composio was asked: it held no account either"
    assert workspace.writes == [] and switched == []


def test_the_route_answers_404_for_a_workspace_with_no_composio_entity(wired, switched):  # noqa: F811
    class _NoEntity(_Workspace):
        def get_entity_by_workspace(self, workspace_id):
            return None

    workspace, client = wired.wire(_NoEntity(), _Client())

    with pytest.raises(HTTPException) as refused:
        wired.routes.composio.disconnect_app(app_name="gmail", ctx=CTX, db=None)

    assert (refused.value.status_code, refused.value.detail) == (404, ROUTE_NOT_HELD)
    assert client.disconnected == [] and workspace.writes == [] and switched == []


def test_the_route_still_removes_accounts_composio_holds_with_no_row(wired, switched):  # noqa: F811
    workspace, client = wired.wire(_Workspace(), _Client(removed=2))

    answer = wired.routes.composio.disconnect_app(app_name="gmail", ctx=CTX, db=None)

    assert answer == {"status": "disconnected", "app_name": "GMAIL"}
    assert client.disconnected == [(C1, "GMAIL")] and switched == [(ENTITY["id"], "GMAIL")]


@pytest.mark.parametrize("removed", [2, 0])
def test_the_shared_disconnect_says_what_it_did_and_the_route_answers_as_before(wired, switched, removed):  # noqa: F811
    wired.wire(_Workspace(dict(GMAIL_ROW)), _Client(removed=removed))
    done = wired.routes.connect.disconnect_workspace_app(None, WS, "gmail", _Client(removed=removed))
    wired.wire(_Workspace(dict(GMAIL_ROW)), _Client(removed=removed))
    button = wired.routes.composio.disconnect_app(app_name="gmail", ctx=CTX, db=None)

    assert done == {"status": "disconnected", "app_name": "GMAIL", "accounts_removed": removed, "was_connected": True}
    assert button == {"status": "disconnected", "app_name": "GMAIL"}


@pytest.mark.parametrize("full_autonomy", [False, True])
def test_no_card_is_raised_for_a_disconnect_that_would_change_nothing(cafe, monkeypatch, full_autonomy):  # noqa: F811
    from core.models.approval_grants import ApprovalGrant

    _holds_gmail(monkeypatch, held=False)
    handler = AsyncMock(return_value={"success": True, "status": "disconnected", "app_name": "GMAIL"})
    executor = _executor(cafe, full_autonomy=full_autonomy, handler=handler, action=DISCONNECT)

    reply = _run(executor, DISCONNECT, {"app_name": "gmail"}, _chat(cafe.owner))

    assert reply["success"] is False and reply["error"] == NOT_HELD
    assert "grant_id" not in reply and not reply.get("requires_confirmation")
    assert cafe.db.query(ApprovalGrant).filter(ApprovalGrant.workspace_id == cafe.ws).count() == 0
    handler.assert_not_called()


def test_the_check_before_the_card_is_for_the_disconnect_only(monkeypatch, caplog):
    _holds_gmail(monkeypatch, held=False)
    params = {"app_name": "gmail"}

    assert connections.disconnect_refused_before_the_card(object(), WS, CONNECT, params) is None
    assert connections.disconnect_refused_before_the_card(None, WS, DISCONNECT, params) is None
    assert connections.disconnect_refused_before_the_card(object(), WS, DISCONNECT, params) == {
        "success": False, "error": NOT_HELD}

    def unreadable(db, ws, app):
        raise RuntimeError("composio_connections is locked")

    monkeypatch.setattr(connections, "_held", unreadable)
    with caplog.at_level(logging.ERROR, logger=connections.logger.name):
        assert connections.disconnect_refused_before_the_card(object(), WS, DISCONNECT, params) is None
    assert "before the card" in caplog.text, "an unreadable check leaves the card; the click checks again"


# --- 3. An empty catalogue is not "no such app" -------------------------------------------------


def test_connect_with_an_empty_catalogue_says_it_was_never_synced(wired):  # noqa: F811
    workspace, client = wired.wire(_Workspace(), _Client())
    wired.catalogue.clear()

    assert _ask(connections.connect_app, {"app_name": "gmail"}) == {"success": False, "error": NOT_SYNCED}
    assert client.links == [] and workspace.writes == []


def test_a_misspelt_app_is_not_in_the_catalogue_for_a_disconnect_too(wired, switched):  # noqa: F811
    workspace, client = wired.wire(_Workspace(dict(GMAIL_ROW)), _Client(removed=1))

    answer = _ask(connections.disconnect_app, {"app_name": "gmial"})

    assert answer == {"success": False,
                      "error": "GMIAL is not in the app catalogue, so it cannot be disconnected. Check the app's name."}
    assert client.disconnected == [] and workspace.writes == []


@pytest.mark.parametrize("rows, said", [
    ((dict(GMAIL_ROW),), "Gmail is disconnected. No agent has it assigned."),
    ((), NOT_HELD),
], ids=["held", "not-held"])
def test_a_disconnect_with_an_empty_catalogue_goes_by_the_workspaces_rows(wired, switched, keeping, rows, said):  # noqa: F811
    wired.wire(_Workspace(*rows), _Client(removed=1))
    wired.catalogue.clear()

    answer = _ask(connections.disconnect_app, {"app_name": "gmail"})

    assert answer.get("message", answer.get("error")) == said


def test_connect_names_the_app_as_the_catalogue_does(wired):  # noqa: F811
    wired.wire(_Workspace(), _Client())
    wired.catalogue["GOOGLE DRIVE"] = NS(app_name="GOOGLEDRIVE", display_name="Google Drive")

    answer = _ask(connections.connect_app, {"app_name": "Google Drive"})

    assert (answer["app_name"], answer["display_name"], answer["status"]) == ("GOOGLEDRIVE", "Google Drive",
                                                                              "sign_in_needed")


def test_the_catalogue_is_found_by_its_display_name_and_is_synced(db_session):
    from core.models.composio_cache import ComposioAppCache

    tag = uuid.uuid4().hex[:8].upper()
    db_session.add(ComposioAppCache(app_name=f"W4R{tag}_DRIVE", app_slug=f"w4r{tag.lower()}_drive",
                                    display_name=f"Fixture {tag} Drive", categories=[], auth_schemes=[], app_metadata={}))
    db_session.flush()

    by_display = connections._catalogue_entry(db_session, f"FIXTURE {tag} DRIVE")
    by_words = connections._catalogue_entry(db_session, f"W4R{tag} DRIVE")
    assert by_display is not None and by_display.app_name == f"W4R{tag}_DRIVE"
    assert by_words is not None and by_words.app_name == f"W4R{tag}_DRIVE"
    assert connections._catalogue_synced(db_session) is True


# --- 2. What Auto says after a sign-in link -----------------------------------------------------

SIGN_IN = {"success": True, "app_name": "GMAIL", "display_name": "Gmail", "status": "sign_in_needed",
           "connect_url": "https://connect.composio.example/link", "expires_in_minutes": 10,
           "message": "Gmail needs a sign-in: open the link to connect it. The link works for 10 minutes."}
DISCONNECTED = {"success": True, "status": "disconnected", "app_name": "SLACK", "display_name": "Slack",
                "agents": [], "message": "Slack is disconnected. No agent has it assigned."}


@pytest.mark.parametrize("answer", [
    "I've sent you the sign-in link for Gmail.",
    "I've sent you the sign-in link to connect Gmail.",
    "I've given you a link to connect Gmail.",
    "I've started the sign-in for Gmail.",
    "I've initiated the sign-in for Gmail.",
    "I've started connecting Gmail: open the link to finish.",
])
def test_the_sign_in_link_backs_what_it_did(answer):
    assert line(answer, call(CONNECT, {"app_name": "gmail"}, SIGN_IN)) is None


@pytest.mark.parametrize("answer, verb", [
    ("I've connected Gmail.", "connected"),
    ("I've set up Gmail.", "set up"),
    ("I sent the email to Declan.", "sent"),
    ("I've sent the sign-in link to Declan.", "sent"),
    ("I've sent the sign-in link to Declan by email.", "sent"),
    ("I've started the sign-in for Gmail and sent the invoice to Declan.", "sent"),
    ("I've started the sign-in for Gmail and connected it.", "connected"),
    ("I've started the mission.", "started"),
])
def test_the_sign_in_link_backs_nothing_else(answer, verb):
    said = line(answer, call(CONNECT, {"app_name": "gmail"}, SIGN_IN))
    assert said is not None and verb in said


def test_no_link_backs_the_sign_in_claims():
    said = line("I've sent you the sign-in link for Gmail.", call("platform_create_task", {"title": "Oat milk"}))
    assert said is not None and "sent" in said


def test_a_disconnect_backs_removed_and_nothing_else_does():
    removed = "I've removed the Slack connection."
    assert line(removed, call(DISCONNECT, {"app_name": "slack"}, DISCONNECTED)) is None
    assert line(removed, call(CONNECT, {"app_name": "gmail"}, SIGN_IN)) is not None


# --- 4. The sign-in effect is the connect's only -----------------------------------------------


def test_only_platform_connect_app_has_the_sign_in_effect():
    from modules.tools.execution.call_effects import SIGN_IN_NEEDED, done_effects

    answer = {"success": True, "status": SIGN_IN_NEEDED}
    assert SIGN_IN_NEEDED in done_effects(CONNECT, {"app_name": "gmail"}, answer)
    assert SIGN_IN_NEEDED not in done_effects("platform_connect_channel", {"channel": "instagram"}, answer)
    assert line("I've sent you the sign-in link.", call("platform_connect_channel", {"channel": "instagram"},
                                                        answer)) is not None


def test_the_disconnect_card_names_the_app_as_the_click_will(monkeypatch):
    import core.composio.workspace_apps as workspace_apps
    from modules.tools.discovery.card_question import platform_question

    drive = NS(app_name="GOOGLEDRIVE", display_name="Google Drive")
    monkeypatch.setattr(connections, "_catalogue_entry", lambda db, app: drive if app == "GOOGLE DRIVE" else None)
    monkeypatch.setattr(
        workspace_apps, "agents_who_can_use_apps", lambda db, ws, apps: {"GOOGLEDRIVE": [{"id": 4, "name": "Filer"}]},
    )

    asked = platform_question(object(), WS, DISCONNECT, {"app_name": "Google Drive"}, "disconnect")

    assert "GOOGLEDRIVE, disconnected for the whole workspace" in asked and "Filer" in asked
    assert connections.catalogue_name(None, "GMAIL") == "GMAIL", "no session: the name as given"
