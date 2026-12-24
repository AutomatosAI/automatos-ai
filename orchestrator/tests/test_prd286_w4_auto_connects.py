"""PRD-286 Wave 4 (US-401, §4.6) — Auto connects and disconnects the workspace's apps.

``platform_connect_app`` takes the Connect button's one path (``connect_workspace_app``): an app
Composio already holds, or one that needs no sign-in, is connected at once; any other gets the
Composio sign-in link, with the Connect button's callback address, and the answer says it works
for 10 minutes and is not connected yet. Every refusal names the app and carries no exception text.

``platform_disconnect_app`` takes Disconnect's one path (``disconnect_workspace_app``, moved out of
the route so both call it), waits for the person's click in their chat, and names the agents that
keep the app assigned. When Composio cannot remove the accounts nothing changes.

Who may: both are ``admin_only`` (their REST routes need ``workspace:manage``), so the executor
refuses anyone but a workspace owner or admin before the handler runs: no sign-in is started.

``platform_assign_tool_to_agent`` still assigns an app that is not connected, and its answer names
``platform_connect_app`` as the next step.

The Composio client and the entity manager are the W1 fakes; the role checks and the approval card
run against the real database.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import text

from modules.tools.discovery import handlers_connections as connections
from tests.test_prd286_w1_connected_means_connected import (  # noqa: F401 (routes: a fixture)
    C1, CTX, ENTITY, SECRET_TEXT, WS, _account, _Client, _Workspace, _wire, routes,
)

CONNECT, DISCONNECT = "platform_connect_app", "platform_disconnect_app"
GMAIL = NS(app_name="GMAIL", display_name="Gmail")
GITHUB = NS(app_name="GITHUB", display_name="GitHub")
SIGN_IN_LINK = "https://connect.composio.example/link"
LEAKS = ("400", "ac_secret_config", "composio.example/v3", "Error code")


def _ask(handler, params, workspace_id=WS):
    return asyncio.run(handler(None, workspace_id, params))


@pytest.fixture()
def wired(routes, monkeypatch):  # noqa: F811
    """The handlers over the W1 fakes: integrations on, the catalogue holding ``GMAIL`` and ``GITHUB``."""
    monkeypatch.setattr(connections, "_integrations_on", lambda: True)
    catalogue = {"GMAIL": GMAIL, "GITHUB": GITHUB}
    monkeypatch.setattr(connections, "_catalogue_entry", lambda db, app: catalogue.get(app))
    monkeypatch.setattr(connections, "_catalogue_synced", lambda db: bool(catalogue))

    def wire(workspace, client):
        _wire(routes, workspace, client)
        return workspace, client
    return NS(wire=wire, routes=routes, monkeypatch=monkeypatch, catalogue=catalogue)


# --- A: platform_connect_app, each answer ---------------------------------------------------


def test_an_app_composio_already_holds_is_connected_with_no_sign_in(wired):
    rows, client = wired.wire(_Workspace({"app_name": "GMAIL", "status": "active", "connection_id": "ca_gmail"}),
                              _Client(_account("ca_gmail", "ACTIVE")))

    answer = _ask(connections.connect_app, {"app_name": " gmail "})

    assert answer == {"success": True, "app_name": "GMAIL", "display_name": "Gmail", "status": "connected",
                      "message": "Gmail is connected for this workspace."}
    assert client.links == [] and rows.writes == []


def test_an_app_that_needs_no_sign_in_is_connected_at_once(wired):
    class _NoSignIn(_Client):
        def is_no_auth_app(self, app_slug):
            return True

    first = []
    wired.monkeypatch.setattr(wired.routes.connect, "record_first_integration_if_first", lambda em, ws: first.append(ws))
    rows, client = wired.wire(_Workspace(), _NoSignIn())

    answer = _ask(connections.connect_app, {"app_name": "gmail"})

    assert answer["success"] is True and answer["status"] == "connected" and "connect_url" not in answer
    assert rows.rows["GMAIL"]["status"] == "active" and client.links == []


def test_an_app_that_needs_a_sign_in_answers_the_link_for_ten_minutes_and_not_connected(wired):
    from api.composio_connect import DEFAULT_FRONTEND_URL
    from config import config

    rows, client = wired.wire(_Workspace(), _Client())

    answer = _ask(connections.connect_app, {"app_name": "Gmail"})

    assert answer["success"] is True and answer["status"] == "sign_in_needed"
    assert (answer["app_name"], answer["display_name"], answer["connect_url"]) == ("GMAIL", "Gmail", SIGN_IN_LINK)
    assert answer["expires_in_minutes"] == 10
    assert answer["message"] == "Gmail needs a sign-in: open the link to connect it. The link works for 10 minutes."
    assert "platform_list_connected_apps" in answer["note"] and "connected" not in answer["status"]
    callback = f"{config.FRONTEND_URL or DEFAULT_FRONTEND_URL}/tools/callback?connected=GMAIL"
    assert [link["callback_url"] for link in client.links] == [callback], "the Connect button's callback"
    assert rows.rows["GMAIL"]["status"] == "pending", "a sign-in leaves the row pending, as Connect does"


def test_the_connect_button_and_auto_make_the_same_sign_in(wired):
    button_rows, button_client = wired.wire(_Workspace(), _Client())
    button = wired.routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)
    auto_rows, auto_client = wired.wire(_Workspace(), _Client())
    auto = _ask(connections.connect_app, {"app_name": "gmail"})

    assert auto["connect_url"] == button.redirect_url
    assert auto_client.links == button_client.links and auto_rows.writes == button_rows.writes


@pytest.mark.parametrize("where", ["link", "lookup"])
def test_a_connect_that_cannot_start_names_the_app_and_changes_nothing(wired, where):
    active = {"app_name": "GMAIL", "status": "active", "connection_id": "ca_gmail"}
    error = RuntimeError(SECRET_TEXT)
    client = _Client(list_error=error) if where == "lookup" else _Client(link_error=error)
    rows, _ = wired.wire(_Workspace(active) if where == "lookup" else _Workspace(), client)

    answer = _ask(connections.connect_app, {"app_name": "gmail"})

    assert answer == {"success": False,
                      "error": "Could not start connecting Gmail. Nothing was changed; try again in a moment."}
    assert not any(part in answer["error"] for part in LEAKS)
    assert rows.writes == []


def test_integrations_not_set_up_is_said_plainly_and_composio_is_never_asked(wired):
    rows, client = wired.wire(_Workspace(), _Client())
    wired.monkeypatch.setattr(connections, "_integrations_on", lambda: False)

    answer = _ask(connections.connect_app, {"app_name": "gmail"})

    assert answer == {"success": False, "error": "Integrations are not set up on this Automatos server, so GMAIL "
                                                 "cannot be connected or disconnected."}
    assert client.links == [] and rows.writes == []


def test_the_routes_own_not_configured_answer_is_said_the_same_way(wired):
    rows, client = wired.wire(_Workspace(), _Client())
    wired.monkeypatch.setattr(wired.routes.connect, "composio_available", lambda: False)

    answer = _ask(connections.connect_app, {"app_name": "gmail"})

    assert answer["success"] is False and answer["error"].startswith("Integrations are not set up")
    assert "Gmail" in answer["error"] and client.links == [] and rows.writes == []


@pytest.mark.parametrize("params, said", [
    ({"app_name": "NOTANAPP"}, "NOTANAPP is not in the app catalogue, so it cannot be connected. Check the app's name."),
    ({}, "Say which app: app_name is the app's name in the catalogue, for example GMAIL."),
    ({"app_name": "  "}, "Say which app: app_name is the app's name in the catalogue, for example GMAIL."),
])
def test_an_app_not_named_or_not_in_the_catalogue_is_refused_before_composio(wired, params, said):
    rows, client = wired.wire(_Workspace(), _Client())

    assert _ask(connections.connect_app, params) == {"success": False, "error": said}
    assert client.links == [] and rows.writes == []


def test_the_catalogue_is_read_in_any_case(db_session):
    from core.models.composio_cache import ComposioAppCache

    app = f"W4A{uuid.uuid4().hex[:8].upper()}"
    db_session.add(ComposioAppCache(app_name=app.lower(), app_slug=app.lower(), display_name="Fixture App", categories=[],
                                    auth_schemes=[], app_metadata={}))
    db_session.flush()

    found = connections._catalogue_entry(db_session, app)
    assert found is not None and found.display_name == "Fixture App"
    assert connections._catalogue_entry(db_session, f"{app}X") is None


# --- Who may: an owner or admin, through the executor ----------------------------------------


def _user(db, name):
    return db.execute(text("INSERT INTO users (email, username) VALUES (:e, :u) RETURNING id"),
                      {"e": f"{name}-{uuid.uuid4().hex[:8]}@harbourline.test",
                       "u": f"{name}-{uuid.uuid4().hex[:8]}"}).scalar()


@pytest.fixture
def cafe(db_session, seed_workspace):
    """A workspace with an owner, an admin and an editor in ``workspace_members``."""
    ws = uuid.UUID(seed_workspace())
    people = {role: _user(db_session, role) for role in ("owner", "admin", "editor")}
    for role, user in people.items():
        db_session.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                                "VALUES (CAST(:ws AS uuid), :user, :role, TRUE)"),
                           {"ws": str(ws), "user": user, "role": role})
    return NS(db=db_session, ws=ws, **people)


def _chat(user):
    return {"driving_user_id": str(user), "conversation_id": str(uuid.uuid4()), "turn_id": "t-1"}


def _executor(cafe, full_autonomy=False, handler=None, action=CONNECT):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(cafe.db, cafe.ws)
    executor._full_autonomy = lambda: full_autonomy
    if handler is not None:
        executor._handlers[action] = handler
    return executor


def _run(executor, action, params, caller_context):
    with patch("core.security.rate_limiter.check_rate_limit", new=AsyncMock(return_value=None)):
        return asyncio.run(executor.execute(action, params, caller_context))


REFUSED = {"success": False, "permission_denied": True, "required_role": "owner_or_admin"}


@pytest.mark.parametrize("action, said", [
    (CONNECT, "Only a workspace owner or admin can connect an app, so nothing was started. Ask an owner or admin "
              "to connect it on Tools & Integrations."),
    (DISCONNECT, "Only a workspace owner or admin can disconnect an app, so nothing was changed. Ask an owner or "
                 "admin to disconnect it on Tools & Integrations."),
])
def test_an_editor_is_told_to_ask_an_owner_or_admin_and_no_sign_in_is_started(wired, cafe, action, said):
    rows, client = wired.wire(_Workspace(), _Client())

    reply = _run(_executor(cafe), action, {"app_name": "gmail"}, _chat(cafe.editor))

    assert reply == {**REFUSED, "error": said}
    assert client.links == [] and client.disconnected == [] and rows.writes == []


def test_every_other_admin_only_action_keeps_the_gates_words():
    from modules.tools.discovery.admin_refusals import admin_refusal

    assert admin_refusal("platform_update_workspace_settings") == (
        "Action 'platform_update_workspace_settings' requires workspace admin or owner role.")


def test_an_agents_own_run_is_refused_too(wired, cafe):
    rows, client = wired.wire(_Workspace(), _Client())

    reply = _run(_executor(cafe), CONNECT, {"app_name": "gmail"}, None)

    assert reply["success"] is False and reply.get("permission_denied") is True
    assert client.links == [] and rows.writes == []


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_an_owner_or_admin_gets_the_sign_in(wired, cafe, role):
    rows, client = wired.wire(_Workspace(), _Client())

    reply = _run(_executor(cafe), CONNECT, {"app_name": "gmail"}, _chat(getattr(cafe, role)))

    assert reply["success"] is True and reply["status"] == "sign_in_needed" and reply["connect_url"] == SIGN_IN_LINK
    assert len(client.links) == 1


# --- B: platform_disconnect_app -------------------------------------------------------------


@pytest.fixture()
def switched(routes):  # noqa: F811
    """The trigger switch-off the disconnect runs, recorded instead of run."""
    import core.composio.app_triggers as app_triggers

    calls = []
    routes.monkeypatch.setattr(app_triggers, "switch_off_app_triggers", lambda db, client, pk, app: calls.append((pk, app)))
    return calls


@pytest.fixture()
def keeping(monkeypatch):
    """The agents that can use each app, as ``agents_who_can_use_apps`` answers them."""
    import core.composio.workspace_apps as workspace_apps

    held = {"GITHUB": [{"id": 4, "name": "Builder"}, {"id": 9, "name": "Release Notes"}]}
    asked = []

    def agents_who_can_use_apps(db, workspace_id, app_names):
        asked.append(workspace_id)
        return {app: held.get(app, []) for app in app_names}
    monkeypatch.setattr(workspace_apps, "agents_who_can_use_apps", agents_who_can_use_apps)
    return asked


def test_disconnect_names_the_agents_that_keep_the_app(wired, switched, keeping):
    rows, client = wired.wire(_Workspace({"app_name": "GITHUB", "status": "active", "connection_id": "ca_gh"}),
                              _Client(removed=1))

    answer = _ask(connections.disconnect_app, {"app_name": "github"})

    assert answer == {
        "success": True, "status": "disconnected", "app_name": "GITHUB", "display_name": "GitHub",
        "agents": ["Builder", "Release Notes"],
        "message": "GitHub is disconnected. These agents keep it assigned and cannot use it until it is connected "
                   "again: Builder, Release Notes.",
    }
    assert client.disconnected == [(C1, "GITHUB")]
    assert (rows.rows["GITHUB"]["status"], rows.rows["GITHUB"]["connection_id"]) == ("disconnected", None)
    assert switched == [(ENTITY["id"], "GITHUB")] and keeping == [WS], "read in this workspace only"


def test_disconnect_with_no_agent_holding_it_says_so(wired, switched, keeping):
    wired.wire(_Workspace({"app_name": "GMAIL", "status": "active", "connection_id": "ca_gmail"}), _Client(removed=1))

    answer = _ask(connections.disconnect_app, {"app_name": "gmail"})

    assert answer["agents"] == [] and answer["message"] == "Gmail is disconnected. No agent has it assigned."


def test_the_route_and_auto_disconnect_the_same_way(wired, switched, keeping):
    active = {"app_name": "GITHUB", "status": "active", "connection_id": "ca_gh"}
    button_rows, button_client = wired.wire(_Workspace(active), _Client(removed=2))
    button = wired.routes.composio.disconnect_app(app_name="github", ctx=CTX, db=None)
    auto_rows, auto_client = wired.wire(_Workspace(active), _Client(removed=2))
    auto = _ask(connections.disconnect_app, {"app_name": "github"})

    assert button == {"status": "disconnected", "app_name": "GITHUB"}
    assert (auto["status"], auto["app_name"]) == (button["status"], button["app_name"])
    assert auto_rows.writes == button_rows.writes and auto_client.disconnected == button_client.disconnected


def test_a_composio_error_changes_nothing_and_leaks_nothing(wired, switched, keeping):
    rows, _ = wired.wire(_Workspace({"app_name": "GITHUB", "status": "active", "connection_id": "ca_gh"}),
                         _Client(disconnect_error=RuntimeError(SECRET_TEXT)))

    answer = _ask(connections.disconnect_app, {"app_name": "github"})

    assert answer == {"success": False, "error": "GITHUB was not disconnected. Please try again."}
    assert not any(part in answer["error"] for part in LEAKS)
    assert rows.writes == [] and rows.rows["GITHUB"]["status"] == "active"
    assert switched == [] and keeping == [], "nothing switched off, no agents named"


def test_a_workspace_that_never_connected_an_app_is_told_plainly(wired, switched):
    class _NoEntity(_Workspace):
        def get_entity_by_workspace(self, workspace_id):
            return None

    rows, client = wired.wire(_NoEntity(), _Client())

    answer = _ask(connections.disconnect_app, {"app_name": "gmail"})

    assert answer == {"success": False, "error": "Gmail is not connected to this workspace, so nothing was disconnected."}
    assert client.disconnected == [] and rows.writes == [] and switched == []


def test_disconnect_with_integrations_off_asks_composio_nothing(wired, switched):
    rows, client = wired.wire(_Workspace({"app_name": "GMAIL", "status": "active"}), _Client())
    wired.monkeypatch.setattr(connections, "_integrations_on", lambda: False)

    answer = _ask(connections.disconnect_app, {"app_name": "gmail"})

    assert answer["success"] is False and answer["error"].startswith("Integrations are not set up")
    assert client.disconnected == [] and rows.writes == []


def test_disconnect_is_destructive_and_asks_first():
    from modules.tools.discovery import get_action_registry
    from modules.tools.discovery.owner_only import is_owner_only

    action = get_action_registry().get(DISCONNECT)
    assert (action.permission_level, action.requires_confirmation, action.admin_only) == ("destructive", True, True)
    assert is_owner_only(DISCONNECT, {"app_name": "gmail"}) is True
    assert is_owner_only(CONNECT, {"app_name": "gmail"}) is False


def _holds_gmail(monkeypatch, held):
    """Integrations on, GMAIL in the catalogue, and whether this workspace holds it."""
    monkeypatch.setattr(connections, "_integrations_on", lambda: True)
    monkeypatch.setattr(connections, "_catalogue_entry", lambda db, app: GMAIL if app == "GMAIL" else None)
    monkeypatch.setattr(connections, "_catalogue_synced", lambda db: True)
    monkeypatch.setattr(connections, "_held", lambda db, ws, app: held)


def test_the_owners_disconnect_waits_for_the_click_then_runs_once(cafe, monkeypatch):
    """Even with the full-autonomy dial on, the owner's own chat turn raises the approval card,
    naming the app; the click runs the call once."""
    import core.composio.workspace_apps as workspace_apps
    from core.models.approval_grants import ApprovalGrant
    from core.services.approval_grants import grant_grant
    from modules.tools.discovery.owner_only import QUESTION

    monkeypatch.setattr(
        workspace_apps, "agents_who_can_use_apps", lambda db, ws, apps: {"GMAIL": [{"id": 4, "name": "Inbox Agent"}]},
    )
    _holds_gmail(monkeypatch, held=True)  # the card is raised only for an app the workspace holds
    handler = AsyncMock(return_value={"success": True, "status": "disconnected", "app_name": "GMAIL"})
    executor = _executor(cafe, full_autonomy=True, handler=handler, action=DISCONNECT)
    params = {"app_name": "gmail"}

    asked = _run(executor, DISCONNECT, params, _chat(cafe.owner))

    assert asked["success"] is False and asked["requires_confirmation"] is True and asked["owner_only"] is True
    assert "disconnect an app from the workspace" in asked["message"] and isinstance(asked["grant_id"], int)
    assert "GMAIL, disconnected for the whole workspace" in asked[QUESTION]
    assert "Inbox Agent" in asked[QUESTION]
    handler.assert_not_called()

    grant_grant(cafe.db.get(ApprovalGrant, asked["grant_id"]), granted_by="user:clicker-7")
    cafe.db.flush()
    ran = _run(executor, DISCONNECT, params, _chat(cafe.owner))

    assert ran["success"] is True and ran["approved_via_grant_id"] == asked["grant_id"]
    handler.assert_called_once()


# --- C: platform_assign_tool_to_agent on an app that is not connected -------------------------


class _Query:
    def __init__(self, row=None):
        self.row = row

    def filter(self, *a, **k):
        return self

    def order_by(self, *a):   # the catalogue read for the app's display name
        return self

    def first(self):
        return self.row


class _Db:
    def __init__(self):
        self.added = []

    def query(self, *a):
        from core.models.composio_cache import ComposioAppCache

        if a and a[0] is ComposioAppCache:
            return _Query(NS(app_name="GMAIL", display_name="Gmail"))
        return _Query(None)

    def add(self, obj):
        self.added.append(obj)

    def flush(self):
        pass


def _assign(monkeypatch, connected):
    import core.composio.entity_manager as em
    from modules.tools.discovery import handlers_assignments

    agent = NS(id=323, name="Shopify Support Agent")
    monkeypatch.setattr(handlers_assignments, "resolve_agent", lambda db, ws, params: (agent, None))
    monkeypatch.setattr(em.EntityManager, "get_connected_apps", lambda self, ws: list(connected))
    db = _Db()
    result = asyncio.run(handlers_assignments.assign_tool_to_agent(
        db, WS, {"agent_name": "Shopify Support Agent", "app_name": "gmail"}))
    return result, db


def test_an_app_not_connected_is_assigned_and_the_answer_offers_the_connect(monkeypatch):
    result, db = _assign(monkeypatch, [])

    assert result["success"] is True and result["connected"] is False
    assert len(db.added) == 1 and db.added[0].app_name == "GMAIL", "the assignment is saved"
    assert "GMAIL is NOT connected for this workspace" in result["message"]
    assert "platform_connect_app" in result["next_step"] and "GMAIL" in result["next_step"]
    assert "platform_connect_app" not in result["message"], "the message stays plain words for the person"


def test_a_connected_app_has_no_next_step(monkeypatch):
    result, _ = _assign(monkeypatch, ["GMAIL"])

    assert result["connected"] is True and "next_step" not in result
