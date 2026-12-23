"""PRD-314 §4.2: Add to Slack, start and callback.

The real router with the REAL server-key, permission and step-up gates (only the workspace role is stubbed),
over real Postgres; Slack is answered by a stand-in.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

import core.auth.workspace_permission as permission_mod
from api import slack_connect
from channels.slack_app import oauth
from channels.slack_app import state as slack_state
from channels.slack_app.connections import TEAM_TAKEN
from config import config
from core.auth import step_up
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from tests.helpers_prd314_slack import (  # noqa: F401  (fixtures)
    BOT_TOKEN,
    CLIENT_SECRET,
    INSTALLER,
    SITE,
    TEAM,
    connect,
    exchanged,
    new_workspace,
    row_of,
    slack,
    slack_app,
    slack_db,
    slack_tables,
)

START = "/api/channels/slack/oauth/start"
CALLBACK = "/api/channels/slack/oauth/callback"
SLACK_STEP_UP_ROUTES = {("POST", START), ("POST", CALLBACK)}
FRESH, NEVER = (0, -1), (-1, -1)


def _person(ws, name="ana", *, fva=FRESH, auth_type="clerk") -> RequestContext:
    claims = {"fva": list(fva), "iat": int(time.time())}
    user = UserContext(id=f"user_{name}", email=f"{name}@example.com", raw_claims=claims)
    return RequestContext(user=user, workspace_id=ws, auth_type=auth_type)


@pytest.fixture
def world(slack_db, slack, monkeypatch):  # noqa: F811
    """A workspace, its owner signed in just now, and a client; ``as_`` changes who asks."""
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    w = SimpleNamespace(db=slack_db, slack=slack, ws=new_workspace(slack_db), role="owner")
    monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda db, ctx: w.role)
    monkeypatch.setattr(slack_connect, "resolve_user_pk", lambda db, ctx: None)
    app = FastAPI()
    step_up.install_step_up_handler(app)
    app.include_router(slack_connect.router)
    app.dependency_overrides[get_db] = lambda: slack_db

    def as_(ctx):
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx

    w.as_, w.client = as_, TestClient(app)
    as_(_person(w.ws))
    return w


def _state(w) -> str:
    answer = w.client.post(START)
    assert answer.status_code == 200, answer.text
    return parse_qs(urlsplit(answer.json()["authorize_url"]).query)["state"][0]


def _finish(w, state, code="placeholder-code"):
    return w.client.post(CALLBACK, json={"code": code, "state": state})


def _connections(w) -> int:
    return w.db.execute(text("SELECT count(*) FROM channel_connections WHERE workspace_id = CAST(:w AS uuid)"),
                        {"w": str(w.ws)}).scalar()


# ------------------------------------------------------------------ who may ask


@pytest.mark.parametrize("path", [START, CALLBACK])
def test_a_server_key_is_refused_with_a_sentence(world, path):
    world.as_(_person(world.ws, auth_type="sdk_key"))
    answer = world.client.post(path, json={"code": "c", "state": "s" * 12})
    assert (answer.status_code, answer.json()["detail"]) == (403, slack_connect.SERVER_KEY_REFUSED)
    assert world.slack.calls == [] and _connections(world) == 0


@pytest.mark.parametrize("path", [START, CALLBACK])
def test_a_member_who_may_not_manage_the_workspace_is_refused(world, path):
    world.role = "viewer"
    assert world.client.post(path, json={"code": "c", "state": "s" * 12}).status_code == 403
    assert world.slack.calls == []


@pytest.mark.parametrize("path", [START, CALLBACK])
def test_a_person_who_did_not_sign_in_recently_is_asked_to_confirm(world, path):
    world.as_(_person(world.ws, fva=NEVER))
    answer = world.client.post(path, json={"code": "c", "state": "s" * 12})
    assert (answer.status_code, answer.json()["code"]) == (403, "step_up_required")
    assert world.slack.calls == []


def test_a_callback_that_asked_to_confirm_works_afterwards_with_the_same_code_and_state(world):
    state = _state(world)
    world.as_(_person(world.ws, fva=NEVER))
    assert _finish(world, state).status_code == 403
    world.as_(_person(world.ws))
    assert _finish(world, state).status_code == 200


# ------------------------------------------------------------------ start


def test_start_answers_slacks_page_with_the_scopes_and_the_exact_return_address(world):
    url = urlsplit(world.client.post(START).json()["authorize_url"])
    query = parse_qs(url.query)
    assert f"{url.scheme}://{url.netloc}{url.path}" == oauth.AUTHORIZE_URL
    assert query["scope"] == ["app_mentions:read,chat:write,im:history"]
    assert query["redirect_uri"] == [f"{SITE}/tools/slack/callback"]
    assert CLIENT_SECRET not in url.query


@pytest.mark.parametrize("setting", ["SLACK_CLIENT_ID", "SLACK_CLIENT_SECRET", "SLACK_SIGNING_SECRET"])
def test_without_any_one_of_the_three_settings_there_is_no_add_to_slack(world, monkeypatch, setting):
    monkeypatch.setattr(config, setting, "")
    assert oauth.is_configured() is False  # what GET /platforms answers as one_click
    answer = world.client.post(START)
    assert (answer.status_code, answer.json()["detail"]) == (409, oauth.NOT_SET_UP)


def test_an_install_without_an_https_address_says_so(world, monkeypatch):
    monkeypatch.setattr(config, "FRONTEND_URL", "http://localhost:3000")
    answer = world.client.post(START)
    assert (answer.status_code, answer.json()["detail"]) == (409, oauth.NEEDS_HTTPS)


# ------------------------------------------------------------------ the state


def test_the_stored_state_is_neither_readable_nor_the_state_itself(world):
    state = _state(world)
    rows = world.db.execute(text("SELECT key, value FROM system_settings WHERE category = :c"),
                            {"c": slack_state.STATE_CATEGORY}).fetchall()
    assert rows and all(state not in row.key + str(row.value) for row in rows)
    assert all(str(world.ws) not in str(row.value) for row in rows)


def test_a_state_works_once(world):
    state = _state(world)
    assert _finish(world, state).status_code == 200
    again = _finish(world, state)
    assert (again.status_code, again.json()["detail"]) == (400, slack_state.STATE_REFUSED)
    assert len(world.slack.calls) == 1


def test_an_expired_state_is_refused(world, monkeypatch):
    state = _state(world)
    later = time.time() + slack_state.STATE_TTL_SECONDS + 1
    monkeypatch.setattr(slack_state, "time", SimpleNamespace(time=lambda: later))
    assert _finish(world, state).status_code == 400
    assert world.slack.calls == []


@pytest.mark.parametrize("who", ["another person", "another workspace"])
def test_a_state_is_no_good_to_anybody_else_and_stays_good_for_its_owner(world, who):
    state = _state(world)
    other = _person(world.ws, "ben") if who == "another person" else _person(new_workspace(world.db))
    world.as_(other)
    assert _finish(world, state).status_code == 400
    assert world.slack.calls == []
    world.as_(_person(world.ws))
    assert _finish(world, state).status_code == 200


def test_an_unknown_state_is_refused(world):
    assert _finish(world, "never-issued-" + uuid.uuid4().hex).status_code == 400
    assert world.slack.calls == []


# ------------------------------------------------------------------ the callback


def test_a_good_callback_saves_the_connection_and_answers_no_token(world, caplog):
    caplog.set_level(logging.DEBUG)
    answer = _finish(world, _state(world))
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body["platform"], body["status"], body["team"], body["reconnected"]) == (
        "slack", "active", "Example Bakery", False)
    row = row_of(world.db, body["id"])
    assert (row.workspace_id, row.slack_team_id, row.status) == (world.ws, TEAM, "active")
    # The token: encrypted in the row, and nowhere else.
    assert BOT_TOKEN not in json.dumps(row.config) + json.dumps(row.metadata_)
    assert BOT_TOKEN not in answer.text and BOT_TOKEN not in caplog.text
    assert "placeholder-code" not in caplog.text and CLIENT_SECRET not in caplog.text


def test_the_exchange_names_the_same_return_address_and_signs_in_with_the_apps_own_credentials(world):
    _finish(world, _state(world))
    [(url, sent)] = world.slack.calls
    assert url == oauth.EXCHANGE_URL
    assert sent["data"] == {"code": "placeholder-code", "redirect_uri": f"{SITE}/tools/slack/callback"}
    assert sent["auth"] == ("placeholder-client-id", CLIENT_SECRET)


def test_connecting_is_audited_without_the_token(world):
    _finish(world, _state(world))
    rows = world.db.execute(text("SELECT action, details FROM audit_logs WHERE workspace_id = CAST(:w AS uuid)"),
                            {"w": str(world.ws)}).fetchall()
    # The saved connection leaves a row by itself (PRD-313); the other one says which Slack team it is.
    assert sorted(row.action for row in rows) == ["channel:created", "channels:slack_connected"]
    assert not [row.action for row in rows if BOT_TOKEN in json.dumps(row.details)]


@pytest.mark.parametrize("answer, said", [
    ({"ok": False, "error": "invalid_code"}, oauth.CODE_REFUSED),
    ({"ok": False, "error": "bad_client_secret"}, oauth.REFUSED),
    (exchanged(scope="chat:write,im:history"), oauth.MISSING_SCOPES),
    (exchanged(is_enterprise_install=True), oauth.WHOLE_ORG),
    (exchanged(app_id=""), oauth.UNEXPECTED),
    (exchanged(team=None), oauth.UNEXPECTED),
    (exchanged(access_token=""), oauth.UNEXPECTED),
    (exchanged(token_type="user"), oauth.UNEXPECTED),
    (exchanged(expires_in=43200), oauth.UNEXPECTED),
    (httpx.ConnectError("no route"), oauth.UNREACHABLE),
], ids=["used code", "app settings", "missing scopes", "whole organisation", "no app", "no team", "no token",
        "not a bot", "token expires", "unreachable"])
def test_an_answer_that_is_not_right_saves_nothing(world, answer, said):
    world.slack.answers[oauth.EXCHANGE_URL] = answer
    refused = _finish(world, _state(world))
    assert (refused.status_code, refused.json()["detail"]) == (400, said)
    assert BOT_TOKEN not in refused.text and _connections(world) == 0


def test_a_slack_workspace_connected_elsewhere_is_refused_without_naming_where(world):
    elsewhere = new_workspace(world.db)
    connect(world.db, elsewhere)
    refused = _finish(world, _state(world))
    assert (refused.status_code, refused.json()["detail"]) == (409, TEAM_TAKEN)
    assert str(elsewhere) not in refused.text and _connections(world) == 0


# ------------------------------------------------------------------ the person who installed it


def test_automatoss_own_messages_go_to_the_person_who_installed_it(world):
    body = _finish(world, _state(world)).json()
    assert row_of(world.db, body["id"]).metadata_["default_target"] == INSTALLER


@pytest.mark.parametrize("authed_user", [None, {}, {"id": "not an id"}])
def test_with_no_installer_named_the_connection_is_made_and_the_default_stays_empty(world, authed_user):
    world.slack.answers[oauth.EXCHANGE_URL] = exchanged(authed_user=authed_user)
    body = _finish(world, _state(world)).json()
    assert row_of(world.db, body["id"]).metadata_["default_target"] is None
