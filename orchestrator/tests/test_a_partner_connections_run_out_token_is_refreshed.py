"""A partner tool or an MCP server reached with an OAuth connection: a token that has run out is refreshed before the
call. Both sent the stored token as it was, so an hour after somebody connected, every call was refused by the partner
until a person connected again (PRD-295 S1.1). No database, no network."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from core.credentials.drivers import oauth2_pkce
from modules.tools.mcp_out import runner as mcp_runner
from modules.tools.mcp_out.registry import InstalledMcpServer
from modules.tools.partner import runner, store
from modules.tools.partner.request import PartnerRefusal

WORKSPACE, CREDENTIAL_ID, PERSON = uuid4(), 55, "user-1"
CONNECTION = {"token_url": "https://partner.example/oauth/token", "base_url": "https://partner.example",
              "scope_kind": "workspace", "access_token": "stored"}
WITH_EXPIRY = {**CONNECTION, "expires_at": "2026-01-01T00:00:00+00:00"}


@pytest.fixture
def stored(monkeypatch):
    """The workspace's connection as its row, and what the driver was asked; it answers a refreshed token."""
    row = NS(id=CREDENTIAL_ID, workspace_id=WORKSPACE, source_kind="internal_encrypted")
    seen = NS(row=row, asked=[], answer="refreshed")

    async def driver(_db, *, credential, workspace_id, acting_user_id):
        seen.asked.append((credential, workspace_id, acting_user_id))
        if isinstance(seen.answer, Exception):
            raise seen.answer
        return seen.answer

    monkeypatch.setattr(oauth2_pkce, "get_or_refresh_access_token", driver)
    monkeypatch.setattr(store, "on_own_session", lambda work, *args: work(NS(get=lambda _model, _id: seen.row), *args))
    return seen


def _pack_headers(fields):
    resolved = NS(auth_driver="oauth2_app_connection", credential_id=CREDENTIAL_ID)
    _, headers = asyncio.run(runner._resolve_request_auth(
        resolved, NS(headers={}), {}, fields, WORKSPACE, acting_user_id=PERSON))
    return headers


def _mcp_headers(fields, monkeypatch):
    server = InstalledMcpServer(
        name="linear", display_name="Linear", endpoint_url="https://partner.example/mcp", credential_id=CREDENTIAL_ID,
        allow_tools=(), max_tools=1, trust_read_only_hints=False, agents=(1,), cached_tools=())
    monkeypatch.setattr(mcp_runner, "on_own_session", lambda *_a: fields)
    return asyncio.run(mcp_runner._auth_headers_for(server, WORKSPACE, acting_user_id=PERSON))


def test_a_connection_with_an_expiry_sends_the_token_the_driver_gives(stored, monkeypatch):
    refreshed = {"Authorization": "Bearer refreshed"}
    assert _pack_headers(WITH_EXPIRY) == refreshed and _mcp_headers(WITH_EXPIRY, monkeypatch) == refreshed
    assert stored.asked == [(stored.row, WORKSPACE, PERSON)] * 2


def test_a_token_with_no_expiry_is_sent_as_it_is_stored(stored, monkeypatch):
    as_stored = {"Authorization": "Bearer stored"}
    assert _pack_headers(CONNECTION) == as_stored and _mcp_headers(CONNECTION, monkeypatch) == as_stored
    assert stored.asked == []


def test_a_connection_kept_in_an_outside_vault_is_renewed_there(stored):
    stored.row.source_kind = "vault"
    assert _pack_headers(WITH_EXPIRY) == {"Authorization": "Bearer stored"} and stored.asked == []


@pytest.mark.parametrize("answer, said", [
    (oauth2_pkce.OAuthTokenExpiredError("OAuth refresh rejected (invalid_grant); reconnect required."), "reconnect required"),
    (TimeoutError("the lock was not free in time"), "could not be refreshed"),
])
def test_a_token_that_cannot_be_refreshed_is_not_sent(stored, monkeypatch, answer, said):
    stored.answer = answer
    with pytest.raises(PartnerRefusal, match=said) as refused:
        _pack_headers(WITH_EXPIRY)
    assert refused.value.code == runner.CREDENTIAL_FAILED
    with pytest.raises(PartnerRefusal, match=said) as refused:
        _mcp_headers(WITH_EXPIRY, monkeypatch)
    assert refused.value.code == "mcp_credential_failed"


def test_another_workspaces_connection_is_never_refreshed(stored):
    stored.row.workspace_id = uuid4()
    with pytest.raises(PartnerRefusal, match="no longer in this workspace"):
        _pack_headers(WITH_EXPIRY)
    assert stored.asked == []


def test_another_persons_connection_is_refused_before_the_driver_is_asked(stored):
    with pytest.raises(PartnerRefusal, match="personal") as refused:
        _pack_headers({**WITH_EXPIRY, "scope_kind": "user", "owner_user_id": "user-2"})
    assert refused.value.status_code == 403 and stored.asked == []
