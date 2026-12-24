"""Test on a GitHub App marked expired asks GitHub again, and a repaired App comes back into use."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from core.credentials.drivers import github_app
from core.credentials.encryption import get_encryption_service
from core.credentials.service import CredentialStore
from core.models.credentials import Credential, CredentialType
from modules.tools.partner import runner
from services.native_github import find_workspace_github_app
from tests.test_prd318_us104_credential_store import _run, isolated_db  # noqa: F401 — isolated_db is a fixture
from core.models.workspaces import Workspace

OLD_REFUSAL = "GitHub App installation 2 rejected token mint (HTTP 403)."


@pytest.fixture(scope="module")
def key_pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ).decode()


@pytest.fixture()
def expired_app(isolated_db, key_pem):  # noqa: F811
    """A workspace whose GitHub App was refused earlier: (db, credential)."""
    db = isolated_db
    ws_id = uuid.uuid4()
    db.add(Workspace(id=ws_id, name=f"ws-{ws_id.hex[:8]}", slug=f"ws-{ws_id.hex[:8]}"))
    ctype = db.query(CredentialType).filter(CredentialType.name == "github_app").first()
    if ctype is None:
        ctype = CredentialType(name="github_app", display_name="GitHub App", category="developer", schema_definition={})
        db.add(ctype)
    db.flush()
    cred = Credential(
        name=f"app-{ws_id.hex[:6]}", workspace_id=ws_id, credential_type_id=ctype.id, is_active=True,
        encrypted_data=get_encryption_service().encrypt_dict(
            {"app_id": "1", "installation_id": "2", "private_key_pem": key_pem, "allowed_repositories": "acme/gone"}
        ),
        test_status="expired", test_message=OLD_REFUSAL,
    )
    db.add(cred)
    db.flush()
    return db, cred


@pytest.fixture()
def github(monkeypatch):
    """GitHub, answering what the test says; ``github.calls`` holds each (method, path)."""
    state = SimpleNamespace(calls=[], answer=lambda: httpx.Response(200, json={"id": 2, "suspended_at": None}))

    async def send(method, url, headers, body, transport):
        assert headers["Authorization"].startswith("Bearer ")
        state.calls.append((method, httpx.URL(url).path))
        return state.answer()

    monkeypatch.setattr(github_app, "_send_github_request", send)
    monkeypatch.setattr("core.composio.expiry_notice.notify_expired", lambda *_a: None)
    github_app.clear_token_cache()
    return state


def _press_test(db, cred):
    return _run(CredentialStore(db).test_credential(cred.id, user_id="u1"))


def test_a_repaired_app_is_back_in_use_after_test(expired_app, github):
    db, cred = expired_app
    assert find_workspace_github_app(db, cred.workspace_id) is None

    said = _press_test(db, cred)

    assert github.calls == [("GET", "/app/installations/2")]
    assert (said.success, said.status, said.message) == (True, "not_tested", github_app.ACCEPTED_AGAIN_MESSAGE)
    assert cred.test_status == "not_tested"
    assert find_workspace_github_app(db, cred.workspace_id)[0].id == cred.id


@pytest.mark.parametrize("answer, words", [
    (lambda: httpx.Response(401, json={}), "does not accept App installation 2 (HTTP 401)"),
    (lambda: httpx.Response(404, json={}), "does not accept App installation 2 (HTTP 404)"),
    (lambda: httpx.Response(200, json={"id": 2, "suspended_at": "2026-12-01T00:00:00Z"}), "is suspended on GitHub"),
    (lambda: httpx.Response(502, text="bad gateway"), "Still marked as expired: GitHub could not check"),
    (lambda: httpx.Response(200, json={"message": "hello"}), "Still marked as expired: the answer is not a GitHub App"),
    (lambda: httpx.Response(200, json=[1]), "Still marked as expired: the answer is not a GitHub App"),
    (lambda: httpx.Response(200, text="<html>"), "Still marked as expired: GitHub could not be reached"),
])
def test_an_app_github_does_not_accept_stays_expired_with_todays_reason(expired_app, github, answer, words):
    db, cred = expired_app
    github.answer = answer

    said = _press_test(db, cred)

    assert (said.success, said.status) == (False, "expired")
    assert words in said.message
    assert cred.test_status == "expired" and cred.test_message == said.message
    assert find_workspace_github_app(db, cred.workspace_id) is None


def test_no_answer_from_github_keeps_the_mark(expired_app, github):
    db, cred = expired_app

    def down():
        raise httpx.ConnectTimeout("")

    github.answer = down
    said = _press_test(db, cred)
    assert said.status == "expired" and "could not be reached" in said.message


def test_an_app_that_is_not_marked_expired_is_not_asked_about(expired_app, github):
    db, cred = expired_app
    cred.test_status, cred.test_message = "not_tested", None
    db.flush()
    assert _press_test(db, cred).status == "not_tested"
    assert github.calls == []


def test_a_token_github_grants_takes_the_mark_off(expired_app, github):
    """The git proxy and connectors mint without reading the mark, so their success proves it is out of date."""
    db, cred = expired_app
    fields = get_encryption_service().decrypt_dict(cred.encrypted_data)
    github.answer = lambda: httpx.Response(201, json={"token": "ghs_x", "permissions": {"contents": "read"}})
    _run(github_app.mint_installation_token(
        app_id="1", private_key_pem=fields["private_key_pem"], installation_id="2", repository="acme/site",
        permissions={"contents": "read"}, db=db, credential=cred, workspace_id=cred.workspace_id,
    ))
    assert cred.test_status == "not_tested"
    assert find_workspace_github_app(db, cred.workspace_id) is not None


def _pack_call(cred, workspace_id):
    """A partner pack signing a call with this App, as the runner does; answers the headers it would send."""
    fields = get_encryption_service().decrypt_dict(cred.encrypted_data)
    resolved = runner.Resolved("github_pdlc", None, "github_pdlc_issues", cred.id, auth_driver="github_app")
    operation = SimpleNamespace(headers={}, github_permissions={"issues": "read"})
    _, headers = _run(runner._resolve_request_auth(resolved, operation, {}, fields, workspace_id))
    return headers


@pytest.fixture()
def pack(expired_app, github, monkeypatch):
    db, _ = expired_app
    github.answer = lambda: httpx.Response(201, json={"token": "ghs_x", "permissions": {"issues": "read"}})
    monkeypatch.setattr(runner, "render_repository_template", lambda *_a: "acme/gone")
    monkeypatch.setattr(runner, "on_own_session", lambda work, *a: work(db, *a))


def test_a_token_granted_to_a_partner_pack_takes_the_mark_off(expired_app, pack):
    db, cred = expired_app
    assert _pack_call(cred, cred.workspace_id)["Authorization"] == "Bearer ghs_x"
    assert cred.test_status == "not_tested"
    assert find_workspace_github_app(db, cred.workspace_id) is not None


def test_a_partner_pack_never_changes_another_workspaces_credential(expired_app, pack):
    _, cred = expired_app
    _pack_call(cred, uuid.uuid4())
    assert cred.test_status == "expired"


def test_a_mark_that_cannot_be_cleared_does_not_stop_the_packs_call(expired_app, pack, monkeypatch):
    _, cred = expired_app

    def broken(*_a):
        raise RuntimeError("no database")

    monkeypatch.setattr(runner, "on_own_session", broken)
    assert _pack_call(cred, cred.workspace_id)["Authorization"] == "Bearer ghs_x"
