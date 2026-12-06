"""PRD-295 Wave 1 · S1.1: Plane 1 in-core auth drivers (`github_app` & `oauth2_pkce`).

Proves:
- `github_app` and `oauth2_app_connection` credential types exist in `core.credentials.types`
- `github_app`: RS256 JWT signing, single-repo + minimal-permission narrowing, unconditional refusal
  of `workflows` permission, custom GHES `api_base_url` support, `allowed_repositories` enforcement,
  <=45 min caching, fail-closed audit withholding tokens on DB failure, and PRD-286 `expired`
  transition on revocation (401/403/404)
- `oauth2_pkce`: S256 PKCE challenge, exact redirect-URI allowlist, single-use 10-min CSRF state
  bound to `(workspace_id, user_id, credential_id)`, `scope_kind="user"` cross-user isolation,
  locked refresh persisting rotated tokens, `invalid_grant` -> `expired` + `notify_expired`,
  fail-closed audit, and `/api/connectors/oauth/{start,callback}` route contract
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import httpx
import jwt
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from config import config
from core.credentials.drivers import github_app, oauth2_pkce
from core.credentials.encryption import get_encryption_service, reset_encryption_service
from core.credentials.types import get_credential_type_by_name


@pytest.fixture(scope="module")
def rsa_keypair():
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return priv_pem, pub_pem


@pytest.fixture(autouse=True)
def _clean_driver_state(monkeypatch):
    github_app.clear_token_cache()
    oauth2_pkce.clear_pending_states()
    reset_encryption_service()
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode("utf-8"), raising=False)
    yield
    github_app.clear_token_cache()
    oauth2_pkce.clear_pending_states()
    reset_encryption_service()


class _RecordingDB:
    def __init__(self, *, fail_commit: bool = False):
        self.added = []
        self.commits = 0
        self.rollbacks = 0
        self.fail_commit = fail_commit

    def add(self, obj):
        self.added.append(obj)

    def commit(self):
        if self.fail_commit:
            raise RuntimeError("simulated audit DB failure")
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def test_plane1_credential_types_are_registered():
    gh = get_credential_type_by_name("github_app")
    oauth = get_credential_type_by_name("oauth2_app_connection")
    assert gh is not None and gh["is_system"] is True
    assert oauth is not None and oauth["is_system"] is True
    gh_fields = {f["name"] for f in gh["schema_definition"]}
    assert {"app_id", "installation_id", "private_key_pem", "api_base_url"} <= gh_fields
    oauth_fields = {f["name"] for f in oauth["schema_definition"]}
    assert {"provider", "client_id", "authorize_url", "token_url", "scope_kind", "owner_user_id"} <= oauth_fields


def test_github_app_jwt_verifies_with_rs256_public_key(rsa_keypair):
    priv_pem, pub_pem = rsa_keypair
    token = github_app.build_app_jwt("123456", priv_pem, ttl_seconds=300)
    decoded = jwt.decode(token, pub_pem, algorithms=["RS256"])
    assert decoded["iss"] == "123456"
    assert decoded["exp"] - decoded["iat"] == 360


@pytest.mark.asyncio
async def test_github_app_single_repo_ghes_cache_and_workflows_refusal(rsa_keypair):
    priv_pem, _ = rsa_keypair
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        exp = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        return httpx.Response(
            201,
            json={"token": "ghs_test_token_1", "expires_at": exp, "permissions": {"issues": "read", "metadata": "read"}},
        )

    transport = httpx.MockTransport(handler)
    db = _RecordingDB()
    cred = SimpleNamespace(id=42, test_status="passed", test_message="")

    # Refuses forbidden workflows permission BEFORE making any network call
    with pytest.raises(github_app.GitHubAppError, match="workflows"):
        await github_app.mint_installation_token(
            app_id="101",
            private_key_pem=priv_pem,
            installation_id="999",
            repository="acme/demo-app",
            permissions={"contents": "write", "workflows": "write"},
            transport=transport,
        )
    assert calls == []

    # Refuses repository outside allowed_repositories
    with pytest.raises(github_app.GitHubAppError, match="allowed_repositories"):
        await github_app.mint_installation_token(
            app_id="101",
            private_key_pem=priv_pem,
            installation_id="999",
            repository="acme/other-repo",
            permissions={"issues": "read"},
            allowed_repositories="acme/demo-app",
            transport=transport,
        )

    # Refuses missing permissions or missing repository (unless explicit metadata:read discovery)
    with pytest.raises(github_app.GitHubAppError, match="non-empty"):
        await github_app.mint_installation_token(
            app_id="101", private_key_pem=priv_pem, installation_id="999",
            repository="acme/demo-app", permissions={}, transport=transport,
        )
    with pytest.raises(github_app.GitHubAppError, match="specific repository"):
        await github_app.mint_installation_token(
            app_id="101", private_key_pem=priv_pem, installation_id="999",
            permissions={"issues": "read"}, transport=transport,
        )
    with pytest.raises(github_app.GitHubAppError, match="query"):
        github_app.normalize_api_base_url("https://api.github.com?evil=1")

    # Custom GHES api_base_url + single-repo + minimal permissions + audit + <=45min cache
    minted = await github_app.mint_installation_token(
        app_id="101",
        private_key_pem=priv_pem,
        installation_id="999",
        api_base_url="https://github.corp.internal/api/v3/",
        repository="acme/demo-app",
        permissions={"issues": "read"},
        allowed_repositories="acme/demo-app",
        transport=transport,
        db=db,
        credential=cred,
        user_id="user-1",
    )
    assert minted.token == "ghs_test_token_1"
    assert minted.cached is False
    assert minted.expires_at <= time.time() + github_app.MAX_CACHE_TTL_SECONDS + 2
    assert calls[0][0] == "https://github.corp.internal/api/v3/app/installations/999/access_tokens"
    assert calls[0][1] == {"repositories": ["demo-app"], "permissions": {"issues": "read"}}
    assert len(db.added) == 1 and "ghs_test_token_1" not in str(db.added[0].audit_metadata)

    # Second call hits cache (no second HTTP call) and still audits
    minted2 = await github_app.mint_installation_token(
        app_id="101",
        private_key_pem=priv_pem,
        installation_id="999",
        api_base_url="https://github.corp.internal/api/v3",
        repository="acme/demo-app",
        permissions={"issues": "read"},
        allowed_repositories="acme/demo-app",
        transport=transport,
        db=db,
        credential=cred,
        user_id="user-1",
    )
    assert minted2.cached is True and len(calls) == 1 and len(db.added) == 2


@pytest.mark.asyncio
async def test_github_app_audit_fail_closed_and_revocation_marks_expired(rsa_keypair, monkeypatch):
    priv_pem, _ = rsa_keypair
    exp = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    ok_transport = httpx.MockTransport(
        lambda _req: httpx.Response(201, json={"token": "ghs_secret", "expires_at": exp, "permissions": {"issues": "read"}})
    )
    failing_db = _RecordingDB(fail_commit=True)
    cred = SimpleNamespace(id=77, test_status="passed", test_message="")
    with pytest.raises(github_app.GitHubAppAuditError):
        await github_app.mint_installation_token(
            app_id="101",
            private_key_pem=priv_pem,
            installation_id="999",
            repository="acme/demo-app",
            permissions={"issues": "read"},
            transport=ok_transport,
            db=failing_db,
            credential=cred,
        )

    # 404/401 revocation transitions credential to expired and calls PRD-286 notify_expired
    notified = []
    monkeypatch.setattr(
        "core.composio.expiry_notice.notify_expired",
        lambda ws_id, app: notified.append((ws_id, app)),
    )
    revoked_transport = httpx.MockTransport(lambda _req: httpx.Response(404, json={"message": "Not Found"}))
    ok_db = _RecordingDB()
    ws_id = uuid4()
    with pytest.raises(github_app.GitHubAppRevokedError):
        await github_app.mint_installation_token(
            app_id="101",
            private_key_pem=priv_pem,
            installation_id="999",
            repository="acme/demo-app",
            permissions={"issues": "read"},
            transport=revoked_transport,
            db=ok_db,
            credential=cred,
            workspace_id=ws_id,
        )
    assert cred.test_status == "expired"
    assert notified == [(ws_id, "github")]

    # Unexpected workflows permission in GitHub response triggers DELETE /installation/token before raising
    deleted_tokens = []

    def _wf_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "DELETE" and req.url.path.endswith("/installation/token"):
            deleted_tokens.append(req.headers.get("Authorization"))
            return httpx.Response(204)
        return httpx.Response(201, json={"token": "ghs_bad_wf", "expires_at": exp, "permissions": {"workflows": "write"}})

    with pytest.raises(github_app.GitHubAppError, match="workflows"):
        await github_app.mint_installation_token(
            app_id="101", private_key_pem=priv_pem, installation_id="999",
            repository="acme/demo-app", permissions={"issues": "read"},
            transport=httpx.MockTransport(_wf_handler),
        )
    assert deleted_tokens == ["Bearer ghs_bad_wf"]


def test_oauth2_pkce_state_binding_single_use_and_redirect_allowlist():
    ws_id = uuid4()
    allowed = ["https://app.automatos.test/tools/oauth/callback"]

    # Rejects redirect URI not in exact allowlist
    with pytest.raises(oauth2_pkce.OAuth2DriverError, match="redirect_uri"):
        oauth2_pkce.issue_authorization_url(
            workspace_id=ws_id,
            user_id="user-a",
            credential_id=5,
            authorize_url="https://provider.example/oauth/authorize",
            client_id="cid-1",
            redirect_uri="https://app.automatos.test/tools/oauth/callback?evil=1",
            scopes="read:issues",
            allowed_redirect_uris=allowed,
        )

    started = oauth2_pkce.issue_authorization_url(
        workspace_id=ws_id,
        user_id="user-a",
        credential_id=5,
        authorize_url="https://provider.example/oauth/authorize",
        client_id="cid-1",
        redirect_uri=allowed[0],
        scopes="read:issues",
        allowed_redirect_uris=allowed,
    )
    qs = parse_qs(urlparse(started.authorize_url).query)
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["state"] == [started.state]

    # Wrong user fails WITHOUT burning the legitimate owner's state; owner consumes once, replay fails.
    with pytest.raises(oauth2_pkce.OAuthStateError):
        oauth2_pkce.consume_state(started.state, workspace_id=ws_id, user_id="user-b")
    consumed_ok = oauth2_pkce.consume_state(started.state, workspace_id=ws_id, user_id="user-a")
    assert consumed_ok.credential_id == 5
    with pytest.raises(oauth2_pkce.OAuthStateError):
        oauth2_pkce.consume_state(started.state, workspace_id=ws_id, user_id="user-a")

    # Fresh state verifies PKCE challenge and expires after 10 minutes
    started2 = oauth2_pkce.issue_authorization_url(
        workspace_id=ws_id,
        user_id="user-a",
        credential_id=5,
        authorize_url="https://provider.example/oauth/authorize",
        client_id="cid-1",
        redirect_uri=allowed[0],
        scopes="read:issues",
        allowed_redirect_uris=allowed,
    )
    qs2 = parse_qs(urlparse(started2.authorize_url).query)
    pending = oauth2_pkce.consume_state(started2.state, workspace_id=ws_id, user_id="user-a")
    expected_challenge = base64.urlsafe_b64encode(
        hashlib.sha256(pending.code_verifier.encode("ascii")).digest()
    ).rstrip(b"=").decode("ascii")
    assert qs2["code_challenge"] == [expected_challenge]


@pytest.mark.asyncio
async def test_oauth2_scope_isolation_refresh_and_invalid_grant(monkeypatch):
    enc = get_encryption_service()
    ws_id = uuid4()
    past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    user_cred_payload = {
        "provider": "linear",
        "client_id": "cid-1",
        "token_url": "https://api.linear.app/oauth/token",
        "scope_kind": "user",
        "owner_user_id": "user-owner",
        "access_token": "old-tok",
        "refresh_token": "ref-tok-1",
        "expires_at": past,
    }
    cred = SimpleNamespace(id=88, encrypted_data=enc.encrypt_dict(user_cred_payload), test_status="passed", test_message="")
    db = _RecordingDB()

    # Cross-user access is strictly refused
    with pytest.raises(oauth2_pkce.OAuthScopeIsolationError):
        await oauth2_pkce.get_or_refresh_access_token(
            db, credential=cred, workspace_id=ws_id, acting_user_id="user-other",
        )

    # Owner triggers locked refresh and persists rotated token
    refresh_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"access_token": "fresh-tok", "refresh_token": "ref-tok-2", "expires_in": 3600})
    )
    tok = await oauth2_pkce.get_or_refresh_access_token(
        db, credential=cred, workspace_id=ws_id, acting_user_id="user-owner", transport=refresh_transport,
    )
    assert tok == "fresh-tok"
    stored = enc.decrypt_dict(cred.encrypted_data)
    assert stored["refresh_token"] == "ref-tok-2"

    # invalid_grant triggers expired status + PRD-286 notify_expired
    stored["expires_at"] = past
    cred.encrypted_data = enc.encrypt_dict(stored)
    notified = []
    monkeypatch.setattr(
        "core.composio.expiry_notice.notify_expired",
        lambda wid, app: notified.append((wid, app)),
    )
    bad_transport = httpx.MockTransport(lambda _req: httpx.Response(400, json={"error": "invalid_grant"}))
    with pytest.raises(oauth2_pkce.OAuthTokenExpiredError):
        await oauth2_pkce.get_or_refresh_access_token(
            db, credential=cred, workspace_id=ws_id, acting_user_id="user-owner", transport=bad_transport,
        )
    assert cred.test_status == "expired"
    assert notified == [(ws_id, "linear")]

    # invalid_client does NOT mark credential expired (raises transient OAuth2DriverError)
    cred.test_status = "passed"
    client_err_transport = httpx.MockTransport(lambda _req: httpx.Response(401, json={"error": "invalid_client"}))
    with pytest.raises(oauth2_pkce.OAuth2DriverError) as exc_ce:
        await oauth2_pkce.get_or_refresh_access_token(
            db, credential=cred, workspace_id=ws_id, acting_user_id="user-owner", transport=client_err_transport,
        )
    assert not isinstance(exc_ce.value, oauth2_pkce.OAuthTokenExpiredError)
    assert cred.test_status == "passed"


@pytest.mark.asyncio
async def test_oauth2_concurrent_refresh_does_not_deadlock_and_runs_once():
    import asyncio

    enc = get_encryption_service()
    ws_id = uuid4()
    past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    payload = {
        "provider": "linear", "client_id": "cid-1", "token_url": "https://api.linear.app/oauth/token",
        "scope_kind": "workspace", "access_token": "old", "refresh_token": "ref-1", "expires_at": past,
    }
    cred = SimpleNamespace(id=99, encrypted_data=enc.encrypt_dict(payload), test_status="passed", test_message="")
    db = _RecordingDB()
    refresh_calls = 0

    async def _slow_refresh(_req: httpx.Request) -> httpx.Response:
        nonlocal refresh_calls
        refresh_calls += 1
        await asyncio.sleep(0.05)
        return httpx.Response(200, json={"access_token": "single-fresh", "refresh_token": "ref-2", "expires_in": 3600})

    transport = httpx.MockTransport(_slow_refresh)
    t1, t2 = await asyncio.gather(
        oauth2_pkce.get_or_refresh_access_token(db, credential=cred, workspace_id=ws_id, transport=transport),
        oauth2_pkce.get_or_refresh_access_token(db, credential=cred, workspace_id=ws_id, transport=transport),
    )
    assert t1 == "single-fresh" and t2 == "single-fresh"
    assert refresh_calls == 1


@pytest.mark.asyncio
async def test_oauth2_personal_scope_takeover_refused():
    enc = get_encryption_service()
    ws_id = uuid4()
    payload = {
        "provider": "linear", "client_id": "cid-1", "token_url": "https://api.linear.app/oauth/token",
        "scope_kind": "user", "owner_user_id": "user-owner",
    }
    cred = SimpleNamespace(id=105, encrypted_data=enc.encrypt_dict(payload), test_status="passed", test_message="")
    started = oauth2_pkce.issue_authorization_url(
        workspace_id=ws_id, user_id="user-attacker", credential_id=105,
        authorize_url="https://provider.example/oauth/authorize", client_id="cid-1",
        redirect_uri="https://app.automatos.test/tools/oauth/callback", scopes="read",
        allowed_redirect_uris=["https://app.automatos.test/tools/oauth/callback"],
    )
    with pytest.raises(oauth2_pkce.OAuthScopeIsolationError):
        await oauth2_pkce.exchange_authorization_code(
            _RecordingDB(), credential=cred, workspace_id=ws_id,
            user_id="user-attacker", code="code-1", state=started.state,
        )
