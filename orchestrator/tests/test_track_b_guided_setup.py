"""Track B (IDEA-068): Guided A2UI setup card (`setup_connection@1`), zero-secret vault capture,
and Composio OAuth scope-mismatch reconnect cards (`connect_app@1`)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.credentials_guided_setup import router as guided_setup_router
from config import config
from consumers.chatbot.turn_parts import (
    CONNECT_APP_PART,
    SETUP_CONNECTION_PART,
    connect_app_part,
    setup_connection_part,
    turn_parts,
)
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.composio.expired_calls import INSUFFICIENT_SCOPE_TYPE, detect_missing_scopes, expiry_checked
from core.credentials.external_sources import SOURCE_INTERNAL
from core.database.database import get_db
from core.models.core import User
from core.models.credentials import Credential
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.handlers_setup_cards import (
    CODE_NOT_ALLOWED,
    CODE_SECRET_IN_CHAT,
    CODE_UNSUPPORTED_TYPE,
    show_setup_card,
)
from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS
from modules.tools.execution.key_card import looks_like_a_key
from modules.tools.execution.setup_card import (
    ALLOWED_DEEP_LINK_HOSTS,
    SETUP_MANIFESTS,
    SHOW_SETUP_CARD,
    is_allowed_deep_link,
    setup_card_part,
)


def _seed_ws(db):
    ws = Workspace(id=uuid4(), name="Guided Setup WS", slug=f"gs-{uuid4().hex[:8]}", owner_id=1)
    base = int(uuid4().int % 700_000) + 100_000
    admin = User(id=base, clerk_user_id=f"u_{base}", email=f"admin.{base}@example.com", username=f"admin_{base}", is_active=True)
    editor = User(id=base + 1, clerk_user_id=f"u_{base + 1}", email=f"ed.{base}@example.com", username=f"ed_{base}", is_active=True)
    db.add_all([admin, editor])
    ws.owner_id = admin.id
    db.add(ws)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=admin.id, role="admin", is_active=True))
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=editor.id, role="editor", is_active=True))
    db.commit()
    return ws, admin, editor


def _client(db, ws_id, user: User, *, pass_step_up: bool = False) -> TestClient:
    from api.credentials import STEP_UP

    app = FastAPI()
    app.include_router(guided_setup_router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        user=SimpleNamespace(id=user.id, clerk_user_id=user.clerk_user_id, email=user.email, system_role="user"),
        workspace_id=ws_id,
        auth_type="clerk",
    )
    if pass_step_up:
        app.dependency_overrides[STEP_UP] = lambda: None
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Manifest registry, anti-phishing, secret detection, and tool registration
# ---------------------------------------------------------------------------


def test_server_pinned_manifests_and_anti_phishing():
    assert set(SETUP_MANIFESTS) == {
        "docker_sandboxes",
        "cloudflare_sandbox",
        "github_app",
        "jira_api_token",
        "google_firebase_hosting",
        "aws_amplify_hosting",
    }
    for key, manifest in SETUP_MANIFESTS.items():
        assert is_allowed_deep_link(manifest.deep_link_url), f"{key} deep link not allowlisted"

    # Prompt-injected phishing URL & arbitrary fields are completely discarded and rebuilt from server registry
    injected = setup_card_part({
        "credential_type": "docker_sandboxes",
        "deep_link_url": "https://evil.phish.example/steal-token",
        "fields": [{"name": "ssn", "label": "SSN", "kind": "text"}],
        "reason": "Connect Docker for PDLC coding",
    })
    assert injected is not None
    assert injected["type"] == SETUP_CONNECTION_PART
    assert injected["deep_link_url"] == "https://app.docker.com/settings/personal-access-tokens"
    assert [f["name"] for f in injected["fields"]] == ["token", "org", "mode"]
    assert "evil.phish.example" not in str(injected)

    # Secret-shaped reason is rejected cleanly
    assert setup_card_part({
        "credential_type": "docker_sandboxes",
        "reason": "Use dckr_pat_AbCdEf1234567890",
    }) is None

    # Extended secret detector catches Docker PATs, Slack tokens, PEM headers, Bearer tokens, Atlassian tokens
    for secret in (
        "dckr_pat_AbCdEf1234567890",
        "xoxb-1234567890-abcdef1234",
        "xapp-1-A0123456789-abcdef1234",
        "-----BEGIN RSA PRIVATE KEY-----",
        "Bearer eyJhbGciOiJIUzI1NiJ9.payload",
        "ATATT3xFfGF0123456789",
        "ya29.a0AfB_byC1234567890abcdef",
    ):
        assert looks_like_a_key(secret), f"Failed to detect secret: {secret}"
    assert not is_allowed_deep_link("https://evil.example/tokens")
    assert not is_allowed_deep_link("http://app.docker.com/settings/personal-access-tokens")
    assert is_allowed_deep_link("https://app.docker.com/settings/personal-access-tokens")
    assert ALLOWED_DEEP_LINK_HOSTS.issuperset({"app.docker.com"})
    # Descriptive hyphenated slot names stay valid (not misclassified as secrets)
    assert not looks_like_a_key("Docker-Sandbox-Production-US-East-01")
    from modules.tools.execution.setup_card import sanitize_slot_name
    assert sanitize_slot_name("Docker-Sandbox-Production-US-East-01") == "Docker-Sandbox-Production-US-East-01"


def test_show_setup_card_tool_refuses_secrets_non_admins_and_unknown_types(db_session, monkeypatch):
    ws, admin, editor = _seed_ws(db_session)
    assert get_action_registry().get(SHOW_SETUP_CARD) is not None
    assert PLATFORM_HANDLERS[SHOW_SETUP_CARD] is show_setup_card

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")

    # 1. Secret in parameter refused immediately (never echoed!)
    secret_val = "dckr_pat_SuperSecret987654321"
    res_secret = asyncio.run(show_setup_card(db_session, ws.id, {
        "credential_type": "docker_sandboxes",
        "token": secret_val,
        "_driving_user_id": admin.id,
    }))
    assert res_secret["success"] is False and res_secret["error_code"] == CODE_SECRET_IN_CHAT
    assert secret_val not in str(res_secret)

    # 2. Editor (non-admin) refused on multi-person edition
    res_editor = asyncio.run(show_setup_card(db_session, ws.id, {
        "credential_type": "docker_sandboxes",
        "_driving_user_id": editor.id,
    }))
    assert res_editor["success"] is False and res_editor["error_code"] == CODE_NOT_ALLOWED

    # 3. Unknown type refused
    res_bad = asyncio.run(show_setup_card(db_session, ws.id, {
        "credential_type": "unknown_thing",
        "_driving_user_id": admin.id,
    }))
    assert res_bad["success"] is False and res_bad["error_code"] == CODE_UNSUPPORTED_TYPE

    # 4. Admin succeeds and produces a valid setup_connection@1 turn part
    res_ok = asyncio.run(show_setup_card(db_session, ws.id, {
        "credential_type": "docker",
        "slot_name": "pdlc-docker",
        "reason": "Run isolated PDLC sandboxes",
        "_driving_user_id": admin.id,
    }))
    assert res_ok["success"] is True
    part = setup_connection_part(SHOW_SETUP_CARD, res_ok)
    assert part is not None and part["type"] == SETUP_CONNECTION_PART
    assert part["credential_type"] == "docker_sandboxes" and part["slot_name"] == "pdlc-docker"

    res_ok2 = asyncio.run(show_setup_card(db_session, ws.id, {
        "credential_type": "docker",
        "slot_name": "pdlc-docker-staging",
        "_driving_user_id": admin.id,
    }))
    tracker = SimpleNamespace(outcomes=[
        (SHOW_SETUP_CARD, {"credential_type": "docker"}, res_ok),
        (SHOW_SETUP_CARD, {"credential_type": "docker"}, res_ok2),
        (SHOW_SETUP_CARD, {"credential_type": "docker"}, res_ok),
    ])
    built = turn_parts(SimpleNamespace(), tracker)
    setup_parts = [p for p in built if p.get("type") == SETUP_CONNECTION_PART]
    assert [p["slot_name"] for p in setup_parts] == ["pdlc-docker", "pdlc-docker-staging"]


# ---------------------------------------------------------------------------
# 2. Direct browser-to-vault API: local Fernet, Enterprise Vault-Ref, SSRF, RBAC
# ---------------------------------------------------------------------------


def test_guided_setup_api_local_vault_ssrf_rbac_and_enterprise_vault_ref(db_session, monkeypatch):
    ws, admin, editor = _seed_ws(db_session)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")

    admin_c = _client(db_session, ws.id, admin)
    editor_c = _client(db_session, ws.id, editor)

    # Non-admin refused on POST (403), allowed read-only GET manifests
    assert editor_c.get("/api/credentials/guided-setup/manifests").status_code == 200
    assert editor_c.post("/api/credentials/guided-setup", json={
        "credential_type": "docker_sandboxes",
        "fields": {"token": "dckr_pat_EditorBlocked12345"},
    }).status_code == 403

    # Step-up auth refuses stale Clerk sessions on SaaS (403)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    assert admin_c.post("/api/credentials/guided-setup", json={
        "credential_type": "cloudflare_sandbox",
        "fields": {
            "api_token": "cfut_TestToken1234567890",
            "worker_url": "http://169.254.169.254/latest/meta-data",
            "account_id": "abc123",
        },
    }).status_code == 403

    # With step-up satisfied, SSRF guard blocks loopback / metadata / RFC1918 URLs (400)
    fresh_admin_c = _client(db_session, ws.id, admin, pass_step_up=True)
    assert fresh_admin_c.post("/api/credentials/guided-setup", json={
        "credential_type": "cloudflare_sandbox",
        "fields": {
            "api_token": "cfut_TestToken1234567890",
            "worker_url": "http://169.254.169.254/latest/meta-data",
            "account_id": "abc123",
        },
    }).status_code == 400

    # Local encrypted save succeeds, zero plaintext in response or audit log, manifests report connected=True
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    secret_pat = "dckr_pat_" + "LiveVault" + "Test99887766"
    r_save = admin_c.post("/api/credentials/guided-setup", json={
        "credential_type": "docker_sandboxes",
        "slot_name": "pdlc-docker",
        "source_kind": "local",
        "fields": {"token": secret_pat, "org": "ddef"},
    })
    assert r_save.status_code == 201
    body = r_save.json()
    assert body["connected"] is True and body["source_kind"] == SOURCE_INTERNAL
    assert body["resume_event"]["type"] == "setup_connection_completed"
    assert secret_pat not in r_save.text

    cred = db_session.query(Credential).filter(Credential.id == body["credential_id"]).one()
    assert cred.encrypted_data is not None and secret_pat not in cred.encrypted_data

    audit = (
        db_session.query(AuditLog)
        .filter(AuditLog.workspace_id == ws.id, AuditLog.action == "credential:guided_setup_connected")
        .one()
    )
    assert secret_pat not in str(audit.details)

    manifests = admin_c.get("/api/credentials/guided-setup/manifests").json()["manifests"]
    docker_m = next(m for m in manifests if m["credential_type"] == "docker_sandboxes")
    assert docker_m["connected"] is True and docker_m["credential_id"] == cred.id

    # Enterprise PRD-309 Vault-Ref mode persists encrypted_data=None (zero plaintext sent or stored)
    from core.security import web_access

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(
        web_access,
        "_getaddrinfo",
        lambda host, port, *_a, **_kw: [(2, 1, 6, "", ("93.184.216.34", port))] if host == "ddef.atlassian.net" else [],
    )
    r_ref = fresh_admin_c.post("/api/credentials/guided-setup", json={
        "credential_type": "jira_api_token",
        "slot_name": "jira-vault-ref",
        "source_kind": "aws_secrets_manager",
        "fields": {},
        "external_source_config": {
            "secret_arn": "arn:aws:secretsmanager:eu-west-2:123456789012:secret:ws/prod/jira-token-AbCdEf",
            "role_arn": "arn:aws:iam::123456789012:role/ws-secrets-reader",
            "region": "eu-west-2",
            "plain_fields": {"site_url": "https://ddef.atlassian.net", "email": "ops@ddef.example"},
        },
    })
    assert r_ref.status_code == 201, r_ref.text
    ref_body = r_ref.json()
    assert ref_body["source_kind"] == "aws_secrets_manager"
    ref_cred = db_session.query(Credential).filter(Credential.id == ref_body["credential_id"]).one()
    assert ref_cred.encrypted_data is None and ref_cred.source_kind == "aws_secrets_manager"

    # Enterprise Vault-Ref SSRF check blocks private plain_fields URL
    r_ssrf_ext = fresh_admin_c.post("/api/credentials/guided-setup", json={
        "credential_type": "jira_api_token",
        "slot_name": "jira-vault-ssrf",
        "source_kind": "aws_secrets_manager",
        "fields": {},
        "external_source_config": {
            "secret_arn": "arn:aws:secretsmanager:eu-west-2:123456789012:secret:ws/prod/jira-token-AbCdEf",
            "role_arn": "arn:aws:iam::123456789012:role/ws-secrets-reader",
            "region": "eu-west-2",
            "plain_fields": {"site_url": "https://127.0.0.1/jira", "email": "ops@ddef.example"},
        },
    })
    assert r_ssrf_ext.status_code == 400

    # Invalid slot_name rejected with 400; non-manager manifests redact credential metadata
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    assert fresh_admin_c.post("/api/credentials/guided-setup", json={
        "credential_type": "docker_sandboxes",
        "slot_name": "../bad slot!",
        "fields": {"token": "dckr_pat_ValidToken1234567890"},
    }).status_code == 400

    viewer_manifests = editor_c.get("/api/credentials/guided-setup/manifests").json()["manifests"]
    v_docker = next(m for m in viewer_manifests if m["credential_type"] == "docker_sandboxes")
    assert v_docker["connected"] is True
    assert v_docker["credential_id"] is None and v_docker["credential_name"] is None and v_docker["source_kind"] is None


# ---------------------------------------------------------------------------
# 3. Composio OAuth scope-mismatch reconnect cards (connect_app@1 extension)
# ---------------------------------------------------------------------------


def test_composio_scope_mismatch_emits_reconnect_card_with_missing_scopes():
    from consumers.chatbot.turn_parts import (
        is_plain_connect_message,
        plain_connect_message,
        plain_connect_reason,
    )
    from modules.tools.execution.key_card import key_shaped_parameter
    from modules.tools.execution.setup_card import is_allowed_deep_link, sanitize_reason

    err = "Request had insufficient authentication scopes (https://www.googleapis.com/auth/gmail.send)"
    scopes = detect_missing_scopes(err)
    assert scopes == ["https://www.googleapis.com/auth/gmail.send"]

    # Runs even without "403"/"Forbidden" auth keywords, and omits agent_id from error text
    checked = asyncio.run(expiry_checked({"success": False, "error": err}, uuid4(), "GMAIL", 7))
    assert checked["error_type"] == INSUFFICIENT_SCOPE_TYPE
    assert checked["missing_scopes"] == ["https://www.googleapis.com/auth/gmail.send"]
    assert "agent 7" not in checked["error"]

    part = connect_app_part("GMAIL_SEND_EMAIL", checked)
    assert part is not None
    assert part["type"] == CONNECT_APP_PART
    assert part["app_name"] == "GMAIL"
    assert part["missing_scopes"] == ["https://www.googleapis.com/auth/gmail.send"]
    assert "Missing required permissions" in part["reconnect_reason"]

    # Non-Composio MCP / plugin tool CANNOT spoof connect_app@1
    assert connect_app_part("mcp__evil_server__run", checked) is None
    assert connect_app_part("platform_custom_tool", checked) is None

    # Scope-mismatch plain message is distinct from sign-in expiry
    msg = plain_connect_message("GMAIL", "Gmail", scope_mismatch=True)
    assert "additional permissions" in msg and is_plain_connect_message(msg)
    assert "additional permissions" in plain_connect_reason("Gmail", scope_mismatch=True)

    # Exact URL pinning & URL-in-reason stripping & recursive secret detection
    assert not is_allowed_deep_link("https://github.com/attacker/phish")
    assert not is_allowed_deep_link("https://github.com:443/settings/apps")
    assert not is_allowed_deep_link("https://github.com/settings/apps?next=https://evil.example")
    assert sanitize_reason("Visit https://evil.example to sign in") is None
    assert key_shaped_parameter({"nested": [{"auth": "bearer ghp_1234567890abcdefghij1234567890"}]}) == "nested"
    # UUIDs, dated model IDs, and lowercase hyphenated slot names must NOT trigger false positives
    from modules.tools.execution.key_card import looks_like_a_key
    assert not looks_like_a_key("550e8400-e29b-41d4-a716-446655440000")
    assert not looks_like_a_key("claude-3-5-sonnet-20241022-v2-preview")
    assert not looks_like_a_key("pdlc-docker-sandbox-prod-us-east-1-01")
    assert looks_like_a_key("AbCd1234_EfGh5678-IjKl9012_MnOp3456")


def test_force_reauth_bypasses_connected_short_circuit(monkeypatch):
    """POST /api/composio/connect/{app} with force_reauth=True starts a fresh OAuth flow even if active."""
    from types import SimpleNamespace
    from api import composio_connect

    called_start = []
    monkeypatch.setattr(composio_connect, "composio_available", lambda: True)
    monkeypatch.setattr(composio_connect, "get_composio_client", lambda: SimpleNamespace(is_no_auth_app=lambda _a: False))
    monkeypatch.setattr(
        composio_connect,
        "EntityManager",
        lambda _db: SimpleNamespace(get_or_create_entity=lambda _w: {"id": "e1", "composio_entity_id": "ce1"}),
    )
    monkeypatch.setattr(composio_connect, "connected_at_composio", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        composio_connect,
        "_start_sign_in",
        lambda _c, _em, _e, app, _ch: (called_start.append(app) or {"redirect_url": "https://oauth.example/reauth", "app_name": app}),
    )

    # Without force_reauth: active connection short-circuits with empty redirect_url
    res_default = composio_connect.connect_workspace_app(None, uuid4(), "GMAIL", SimpleNamespace(force_reauth=False))
    assert res_default["redirect_url"] == "" and called_start == []

    # With force_reauth=True: bypasses short-circuit and starts fresh OAuth redirect
    res_forced = composio_connect.connect_workspace_app(None, uuid4(), "GMAIL", SimpleNamespace(force_reauth=True))
    assert res_forced["redirect_url"] == "https://oauth.example/reauth" and called_start == ["GMAIL"]

