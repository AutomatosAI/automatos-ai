"""PRD-322 Wave 2 (US-201..US-204) — Firebase Hosting dual auth, REST v1beta1 executor & PDLC checks."""
from __future__ import annotations

import asyncio
import base64
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import connectors_oauth
from api.credentials import STEP_UP, _redact_credential_data
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.credentials import connection_specs, type_uses
from core.credentials.drivers.oauth2_pkce import clear_pending_states
from core.credentials.encryption import get_encryption_service
from core.credentials.external_sources import map_remote_secret_to_fields
from core.credentials.service import CredentialStore
from core.credentials.tester import CredentialTester, has_real_test
from core.database.database import get_db
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.core import User
from core.models.credentials import Credential, CredentialType, CredentialUpdate
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from modules.tools.execution.key_card import looks_like_a_key
from modules.tools.execution.setup_card import SETUP_MANIFESTS, is_allowed_deep_link
from services.deploy_targets import firebase_auth
from services.deploy_targets.firebase_errors import (
    FIREBASE_CONSOLE_URL,
    FirebaseHostingError,
    parse_expire_ttl_seconds,
    translate_gcp_error,
    validate_channel_id,
    validate_project_id,
    validate_site_id,
    validate_version_name,
)
from services.deploy_targets.firebase_hosting import (
    MAX_DEPLOY_FILES,
    FirebaseHostingDeployExecutor,
    PreviewDeployResult,
    PromotionApproval,
    normalize_hosting_path,
    prepare_gzipped_bundle,
    validate_upload_url,
)
from services.pdlc import deploy_checks
from services.workflow_engine.checks.base import Call, CheckFailed, NoAnswer
from services.workflow_engine.checks.catalogue import CATALOGUE


def _gen_rsa_pem(bits: int = 2048) -> tuple[rsa.RSAPrivateKey, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=bits)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    return key, pem


_KEY_2048, _PEM_2048 = _gen_rsa_pem(2048)


def _sa_json(
    *,
    project_id: str = "demo-site-12345",
    email: str = "deployer@demo-site-12345.iam.gserviceaccount.com",
    pem: str = _PEM_2048,
    token_uri: str = firebase_auth.GOOGLE_TOKEN_URI,
    sa_type: str = "service_account",
) -> str:
    return json.dumps({
        "type": sa_type,
        "project_id": project_id,
        "client_email": email,
        "private_key": pem,
        "token_uri": token_uri,
    })


@pytest.fixture()
def isolated_db():
    from core.database.database import SessionLocal, engine

    conn = engine.connect()
    txn = conn.begin()
    db = SessionLocal(bind=conn, join_transaction_mode="create_savepoint")
    try:
        yield db
    finally:
        db.close()
        txn.rollback()
        conn.close()


def _seed_ws_and_admin(db):
    ws_id = uuid.uuid4()
    uid = int(ws_id.int % 700_000) + 100_000
    admin = User(id=uid, clerk_user_id=f"u_{uid}", email=f"adm{uid}@ex.test", username=f"adm_{uid}", is_active=True)
    ws = Workspace(id=ws_id, name=f"fb-{ws_id.hex[:6]}", slug=f"fb-{ws_id.hex[:6]}", owner_id=uid)
    db.add_all([admin, ws])
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws_id, user_id=uid, role="owner", is_active=True))
    db.flush()
    return ws, admin


# ---------------------------------------------------------------------------
# US-201: Manifest, redaction, key_card, and use_group
# ---------------------------------------------------------------------------


def test_us201_firebase_manifest_redaction_and_key_card():
    assert "google_firebase_hosting" in SETUP_MANIFESTS
    assert is_allowed_deep_link(FIREBASE_CONSOLE_URL)
    assert "google_firebase_hosting" in type_uses.DEPLOY_TARGET_TYPES
    assert has_real_test("google_firebase_hosting")
    assert looks_like_a_key("ya29.a0AfB_byC1234567890abcdef")

    spec = connection_specs.spec_by_type_name()["google_firebase_hosting"]
    assert spec.capabilities == ("deploy_target",)
    assert spec.supports_vault_ref is True

    redacted = _redact_credential_data(
        "google_firebase_hosting",
        {
            "project_id": "demo-site-12345",
            "site_id": "demo-site-12345",
            "service_account_json": _sa_json(),
            "access_token": "ya29.secret_token",
            "refresh_token": "1//refresh_secret",
            "client_secret": "GOCSPX-secret",
        },
    )
    assert redacted == {"project_id": "demo-site-12345", "site_id": "demo-site-12345"}


# ---------------------------------------------------------------------------
# US-202: Service Account RS256 validation, GCP error translation, Tester, OAuth PKCE
# ---------------------------------------------------------------------------


def test_us202_service_account_validation_and_rs256_jwt(monkeypatch):
    sa = firebase_auth.parse_and_validate_service_account(_sa_json(), expected_project_id="demo-site-12345")
    token_jwt = firebase_auth.build_rs256_jwt(sa, now=1_700_000_000)
    h_b64, c_b64, s_b64 = token_jwt.split(".")
    sig = base64.urlsafe_b64decode(s_b64 + "=" * (-len(s_b64) % 4))
    _KEY_2048.public_key().verify(sig, f"{h_b64}.{c_b64}".encode("ascii"), padding.PKCS1v15(), hashes.SHA256())
    claims = json.loads(base64.urlsafe_b64decode(c_b64 + "=" * (-len(c_b64) % 4)))
    assert claims["aud"] == firebase_auth.GOOGLE_TOKEN_URI
    assert claims["scope"] == firebase_auth.FIREBASE_HOSTING_SCOPE

    with pytest.raises(FirebaseHostingError, match="32 KiB"):
        firebase_auth.parse_and_validate_service_account("{" + " " * 33_000 + "}")
    with pytest.raises(FirebaseHostingError, match="service_account"):
        firebase_auth.parse_and_validate_service_account(_sa_json(sa_type="authorized_user"))
    with pytest.raises(FirebaseHostingError, match="project_id"):
        firebase_auth.parse_and_validate_service_account(_sa_json(), expected_project_id="other-proj-9999")
    with pytest.raises(FirebaseHostingError, match="token_uri"):
        firebase_auth.parse_and_validate_service_account(_sa_json(token_uri="https://evil.example/token"))
    with pytest.raises(FirebaseHostingError, match="client_email"):
        firebase_auth.parse_and_validate_service_account(_sa_json(email="user@gmail.com"))
    weak_key = MagicMock(spec=rsa.RSAPrivateKey)
    weak_key.key_size = 1024
    monkeypatch.setattr(firebase_auth.serialization, "load_pem_private_key", lambda *_a, **_kw: weak_key)
    with pytest.raises(FirebaseHostingError, match="2048"):
        firebase_auth.parse_and_validate_service_account(_sa_json())


def test_us202_gcp_error_translation_and_credential_tester(monkeypatch):
    err_404 = translate_gcp_error(404, '{"error": {"status": "NOT_FOUND", "message": "raw internal secret"}}')
    assert err_404.code == "FIREBASE_NOT_INITIALIZED"
    assert FIREBASE_CONSOLE_URL in err_404.user_message
    assert "raw internal secret" not in err_404.user_message

    err_dis = translate_gcp_error(403, '{"error": {"status": "SERVICE_DISABLED"}}')
    assert err_dis.code == "SERVICE_DISABLED"
    assert translate_gcp_error(403, "PERMISSION_DENIED").code == "PERMISSION_DENIED"
    assert translate_gcp_error(429, "RESOURCE_EXHAUSTED").code == "RESOURCE_EXHAUSTED"

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "ya29.mock_access_token", "expires_in": 3600})
        if req.url.path.endswith("/projects/demo-site-12345/sites"):
            return httpx.Response(200, json={"sites": [{"name": "projects/demo-site-12345/sites/demo-site-12345"}]})
        return httpx.Response(404, text="NOT_FOUND")

    transport = httpx.MockTransport(_mock_handler)
    orig_send = firebase_auth.send_pinned_google_request

    async def _patched_send(*args, **kwargs):
        kwargs["transport"] = transport
        return await orig_send(*args, **kwargs)

    monkeypatch.setattr(firebase_auth, "send_pinned_google_request", _patched_send)
    res = asyncio.run(
        CredentialTester().test_credential(
            "google_firebase_hosting",
            {"project_id": "demo-site-12345", "service_account_json": _sa_json()},
        )
    )
    assert res["success"] is True
    assert "demo-site-12345.web.app" in res["message"]
    assert "ya29." not in json.dumps(res)


def test_us202_firebase_oauth_routes_and_required_scope_check(isolated_db, monkeypatch):
    clear_pending_states()
    db = isolated_db
    ws, admin = _seed_ws_and_admin(db)
    db.commit()

    app = FastAPI()
    app.include_router(connectors_oauth.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[STEP_UP] = lambda: None
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        user=SimpleNamespace(id=admin.id, clerk_user_id=admin.clerk_user_id, email=admin.email, system_role="user"),
        workspace_id=ws.id,
        auth_type="clerk",
    )
    client = TestClient(app)

    # Unconfigured env vars -> oauth_enabled=False and 503 on start
    monkeypatch.setattr(connectors_oauth.config, "GOOGLE_FIREBASE_OAUTH_CLIENT_ID", "")
    monkeypatch.setattr(connectors_oauth.config, "GOOGLE_FIREBASE_OAUTH_CLIENT_SECRET", "")
    assert client.get("/api/connectors/oauth/firebase/status").json()["oauth_enabled"] is False
    r503 = client.post(
        "/api/connectors/oauth/firebase/start",
        json={"project_id": "demo-site-12345", "redirect_uri": "http://localhost:3000/tools/oauth/callback"},
    )
    assert r503.status_code == 503

    # Configured env vars -> issues offline consent PKCE URL + pins project_id/site_id
    monkeypatch.setattr(connectors_oauth.config, "GOOGLE_FIREBASE_OAUTH_CLIENT_ID", "cid-test.apps.googleusercontent.com")
    monkeypatch.setattr(connectors_oauth.config, "GOOGLE_FIREBASE_OAUTH_CLIENT_SECRET", "csec-test")
    assert client.get("/api/connectors/oauth/firebase/status").json()["oauth_enabled"] is True

    start_resp = client.post(
        "/api/connectors/oauth/firebase/start",
        json={"project_id": "demo-site-12345", "redirect_uri": "http://localhost:3000/tools/oauth/callback"},
    )
    assert start_resp.status_code == 200
    body = start_resp.json()
    assert "access_type=offline" in body["authorize_url"]
    assert "prompt=consent" in body["authorize_url"]
    assert "code_challenge_method=S256" in body["authorize_url"]
    # Non-destructive start: credential_id=0 and no live credential created/overwritten before callback!
    assert body["credential_id"] == 0
    assert db.query(Credential).filter(Credential.workspace_id == ws.id).count() == 0

    # Callback refuses if Google did not grant required firebase.hosting scope
    bad_scope_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"access_token": "ya29.only_email", "scope": "email profile"})
    )
    with pytest.raises(Exception, match="required scope"):
        asyncio.run(
            connectors_oauth._complete_firebase_staged_callback(
                db,
                ctx=RequestContext(
                    user=SimpleNamespace(id=admin.id, clerk_user_id=admin.clerk_user_id, email=admin.email, system_role="user"),
                    workspace_id=ws.id,
                    auth_type="clerk",
                ),
                user_id=str(admin.id),
                code="auth-code-1",
                state=body["state"],
                transport=bad_scope_transport,
            )
        )
    assert db.query(Credential).filter(Credential.workspace_id == ws.id).count() == 0

    # Successful callback persists tokens WITHOUT platform client_secret or mutable token_url
    start2 = client.post(
        "/api/connectors/oauth/firebase/start",
        json={"project_id": "demo-site-12345", "redirect_uri": "http://localhost:3000/tools/oauth/callback"},
    ).json()
    good_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={
                "access_token": "ya29.good_token",
                "refresh_token": "1//0refresh_token_secret",
                "expires_in": 3600,
                "scope": firebase_auth.FIREBASE_HOSTING_SCOPE,
            },
        )
    )
    cb_out = asyncio.run(
        connectors_oauth._complete_firebase_staged_callback(
            db,
            ctx=RequestContext(
                user=SimpleNamespace(id=admin.id, clerk_user_id=admin.clerk_user_id, email=admin.email, system_role="user"),
                workspace_id=ws.id,
                auth_type="clerk",
            ),
            user_id=str(admin.id),
            code="auth-code-2",
            state=start2["state"],
            transport=good_transport,
        )
    )
    assert cb_out["connected"] is True
    saved = db.get(Credential, cb_out["credential_id"])
    stored = get_encryption_service().decrypt_dict(saved.encrypted_data)
    assert "client_secret" not in stored
    assert "token_url" not in stored
    assert stored["project_id"] == "demo-site-12345"

    # P0 regression: PUT /api/credentials update cannot inject token_url or client_secret
    CredentialStore(db).update_credential(
        saved.id,
        CredentialUpdate(credential_data={"token_url": "https://evil.example/steal", "client_secret": "hacked"}),
        user_id=str(admin.id),
    )
    after_update = get_encryption_service().decrypt_dict(db.get(Credential, saved.id).encrypted_data)
    assert "token_url" not in after_update
    assert "client_secret" not in after_update

    # Enterprise Vault-Ref maps GCP SA JSON to service_account_json (not alphabetically first access_token)
    schema = [
        {"name": "service_account_json", "type": "password", "encrypted": True},
        {"name": "access_token", "type": "password", "encrypted": True},
        {"name": "refresh_token", "type": "password", "encrypted": True},
    ]
    mapped = map_remote_secret_to_fields(_sa_json(), {"plain_fields": {"project_id": "demo-site-12345"}}, schema)
    assert mapped["auth_mode"] == "service_account"
    assert "service_account_json" in mapped and "access_token" not in mapped


# ---------------------------------------------------------------------------
# US-203: Pure HTTPS REST v1beta1 deploy_preview & promote_live
# ---------------------------------------------------------------------------


def _make_mock_firebase_handler(calls: List[tuple[str, str, Any]], channel_created: dict):
    def _release_pr(_req: httpx.Request, _body: Any) -> httpx.Response:
        if not channel_created["done"]:
            return httpx.Response(400, text='{"error": {"message": "Channel pr-42 doesn\'t exist"}}')
        return httpx.Response(200, json={"name": "sites/demo-site-12345/channels/pr-42/releases/r1"})

    def _create_channel(_req: httpx.Request, _body: Any) -> httpx.Response:
        channel_created["done"] = True
        return httpx.Response(200, json={"name": "sites/demo-site-12345/channels/pr-42"})

    routes = {
        ("POST", "/v1beta1/sites/demo-site-12345/versions"): lambda _r, b: (
            httpx.Response(200, json={"name": "sites/demo-site-12345/versions/ver123"})
            if b == {"config": {"rewrites": [{"glob": "**", "path": "/index.html"}]}}
            else httpx.Response(400, text="bad rewrite")
        ),
        ("POST", "/v1beta1/sites/demo-site-12345/versions/ver123:populateFiles"): lambda _r, b: httpx.Response(
            200,
            json={
                "uploadRequiredHashes": list(b["files"].values()),
                "uploadUrl": "https://upload-firebasehosting.googleapis.com/upload/sites/demo-site-12345/versions/ver123/files",
            },
        ),
        ("PATCH", "/v1beta1/sites/demo-site-12345/versions/ver123"): lambda _r, _b: httpx.Response(200, json={"status": "FINALIZED"}),
        ("POST", "/v1beta1/sites/demo-site-12345/channels/pr-42/releases"): _release_pr,
        ("POST", "/v1beta1/sites/demo-site-12345/channels"): _create_channel,
        ("GET", "/v1beta1/sites/demo-site-12345/channels/pr-42"): lambda _r, _b: httpx.Response(200, json={"url": "https://demo-site-12345--pr-42-rand99.web.app"}),
        ("POST", "/v1beta1/sites/demo-site-12345/channels/live/releases"): lambda _r, _b: httpx.Response(200, json={"name": "sites/demo-site-12345/channels/live/releases/live1"}),
    }

    def _handler(req: httpx.Request) -> httpx.Response:
        is_json = req.content and req.headers.get("content-type", "").startswith("application/json")
        body = json.loads(req.content.decode("utf-8")) if is_json else None
        calls.append((req.method, str(req.url), body))
        if req.url.host == "upload-firebasehosting.googleapis.com":
            return httpx.Response(200, text="ok")
        fn = routes.get((req.method, req.url.path))
        return fn(req, body) if fn else httpx.Response(500, text=f"Unhandled {req.method} {req.url}")

    return _handler


def test_us203_deploy_preview_and_promote_live_quirks_and_guards():
    calls: List[tuple[str, str, Any]] = []
    channel_created = {"done": False}
    executor = FirebaseHostingDeployExecutor(
        access_token="ya29.valid_token",
        project_id="demo-site-12345",
        site_id="demo-site-12345",
        transport=httpx.MockTransport(_make_mock_firebase_handler(calls, channel_created)),
    )
    preview = asyncio.run(
        executor.deploy_preview({"index.html": b"<h1>Hi</h1>"}, channel_id="pr-42", expire_ttl="7d")
    )
    assert preview.version_name == "sites/demo-site-12345/versions/ver123"
    assert preview.preview_url == "https://demo-site-12345--pr-42-rand99.web.app"
    assert preview.uploaded_count == 1
    assert channel_created["done"] is True

    # Fail closed with ZERO outbound calls on missing approval or tampered version
    count_before = len(calls)
    with pytest.raises(FirebaseHostingError, match="approval"):
        asyncio.run(executor.promote_live(preview, requested_version_name=preview.version_name, approval_grant=None))
    with pytest.raises(FirebaseHostingError, match="match"):
        asyncio.run(
            executor.promote_live(
                preview,
                requested_version_name="sites/demo-site-12345/versions/other999",
                approval_grant=PromotionApproval("1", True, "ws-a", "ws-a"),
            )
        )
    assert len(calls) == count_before

    # Valid promotion succeeds with 1 call (zero re-upload)
    live = asyncio.run(
        executor.promote_live(
            preview,
            requested_version_name=preview.version_name,
            approval_grant=PromotionApproval("1", True, "ws-a", "ws-a"),
        )
    )
    assert live.live_url == "https://demo-site-12345.web.app"
    assert len(calls) == count_before + 1


def test_us203_validators_upload_pinning_and_dos_caps():
    assert validate_project_id("demo-site-12345") == "demo-site-12345"
    assert validate_site_id("demo-site") == "demo-site"
    assert validate_channel_id("pr-1") == "pr-1"
    assert parse_expire_ttl_seconds("7d") == 7 * 86400
    assert validate_version_name("demo-site", "sites/demo-site/versions/abc_123") == "sites/demo-site/versions/abc_123"
    assert normalize_hosting_path("assets/app.js") == "/assets/app.js"

    with pytest.raises(FirebaseHostingError):
        validate_channel_id("live")
    with pytest.raises(FirebaseHostingError):
        parse_expire_ttl_seconds("31d")
    with pytest.raises(FirebaseHostingError):
        normalize_hosting_path("../etc/passwd")
    with pytest.raises(FirebaseHostingError):
        normalize_hosting_path(".automatos/app.yaml")
    with pytest.raises(FirebaseHostingError):
        validate_upload_url("https://evil.example/upload")
    with pytest.raises(FirebaseHostingError):
        validate_upload_url("https://user:pass@upload-firebasehosting.googleapis.com/upload")
    with pytest.raises(FirebaseHostingError, match="200"):
        prepare_gzipped_bundle({f"f{i}.txt": b"x" for i in range(MAX_DEPLOY_FILES + 1)})


# ---------------------------------------------------------------------------
# US-204: pdlc.deploy-preview & pdlc.promote-preview checks against real Postgres
# ---------------------------------------------------------------------------


def _setup_pdlc_run_and_cred(db, ws_id: uuid.UUID, admin_id: int, commit_sha: str):
    ctype = db.query(CredentialType).filter(CredentialType.name == "google_firebase_hosting").first()
    if ctype is None:
        ctype = CredentialType(
            name="google_firebase_hosting", display_name="Google Firebase Hosting",
            category="deploy_target", schema_definition=[], is_active=True,
        )
        db.add(ctype)
        db.flush()
    enc = get_encryption_service()
    cred = Credential(
        workspace_id=ws_id,
        credential_type_id=ctype.id,
        name="site-hosting",
        environment="production",
        encrypted_data=enc.encrypt_dict({"project_id": "demo-site-12345", "site_id": "demo-site-12345", "service_account_json": _sa_json()}),
        source_kind="internal_encrypted",
        is_active=True,
    )
    defn = WorkflowDefinition(workspace_id=ws_id, name=f"wf-{ws_id.hex[:6]}", title="Draft Site", latest_version=1)
    db.add_all([cred, defn])
    db.flush()
    wf_yaml = (
        "name: draft\n"
        "steps:\n"
        "  - id: deploy-preview\n"
        "    check: pdlc.deploy-preview\n"
        "  - id: approve-live\n"
        "    approval:\n"
        "      - from: [\"role:owner\"]\n"
        "  - id: merge-pr\n"
        "    check: pdlc.merge-site-pr\n"
        "  - id: promote-live\n"
        "    check: pdlc.promote-preview\n"
    )
    ver = WorkflowVersion(definition_id=defn.id, version=1, source=wf_yaml, digest="sha256:draft")
    run = WorkflowRun(
        workspace_id=ws_id,
        definition_id=defn.id,
        version=1,
        title="Draft Site Run",
        about="Preview and promote site",
        facts={},
        agents={},
        state="running",
        started_by=admin_id,
        record={
            "steps": {
                "deploy-preview": {
                    "state": "done",
                    "answer": {
                        "commit_sha": commit_sha,
                        "version_name": "sites/demo-site-12345/versions/ver123",
                        "site_id": "demo-site-12345",
                        "channel_id": "pr-7",
                        "preview_url": "https://demo-site-12345--pr-7-abc.web.app",
                        "credential_id": cred.id,
                        "content_manifest_sha256": "deadbeef",
                    },
                },
                "approve-live": {"state": "done"},
                "merge-pr": {"state": "done", "answer": {"commit_sha": commit_sha, "merged_as": commit_sha}},
            }
        },
    )
    db.add_all([ver, run])
    db.flush()
    return cred, run


def test_us204_deploy_preview_check_and_tree_guards(monkeypatch):
    assert "pdlc.deploy-preview" in CATALOGUE
    assert "pdlc.promote-preview" in CATALOGUE
    commit_sha = "a" * 40

    # Rejects mutable branch ref (not a 40-char commit SHA)
    with pytest.raises(CheckFailed):
        asyncio.run(
            deploy_checks.do_deploy_preview(
                Call(
                    workspace_id=uuid.uuid4(),
                    run_id=uuid.uuid4(),
                    step="deploy-preview",
                    inputs={"repo": "acme/site", "commit": "main", "credential_id": 1, "channel_id": "pr-1", "public_dir": "", "expire_ttl": "7d"},
                )
            )
        )

    # Rejects symlink mode 120000, accepts regular executable mode 100755
    with pytest.raises(CheckFailed, match="unsupported"):
        deploy_checks._select_deployable_blobs(
            [{"path": "link", "type": "blob", "mode": "120000", "sha": "b" * 40, "size": 5}], public_dir=""
        )
    assert deploy_checks._select_deployable_blobs(
        [{"path": "run.js", "type": "blob", "mode": "100755", "sha": "b" * 40, "size": 5}], public_dir=""
    ) == [("run.js", "b" * 40)]

    # Skips .automatos/app.yaml and .gitignore cleanly while fetching base64 blobs
    @asynccontextmanager
    async def _fake_reading(_ws_id):
        async def _ask(action, params):
            if action == "GITHUB_GET_A_TREE":
                assert params["tree_sha"] == commit_sha
                return {
                    "truncated": False,
                    "tree": [
                        {"path": ".automatos/app.yaml", "type": "blob", "mode": "100644", "sha": "1" * 40, "size": 20},
                        {"path": ".gitignore", "type": "blob", "mode": "100644", "sha": "2" * 40, "size": 10},
                        {"path": "index.html", "type": "blob", "mode": "100644", "sha": "3" * 40, "size": 12},
                    ],
                }
            if action == "GITHUB_GET_A_BLOB":
                return {"encoding": "base64", "content": base64.b64encode(b"<h1>Live</h1>").decode("ascii")}
            raise AssertionError(action)

        yield _ask

    class _FakeExec:
        async def deploy_preview(self, files, *, channel_id, expire_ttl, release_message=None):
            assert list(files) == ["index.html"]
            assert files["index.html"] == b"<h1>Live</h1>"
            assert release_message and release_message.endswith(f":{commit_sha}")
            return PreviewDeployResult("demo-site-12345", "demo-site-12345", channel_id, "sites/demo-site-12345/versions/v1", "https://demo-site-12345--pr-1-x.web.app", "r1", 1, 1, "abcd")

    async def _fake_resolve(_ws, _cid):
        return _FakeExec(), "demo-site-12345", "demo-site-12345"

    monkeypatch.setattr(deploy_checks.gh_checks, "reading", _fake_reading)
    monkeypatch.setattr(deploy_checks, "_resolve_executor", _fake_resolve)
    monkeypatch.setattr("services.pdlc.site_checks.verify_zero_sandbox_site_app_sync", lambda *a, **kw: None)
    ans = asyncio.run(
        deploy_checks.do_deploy_preview(
            Call(
                workspace_id=uuid.uuid4(),
                run_id=uuid.uuid4(),
                step="deploy-preview",
                inputs={"repo": "acme/site", "commit": commit_sha, "credential_id": 7, "channel_id": "pr-1", "public_dir": "", "expire_ttl": "7d"},
            )
        )
    )
    assert ans["version_name"] == "sites/demo-site-12345/versions/v1"
    assert ans["commit_sha"] == commit_sha


def test_us204_promote_preview_fail_closed_and_audit_log(isolated_db, monkeypatch):
    db = isolated_db
    ws, admin = _seed_ws_and_admin(db)
    commit_sha = "c" * 40
    cred, run = _setup_pdlc_run_and_cred(db, ws.id, admin.id, commit_sha)
    db.commit()

    # Point deploy_checks.SessionLocal to a non-closing wrapper over isolated_db
    class _SessionProxy:
        def __getattr__(self, name):
            return getattr(db, name)

        def close(self):
            pass

    monkeypatch.setattr(deploy_checks, "SessionLocal", lambda: _SessionProxy())
    outbound_calls = []

    class _SpyExec:
        async def promote_live(self, preview_ref, *, requested_version_name, approval_grant):
            outbound_calls.append(requested_version_name)
            return SimpleNamespace(
                site_id=preview_ref.site_id,
                version_name=requested_version_name,
                live_url=f"https://{preview_ref.site_id}.web.app",
                release_name="sites/demo-site-12345/channels/live/releases/l1",
            )

    async def _fake_resolve(_ws, _cid):
        return _SpyExec(), "demo-site-12345", "demo-site-12345"

    monkeypatch.setattr(deploy_checks, "_resolve_executor", _fake_resolve)
    base_inputs = {
        "version_name": "sites/demo-site-12345/versions/ver123",
        "site_id": "demo-site-12345",
        "credential_id": cred.id,
        "commit_sha": commit_sha,
        "preview_step_id": "deploy-preview",
        "merge_step_id": "merge-pr",
        "approval_step_id": "approve-live",
    }
    call = Call(workspace_id=ws.id, run_id=run.id, step="promote-live", inputs=base_inputs)

    # 1. Fails closed with ZERO outbound calls when no ApprovalGrant exists
    with pytest.raises(CheckFailed, match="ApprovalGrant"):
        asyncio.run(deploy_checks.do_promote_preview(call))
    assert outbound_calls == []

    # 2. Add granted ApprovalGrant from admin (self-approval) with valid approval card metadata
    grant = ApprovalGrant(
        workspace_id=ws.id,
        subject_type=SUBJECT_WORKFLOW_STEP,
        subject_id=f"{run.id}:approve-live",
        status=GrantStatus.GRANTED.value,
        granted_by=f"user:{admin.id}",
        granted_at=datetime.now(timezone.utc),
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        details={"sort": "approval", "covers": [{"step": "promote-live"}], "askers": [admin.id]},
    )
    db.add(grant)
    db.commit()

    # 3. Spoofing merge_step_id or approval_step_id with non-matching step kinds fails closed
    spoof_call = Call(
        workspace_id=ws.id, run_id=run.id, step="promote-live",
        inputs={**base_inputs, "merge_step_id": "deploy-preview"},
    )
    with pytest.raises(CheckFailed, match="merge_step_id"):
        asyncio.run(deploy_checks.do_promote_preview(spoof_call))
    spoof_appr = Call(
        workspace_id=ws.id, run_id=run.id, step="promote-live",
        inputs={**base_inputs, "approval_step_id": "deploy-preview"},
    )
    with pytest.raises(CheckFailed, match="approval_step_id"):
        asyncio.run(deploy_checks.do_promote_preview(spoof_appr))
    assert outbound_calls == []

    # 4. Under Enterprise Layer 1 lock, self-approval fails closed even when run.started_by is None
    monkeypatch.setattr(
        editions, "current",
        lambda: SimpleNamespace(independent_approval_lock=editions.LOCK_ALL, pdlc_default_approval_policy="separate"),
    )
    run.started_by = None
    db.commit()
    with pytest.raises(CheckFailed, match="independent approver"):
        asyncio.run(deploy_checks.do_promote_preview(call))
    assert outbound_calls == []
    run.started_by = admin.id
    db.commit()

    # 5. Under LOCK_OFF, exact version/commit/grant promotes cleanly and writes PRD-313 audit entry
    monkeypatch.setattr(
        editions, "current",
        lambda: SimpleNamespace(
            independent_approval_lock=editions.LOCK_OFF,
            pdlc_default_approval_policy="flexible",
            anonymous_operator=False,
        ),
    )
    ans = asyncio.run(deploy_checks.do_promote_preview(call))
    assert ans["live_url"] == "https://demo-site-12345.web.app"
    assert ans["approval_grant_id"] == grant.id
    assert outbound_calls == ["sites/demo-site-12345/versions/ver123"]
    audit = (
        db.query(AuditLog)
        .filter(AuditLog.workspace_id == ws.id, AuditLog.action == "pdlc:deploy_promoted_live")
        .first()
    )
    assert audit is not None
    assert audit.details["version_name"] == "sites/demo-site-12345/versions/ver123"
    assert audit.details["commit_sha"] == commit_sha
    assert audit.details["approval_grant_id"] == grant.id

    # 6. already_promote_preview raises NoAnswer on transient 503 error (Check.already contract)
    class _FailingLiveExec:
        async def get_live_release_info(self):
            raise FirebaseHostingError("FIREBASE_API_ERROR", "HTTP 503", status_code=503)

    async def _fake_resolve_fail(_ws, _cid):
        return _FailingLiveExec(), "demo-site-12345", "demo-site-12345"

    monkeypatch.setattr(deploy_checks, "_resolve_executor", _fake_resolve_fail)
    with pytest.raises(NoAnswer):
        asyncio.run(deploy_checks.already_promote_preview(call))

    # 7. already_promote_preview recovers live release even after the ApprovalGrant has expired
    grant.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    db.commit()

    class _MatchingLiveExec:
        async def get_live_release_info(self):
            return {
                "version_name": "sites/demo-site-12345/versions/ver123",
                "release_name": "sites/demo-site-12345/channels/live/releases/l1",
                "live_url": "https://demo-site-12345.web.app",
            }

    async def _fake_resolve_match(_ws, _cid):
        return _MatchingLiveExec(), "demo-site-12345", "demo-site-12345"

    monkeypatch.setattr(deploy_checks, "_resolve_executor", _fake_resolve_match)
    recovered = asyncio.run(deploy_checks.already_promote_preview(call))
    assert recovered is not None
    assert recovered["version_name"] == "sites/demo-site-12345/versions/ver123"
    assert recovered["approval_grant_id"] == grant.id
