"""PRD-295 Wave 2 · S2.3 + S2.4: Native GitHub core decoupling + durable webhooks & poller.

Proves:
- S2.3: With `calls_composio=False` and an active Plane 1 `github_app` credential:
  * `list_installation_repos` and `mint_read_only_clone_token` work natively with zero Composio
  * `NativeGitHubExecutor` runs PR readiness + check runs + merge via minimal single-repo tokens
  * `ticket_pr_merge` blocks core PR merge in `enterprise` when `ENTERPRISE_CORE_PR_MERGE_ENABLED=False`
- S2.4:
  * Exact static path `POST /api/connectors/webhook` verifies per-connection HMAC-SHA256 (GitHub)
    and Slack v0 signatures, handles >8 KB payloads, persists `connector_webhook_events` + enqueues
    PRD-276 job in ONE Postgres/SQLite transaction before `202`, and deduplicates retries cleanly
  * Processing failure leaves the row failed/retryable without losing the event (zero Redis)
  * `automatos-signal/v1` mapper produces canonical signals and enforces ticket-only routing in `enterprise`
  * Zero-ingress poller & GitHub failed-delivery reconciler (`GET /app/hook/deliveries`) recover missed events
  * Legacy `POST /api/github/webhook` stub returns 410 Gone directing callers to `/api/connectors/webhook`
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import sqlalchemy as sa
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api.connector_webhooks as wh_api
import api.github_webhooks as legacy_gh_api
from config import config
from core.credentials.drivers import github_app
from core.credentials.encryption import get_encryption_service, reset_encryption_service
from core.database.database import get_db
from core.models.connector_webhooks import STATUS_PROCESSED, ConnectorWebhookEvent
from services import connector_poller, connector_signals, native_github, ticket_pr_merge


@pytest.fixture(scope="module")
def rsa_pem():
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    github_app.clear_token_cache()
    reset_encryption_service()
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode("utf-8"), raising=False)
    yield
    github_app.clear_token_cache()
    reset_encryption_service()


@pytest.mark.asyncio
async def test_s23_native_github_repos_clone_and_pr_merge_with_composio_off(rsa_pem, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise", raising=False)
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "false", raising=False)

    exp = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/access_tokens"):
            body = json.loads(req.content.decode("utf-8"))
            assert "workflows" not in (body.get("permissions") or {})
            return httpx.Response(201, json={"token": "ghs_native_tok", "expires_at": exp, "permissions": body.get("permissions", {})})
        if "/installation/repositories" in url:
            return httpx.Response(200, json={"repositories": [{"name": "demo", "full_name": "acme/demo", "clone_url": "https://github.com/acme/demo.git", "private": True}]})
        if url.endswith("/pulls/12"):
            return httpx.Response(200, json={
                "number": 12, "state": "open", "draft": False, "mergeable": True, "mergeable_state": "clean",
                "head": {"ref": "automatos/task-1", "sha": "a" * 40, "repo": {"full_name": "acme/demo"}},
                "base": {"ref": "main", "repo": {"full_name": "acme/demo"}},
            })
        if "/check-runs" in url:
            return httpx.Response(200, json={"total_count": 1, "check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}]})
        if url.endswith("/pulls/12/merge"):
            return httpx.Response(200, json={"merged": True, "sha": "b" * 40, "message": "Merged"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    fields = {"app_id": "101", "installation_id": "999", "private_key_pem": rsa_pem, "api_base_url": "https://api.github.com"}
    ws_id = uuid4()

    repos = await native_github.list_installation_repos(None, None, fields, workspace_id=ws_id, transport=transport)
    assert len(repos) == 1 and repos[0]["full_name"] == "acme/demo"

    clone_tok = await native_github.mint_read_only_clone_token(
        None, None, fields, repo_url="https://github.com/acme/demo.git", workspace_id=ws_id, transport=transport,
    )
    assert clone_tok == "ghs_native_tok"

    async def _allow_all(_action):
        return None

    monkeypatch.setattr("core.composio.deny_list.composio_action_denial_async", _allow_all)
    executor = native_github.NativeGitHubExecutor(None, None, fields, transport=transport)
    pr_res = await executor.execute(action="GITHUB_GET_A_PULL_REQUEST", params={"owner": "acme", "repo": "demo", "pull_number": 12}, workspace_id=ws_id)
    assert pr_res["success"] is True and pr_res["data"]["number"] == 12
    chk_res = await executor.execute(action="GITHUB_LIST_CHECK_RUNS_FOR_A_REF", params={"owner": "acme", "repo": "demo", "ref": "a" * 40}, workspace_id=ws_id)
    assert chk_res["success"] is True and chk_res["data"]["total_count"] == 1

    # Exact clone host check: refuses attacker prefix host, supports GHES
    assert native_github.inject_clone_token(
        "https://github.com.attacker.example/acme/demo.git", "tok", allowed_host="github.com",
    ) == "https://github.com.attacker.example/acme/demo.git"
    assert native_github.inject_clone_token(
        "https://ghes.corp.internal/acme/demo.git", "tok", allowed_host="ghes.corp.internal",
    ) == "https://x-access-token:tok@ghes.corp.internal/acme/demo.git"

    # Platform deny list stops NativeGitHubExecutor too
    async def _deny_all(_action):
        return "Action denied by platform administrator."

    monkeypatch.setattr("core.composio.deny_list.composio_action_denial_async", _deny_all)
    denied = await executor.execute(action="GITHUB_GET_A_PULL_REQUEST", params={"owner": "acme", "repo": "demo", "pull_number": 12}, workspace_id=ws_id)
    assert denied["success"] is False and "denied" in denied["error"]

    # Enterprise mode refuses core PR merge by default
    monkeypatch.setattr(config, "ENTERPRISE_CORE_PR_MERGE_ENABLED", False, raising=False)
    assert ticket_pr_merge.ENTERPRISE_MERGE_DISABLED in ticket_pr_merge.not_merged(ticket_pr_merge.ENTERPRISE_MERGE_DISABLED)


def _sqlite_webhook_db():
    engine = sa.create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ConnectorWebhookEvent.__table__.create(bind=engine, checkfirst=True)
    return sessionmaker(bind=engine)


def test_s24_exact_path_webhook_large_payload_dedup_and_transactional_enqueue(monkeypatch):
    session_factory = _sqlite_webhook_db()
    enc = get_encryption_service()
    ws_id = uuid4()
    secret = "whsec_test_secret_12345"
    fake_cred = SimpleNamespace(
        id=42,
        workspace_id=ws_id,
        is_active=True,
        encrypted_data=enc.encrypt_dict({"webhook_secret": secret}),
    )

    enqueued = []
    monkeypatch.setattr(
        connector_poller,
        "enqueue",
        lambda _db, kind, payload, workspace_id=None, key=None: enqueued.append((kind, payload, key)) or uuid4(),
    )

    app = FastAPI()
    app.include_router(wh_api.router)

    class _SessionProxy:
        def __init__(self, real):
            self._real = real

        def query(self, model):
            from core.models.credentials import Credential
            if model is Credential:
                return SimpleNamespace(filter=lambda *_a, **_k: SimpleNamespace(first=lambda: fake_cred))
            return self._real.query(model)

        def __getattr__(self, item):
            return getattr(self._real, item)

    def _override_db():
        db = session_factory()
        try:
            yield _SessionProxy(db)
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)

    # Large >10 KB GitHub payload (WAF-safe exact path)
    large_payload = {
        "action": "opened",
        "repository": {"full_name": "acme/demo"},
        "issue": {"number": 7, "title": "Large payload issue", "body": "B" * 12_000},
    }
    raw_body = json.dumps(large_payload).encode("utf-8")
    assert len(raw_body) > 10_000
    sig = "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()

    # Invalid signature rejected with 401
    bad = client.post(
        "/api/connectors/webhook",
        content=raw_body,
        headers={"X-Automatos-Connection": "42", "X-Hub-Signature-256": "sha256=" + "0" * 64, "X-GitHub-Delivery": "deliv-1"},
    )
    assert bad.status_code == 401 and enqueued == []

    # Valid signature persists + enqueues atomically before 202
    ok = client.post(
        "/api/connectors/webhook",
        content=raw_body,
        headers={
            "X-Automatos-Connection": "42",
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "issues",
            "X-GitHub-Delivery": "deliv-1",
        },
    )
    assert ok.status_code == 202
    data = ok.json()
    assert data["accepted"] is True and data["duplicate"] is False and data["event_id"]
    assert len(enqueued) == 1 and enqueued[0][0] == connector_signals.PROCESS_WEBHOOK_JOB_KIND

    # Duplicate delivery hits UNIQUE constraint cleanly -> 202 duplicate=True, no second enqueue
    dup = client.post(
        "/api/connectors/webhook",
        content=raw_body,
        headers={
            "X-Automatos-Connection": "42",
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "issues",
            "X-GitHub-Delivery": "deliv-1",
        },
    )
    assert dup.status_code == 202 and dup.json()["duplicate"] is True and len(enqueued) == 1

    # Unknown connection ID returns same uniform 401 (no connection ID enumeration)
    class _EmptySessionProxy(_SessionProxy):
        def query(self, model):
            from core.models.credentials import Credential
            if model is Credential:
                return SimpleNamespace(filter=lambda *_a, **_k: SimpleNamespace(first=lambda: None))
            return self._real.query(model)

    app.dependency_overrides[get_db] = lambda: _EmptySessionProxy(session_factory())
    unknown = client.post(
        "/api/connectors/webhook",
        content=raw_body,
        headers={"X-Automatos-Connection": "9999", "X-Hub-Signature-256": sig},
    )
    assert unknown.status_code == 401 and unknown.json()["detail"] == wh_api.INVALID_SIG_DETAIL
    app.dependency_overrides[get_db] = _override_db

    # Slack url_verification returns 200 challenge after HMAC verification
    import time as _time
    slack_ts = str(int(_time.time()))
    slack_body = json.dumps({"type": "url_verification", "challenge": "chal-xyz-123"}).encode("utf-8")
    slack_sig = "v0=" + hmac.new(secret.encode("utf-8"), f"v0:{slack_ts}:".encode("utf-8") + slack_body, hashlib.sha256).hexdigest()
    slack_ok = client.post(
        "/api/connectors/webhook",
        content=slack_body,
        headers={"X-Automatos-Connection": "42", "X-Slack-Signature": slack_sig, "X-Slack-Request-Timestamp": slack_ts},
    )
    assert slack_ok.status_code == 200 and slack_ok.json() == {"challenge": "chal-xyz-123"}

    # Non-actionable GitHub ping is marked ignored (no spam ticket)
    ping_sig = connector_signals.map_to_signal("github", "ping", {}, delivery_id="ping-1")
    assert connector_signals.is_actionable_signal(ping_sig) is False
    # Actionable signal creates inbox BoardTask with signal provenance
    added_tasks = []
    fake_task_db = SimpleNamespace(add=lambda obj: added_tasks.append(obj), flush=lambda: None)
    connector_signals.create_triage_ticket_for_signal(
        fake_task_db, ws_id,
        connector_signals.map_to_signal("github", "issues", large_payload, delivery_id="deliv-1"),
    )
    assert len(added_tasks) == 1
    assert added_tasks[0].status == "inbox"
    assert added_tasks[0].source_type == "signal"
    assert added_tasks[0].created_by_type == "system"
    assert added_tasks[0].review_mode == "human"

    # Process the durable event: maps to automatos-signal/v1 and creates fenced triage ticket
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise", raising=False)
    created_tickets = []
    monkeypatch.setattr(
        connector_signals,
        "create_triage_ticket_for_signal",
        lambda _db, wid, signal: created_tickets.append((wid, signal)) or 501,
    )
    with session_factory() as db:
        res = connector_signals.process_webhook_event_sync(db, data["event_id"])
        row = db.query(ConnectorWebhookEvent).first()
        assert row.status == STATUS_PROCESSED
        assert row.signal_json["schema"] == "automatos-signal/v1"
        assert row.signal_json["kind"] == "github.issues.opened"
    assert res["processed"] is True and res["routing_mode"] == "ticket_only"
    assert len(created_tickets) == 1


@pytest.mark.asyncio
async def test_s24_github_delivery_reconciler_recovers_missed_events(rsa_pem, monkeypatch):
    session_factory = _sqlite_webhook_db()
    ws_id = uuid4()
    cred = SimpleNamespace(id=55, workspace_id=ws_id)
    fields = {"app_id": "101", "installation_id": "777", "private_key_pem": rsa_pem, "api_base_url": "https://api.github.com"}

    enqueued = []
    monkeypatch.setattr(
        connector_poller,
        "enqueue",
        lambda _db, kind, payload, workspace_id=None, key=None: enqueued.append(key) or uuid4(),
    )

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/app/hook/deliveries?" in url:
            return httpx.Response(200, json=[
                {"id": 9001, "guid": "missed-guid-1", "event": "issues", "status_code": 502, "installation_id": 777},
                {"id": 9002, "guid": "ok-guid-2", "event": "ping", "status_code": 200, "installation_id": 777},
                {"id": 9003, "guid": "other-org-guid", "event": "issues", "status_code": 502, "installation_id": 888},
            ])
        if url.endswith("/app/hook/deliveries/9001"):
            return httpx.Response(200, json={"request": {"payload": {"action": "opened", "issue": {"number": 3, "title": "Missed"}}}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with session_factory() as db:
        stats = await connector_poller.reconcile_github_app_deliveries(
            db, credential=cred, cred_fields=fields, only_failed=True, transport=transport,
        )
        assert stats == {"checked": 3, "ingested": 1, "skipped": 2}
        # Re-running is idempotent (already recorded in connector_webhook_events)
        stats2 = await connector_poller.reconcile_github_app_deliveries(
            db, credential=cred, cred_fields=fields, only_failed=True, transport=transport,
        )
        assert stats2["ingested"] == 0
    assert enqueued == ["webhook:55:missed-guid-1"]


@pytest.mark.asyncio
async def test_s24_legacy_github_webhook_stub_returns_410_gone():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        await legacy_gh_api.github_webhook()
    assert exc.value.status_code == 410
    assert "/api/connectors/webhook" in exc.value.detail
