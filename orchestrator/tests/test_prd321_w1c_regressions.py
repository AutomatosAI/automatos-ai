"""PRD-321 Wave 1C regression tests: policy snapshots, pinned-commit risk, commit pagination, native GitHub, reaper."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from uuid import UUID, uuid4

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from api import pdlc_changes as pdlc_changes_api
from config import config
from core.credentials.drivers.github_app import clear_token_cache
from core.models.pdlc_approvals import APPROVAL_POLICY_FLEXIBLE, APPROVAL_POLICY_SEPARATE
from core.models.sandbox_sessions import (
    OWNER_KIND_APP_BASELINE,
    OWNER_KIND_WORKFLOW_CHECK,
    STATUS_ACTIVE,
    SandboxSession,
)
from services.native_github import NativeGitHubExecutor
from services.pdlc import prove_pr as prove_pr_mod
from services.pdlc import risk as risk_mod
from services.pdlc.approvals import set_approval_policy
from services.pdlc.prove_pr import ProvePrError, fetch_pr_metadata
from services.pdlc.risk import RiskEvaluationError, evaluate_pr_risk
from services.sandbox.reaper import reap_expired_sessions
from services.workflow_engine.checks import github as gh_check_mod
from tests.test_prd321_w1c_prove_pr_and_changes import (
    COMMIT_1,
    COMMIT_2,
    _async_return,
    _client_for,
    _drive_claims,
    _ensure_notifications_table,
    _patch_pdlc_checks,
    _pr_meta,
    _seed_workspace,
)

# Register autouse fixture from primary test module so fresh DBs without migrations work cleanly.
_ensure_notifications_table = _ensure_notifications_table


def _pr_payload(title: str = "Big PR") -> Dict[str, Any]:
    return {
        "title": title,
        "user": {"login": "opener"},
        "head": {"sha": COMMIT_1, "repo": {"full_name": "acme/checkout"}},
        "base": {"ref": "main", "repo": {"full_name": "acme/checkout"}},
    }


def test_mid_run_approval_policy_change_does_not_alter_open_run(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, people, _ = _seed_workspace(db_session, multi_person=False)
    owner = people["owner"]
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_SEPARATE, owner.id)
    db_session.commit()

    posted: List[Dict[str, Any]] = []
    _patch_pdlc_checks(
        monkeypatch,
        db_session,
        check_answer={
            "outcome": "passed",
            "passed": True,
            "counted": True,
            "commit": COMMIT_1,
            "tests_run": 10,
            "failed_count": 0,
            "failed_tests": "",
            "main_failed_tests": "",
            "new_failed_tests": "",
            "log": "10 passed",
        },
        risk_answer={
            "tier": "standard",
            "is_sensitive": False,
            "reasons": "Standard code change.",
            "changed_tests": "",
        },
        posted_checks=posted,
    )
    monkeypatch.setattr(pdlc_changes_api, "fetch_pr_metadata", _async_return(_pr_meta(pull=61)))

    owner_c = _client_for(db_session, ws.id, owner)
    resp = owner_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/61"})
    assert resp.status_code == 201
    run_id = UUID(resp.json()["run_id"])

    # Admin switches workspace policy to flexible AFTER the run started, BEFORE policy step runs
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_FLEXIBLE, owner.id)
    db_session.commit()

    run = _drive_claims(db_session, run_id)
    # Run MUST stay on its captured snapshot (separate), NOT drift to flexible!
    assert run.record["steps"]["policy"]["answer"]["policy"] == APPROVAL_POLICY_SEPARATE
    assert run.record["steps"]["approve-standard-separate"]["state"] == "waiting"
    assert run.record["steps"]["approve-flexible"]["state"] == "off"


def test_app_risk_enforces_pinned_commit_revision_consistency(db_session, monkeypatch):
    ws, _, app = _seed_workspace(db_session, multi_person=False)
    monkeypatch.setattr(risk_mod, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(db_session, "close", lambda: None)

    head_sequence = [COMMIT_1, COMMIT_2]

    @asynccontextmanager
    async def _fake_reading(_ws_id: UUID):
        async def _ask(action: str, _params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                sha = head_sequence.pop(0) if head_sequence else COMMIT_2
                return {"head": {"sha": sha}}
            return {"files": [{"filename": "README.md", "status": "modified", "changes": 1, "patch": "+hi"}]}

        yield _ask

    monkeypatch.setattr(gh_check_mod, "reading", _fake_reading)
    with pytest.raises(RiskEvaluationError, match="not pinned commit"):
        asyncio.run(
            evaluate_pr_risk(
                ws.id,
                app_ref=str(app.id),
                repo="acme/checkout",
                pull_number=70,
                commit=COMMIT_1,
                tests_run=10,
                check_outcome="passed",
            )
        )


def test_fetch_pr_metadata_paginates_all_commits(monkeypatch):
    ws_id = uuid4()

    @asynccontextmanager
    async def _fake_paginated(_ws_id):
        async def _ask(action, params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return _pr_payload()
            if action == prove_pr_mod.LIST_PR_COMMITS_ACTION:
                if params["page"] == 1:
                    return {"files": [{"author": {"login": "page1-dev"}} for _ in range(100)]}
                return {"files": [{"author": {"login": "page2-hidden-author"}}]}
            raise AssertionError(action)

        yield _ask

    monkeypatch.setattr(prove_pr_mod.github, "reading", _fake_paginated)
    meta = asyncio.run(fetch_pr_metadata(ws_id, "acme/checkout", 101))
    assert "page2-hidden-author" in meta.authors


def test_fetch_pr_metadata_fails_closed_on_commit_error_and_truncation(monkeypatch):
    ws_id = uuid4()

    @asynccontextmanager
    async def _fake_commits_error(_ws_id):
        async def _ask(action, _params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return _pr_payload()
            raise RuntimeError("503 GitHub commits down")

        yield _ask

    monkeypatch.setattr(prove_pr_mod.github, "reading", _fake_commits_error)
    with pytest.raises(ProvePrError, match="GitHub did not answer"):
        asyncio.run(fetch_pr_metadata(ws_id, "acme/checkout", 102))

    @asynccontextmanager
    async def _fake_too_many(_ws_id):
        async def _ask(action, _params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return _pr_payload()
            return {"files": [{"author": {"login": "dev"}} for _ in range(100)]}

        yield _ask

    monkeypatch.setattr(prove_pr_mod.github, "reading", _fake_too_many)
    with pytest.raises(ProvePrError, match="more than 1000 commits"):
        asyncio.run(fetch_pr_metadata(ws_id, "acme/checkout", 103))


def test_native_github_get_repository_action():
    clear_token_cache()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("utf-8")
    seen_paths: List[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/access_tokens"):
            return httpx.Response(201, json={"token": "ghs_" + "meta_tok", "permissions": {"metadata": "read"}})
        if request.url.path == "/repos/acme/checkout":
            return httpx.Response(200, json={"full_name": "acme/checkout", "default_branch": "main"})
        return httpx.Response(404)

    executor = NativeGitHubExecutor(
        None,
        None,
        {"app_id": "999111", "installation_id": "444222", "private_key_pem": pem, "api_base_url": "https://api.github.com"},
        transport=httpx.MockTransport(_handler),
    )
    res = asyncio.run(
        executor.execute(action="GITHUB_GET_A_REPOSITORY", params={"owner": "acme", "repo": "checkout"})
    )
    assert res["success"] is True
    assert res["data"]["default_branch"] == "main"
    assert "GET /repos/acme/checkout" in seen_paths


def test_reaper_preserves_active_app_baseline_while_reaping_orphaned_workflow_check(db_session):
    ws, _, _ = _seed_workspace(db_session, multi_person=False)
    now = datetime.now(timezone.utc)
    baseline_sess = SandboxSession(
        workspace_id=ws.id,
        task_id="chk-baseline-1",
        driver="k8s_sandbox_runner",
        status=STATUS_ACTIVE,
        image_ref="python:3.12-slim",
        owner_kind=OWNER_KIND_APP_BASELINE,
        workflow_run_id=uuid4(),  # synthetic run_id with NO workflow_runs row!
        expires_at=now + timedelta(minutes=15),
    )
    orphan_wf_sess = SandboxSession(
        workspace_id=ws.id,
        task_id="chk-orphan-1",
        driver="k8s_sandbox_runner",
        status=STATUS_ACTIVE,
        image_ref="python:3.12-slim",
        owner_kind=OWNER_KIND_WORKFLOW_CHECK,
        workflow_run_id=uuid4(),  # missing WorkflowRun -> orphaned!
        expires_at=now + timedelta(minutes=15),
    )
    db_session.add_all([baseline_sess, orphan_wf_sess])
    db_session.commit()

    destroyed_ids: List[str] = []

    class _FakeManager:
        async def destroy_session(self, _db, *, workspace_id, session_id, final_status):
            destroyed_ids.append(str(session_id))
            return True

    summary = asyncio.run(reap_expired_sessions(db_session, manager=_FakeManager(), now=now))
    assert summary["reaped"] == 1
    assert destroyed_ids == [str(orphan_wf_sess.id)]
    assert str(baseline_sess.id) not in destroyed_ids
