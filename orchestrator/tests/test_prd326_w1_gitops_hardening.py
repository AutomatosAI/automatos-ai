"""PRD-326 Wave 1 hardening regression tests covering PR #2237 review findings."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.pdlc_environments import router as pdlc_envs_router
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.credentials.drivers.github_app import MintedGitHubToken
from core.database.database import SessionLocal, get_db
from core.models.approval_grants import ApprovalGrant, GrantStatus, SUBJECT_PDLC_PROMOTION
from core.models.core import User
from core.models.pdlc_apps import PDLC_LEVEL_CHECKABLE, PDLC_LEVEL_RELEASABLE, PdlcApp
from core.models.pdlc_environments import (
    BRIDGE_MODE_CUSTOM_EXECUTOR,
    BRIDGE_MODE_GITOPS_PR,
    ENV_PRESET_THREE_STAGE_K8S,
    ENV_STATUS_LIVE,
    GUARDRAIL_LIVE,
    PROMOTION_STATUS_FAILED,
    PROMOTION_STATUS_LIVE,
    PROMOTION_STATUS_PR_OPENED,
    PdlcEnvironmentPromotion,
)
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.services.approval_grants import create_grant, grant_grant
from core.workspaces.models import WorkspaceMember
from services.pdlc.env_presets import apply_env_preset, seed_default_environments_for_app
from services.pdlc.gitops_bridge import (
    GitOpsBridgeError,
    _open_real_github_pr,
    reconcile_gitops_promotion,
    render_gitops_overlay,
    verify_provenance_for_promotion,
)
from services.pdlc.k8s_manifest_renderer import (
    ManifestSecurityError,
    SECRET_SYNC_EXTERNAL_SECRETS,
    render_environment_manifests,
)
from services.pdlc.release_state import verify_releasable_readiness

DIGEST_A = "sha256:" + ("a" * 64)
DIGEST_B = "sha256:" + ("b" * 64)
COMMIT_A = "1" * 40
COMMIT_B = "2" * 40


def _seed_ws(db, *, slug: str | None = None):
    ws = Workspace(
        id=uuid4(),
        name=f"PRD326 Hardening {uuid4().hex[:6]}",
        slug=slug or f"ws-hard-{uuid4().hex[:6]}",
        settings={},
    )
    db.add(ws)
    db.flush()
    users = {}
    for role in ("owner", "admin"):
        uid = uuid4().hex[:8]
        u = User(
            username=f"{role}_{uid}",
            clerk_user_id=f"clk_{role}_{uid}",
            email=f"{role}_{uid}@example.test",
            name=f"{role.title()} User",
        )
        db.add(u)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=u.id, role=role))
        users[role] = u
    db.flush()
    return ws, users


def _make_client(ws_id, user):
    app = FastAPI()
    app.include_router(pdlc_envs_router)
    ctx = RequestContext(
        workspace_id=ws_id,
        user=UserContext(id=user.clerk_user_id, clerk_user_id=user.clerk_user_id, email=user.email),
        auth_type="clerk",
    )

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = _override_db
    return TestClient(app)


def _seed_run(db, ws_id, facts, started_by):
    wf = (
        db.query(WorkflowDefinition)
        .filter(WorkflowDefinition.workspace_id == ws_id, WorkflowDefinition.name == "take-ticket-to-merge")
        .first()
    )
    if wf is None:
        wf = WorkflowDefinition(workspace_id=ws_id, name="take-ticket-to-merge", title="Take ticket", latest_version=1)
        db.add(wf)
        db.flush()
        db.add(WorkflowVersion(definition_id=wf.id, version=1, source="name: take-ticket-to-merge\nsteps: []\n", digest="f" * 64))
    run = WorkflowRun(
        workspace_id=ws_id, definition_id=wf.id, version=1,
        title="Hardening run", about="Checks", state="running", facts=facts, started_by=started_by,
    )
    db.add(run)
    db.flush()
    return run


def test_k8s_renderer_secret_ref_and_egress_proxy_cidrs(monkeypatch):
    monkeypatch.setattr(config, "AUTOMATOS_PUBLIC_WEBHOOK_HOST", "https://hooks.automatos.app")
    files = render_environment_manifests(
        app_slug="billing", workspace_slug="acme-corp", env_name="prod", namespace="billing-prod",
        guardrail_mode=GUARDRAIL_LIVE, replicas=2, image_ref=f"ghcr.io/acme/billing@{DIGEST_A}",
        secret_sync_mode=SECRET_SYNC_EXTERNAL_SECRETS,
        bridge_config={"egress_proxy_cidrs": ["10.42.0.0/24", "198.51.100.10/32"]},
    )
    dep = yaml.safe_load(files["deployment.yaml"])
    env_from = dep["spec"]["template"]["spec"]["containers"][0]["envFrom"]
    assert {"secretRef": {"name": "billing-webhook-secret", "optional": True}} in env_from

    np_doc = yaml.safe_load(files["networkpolicy.yaml"])
    https_rule = np_doc["spec"]["egress"][1]
    assert https_rule["to"] == [{"ipBlock": {"cidr": "10.42.0.0/24"}}, {"ipBlock": {"cidr": "198.51.100.10/32"}}]
    assert "egress_proxy_cidrs" in np_doc["metadata"]["annotations"]["automatos.ai/egress-policy-note"]

    ext_sec = yaml.safe_load(files["externalsecret.yaml"])
    assert ext_sec["spec"]["dataFrom"][0]["extract"]["key"] == "automatos/acme-corp/billing/prod/webhook"

    with pytest.raises(ManifestSecurityError):
        render_environment_manifests(
            app_slug="billing", workspace_slug="acme-corp", env_name="prod", namespace="billing-prod",
            guardrail_mode=GUARDRAIL_LIVE, replicas=2, image_ref=f"ghcr.io/acme/billing@{DIGEST_A}",
            bridge_config={"egress_proxy_cidrs": ["not-a-cidr"]},
        )


def test_overlay_collision_safety_preset_merge_and_workspace_slug():
    with SessionLocal() as db:
        ws, users = _seed_ws(db, slug="acme-prod-ws")
        app1 = PdlcApp(
            workspace_id=ws.id, name="Shared Name", repository="acme/app-one", folder=".",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/app-one",
        )
        app2 = PdlcApp(
            workspace_id=ws.id, name="Shared Name", repository="acme/app-two", folder=".",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/app-two",
        )
        db.add_all([app1, app2])
        db.flush()
        envs1 = seed_default_environments_for_app(db, ws.id, app1)
        envs2 = seed_default_environments_for_app(db, ws.id, app2)
        for e in envs1:
            e.bridge_config = {
                "gitops_repository": "acme/infra-gitops",
                "cluster_slug": "eu-west-1",
                "secret_store_name": "vault-prod",
                "secret_sync": SECRET_SYNC_EXTERNAL_SECRETS,
            }
        db.flush()

        # Re-applying preset preserves configured bridge_config keys!
        apply_env_preset(db, ws.id, app1, preset=ENV_PRESET_THREE_STAGE_K8S, actor_id=users["owner"].id)
        db.flush()
        prod1 = next(e for e in envs1 if e.env_name == "prod")
        assert prod1.bridge_config["gitops_repository"] == "acme/infra-gitops"
        assert prod1.bridge_config["cluster_slug"] == "eu-west-1"
        assert prod1.bridge_config["secret_store_name"] == "vault-prod"

        # Two apps with identical display name get distinct collision-free overlay paths
        ov1 = render_gitops_overlay(app1, prod1, image_digest=DIGEST_A, workspace_slug=ws.slug)
        ov2 = render_gitops_overlay(app2, envs2[-1], image_digest=DIGEST_A, workspace_slug=ws.slug)
        assert ov1["overlay_path"] != ov2["overlay_path"]
        assert str(app1.id)[:8] in ov1["overlay_path"]
        assert str(app2.id)[:8] in ov2["overlay_path"]

        ws_id, app1_id = ws.id, app1.id
        owner = SimpleNamespace(id=users["owner"].id, clerk_user_id=users["owner"].clerk_user_id, email=users["owner"].email)
        db.commit()

    # Preview route resolves real Workspace.slug into ExternalSecret path
    res = _make_client(ws_id, owner).post(
        f"/api/v1/pdlc/apps/{app1_id}/gitops/preview",
        json={"env_name": "prod", "image_digest": DIGEST_A, "commit_sha": COMMIT_A},
    )
    assert res.status_code == 200, res.text
    ext_key = next(k for k in res.json()["files"] if k.endswith("externalsecret.yaml"))
    assert "automatos/acme-prod-ws/" in res.json()["files"][ext_key]


def test_request_approval_facts_app_scorecard_sha_and_provenance_commit_binding():
    with SessionLocal() as db:
        ws, users = _seed_ws(db)
        app = PdlcApp(
            workspace_id=ws.id, name="Checkout API", repository="acme/checkout", folder=".",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/checkout",
            deploy_bridge_mode=BRIDGE_MODE_GITOPS_PR,
        )
        db.add(app)
        db.flush()
        seed_default_environments_for_app(db, ws.id, app)
        rel = PdlcRelease(
            workspace_id=ws.id, app_id=app.id, commit_sha=COMMIT_A,
            image_digest=DIGEST_A, image_ref=f"ghcr.io/acme/checkout@{DIGEST_A}", provenance_verified=True, status="released",
        )
        db.add(rel)
        # Real PDLC run stores app UUID under facts["app"]
        run_real = _seed_run(
            db, ws.id, {"app": str(app.id), "repo": app.repository, "commit": COMMIT_A}, users["admin"].id,
        )
        other_run = _seed_run(
            db, ws.id, {"app": str(app.id), "repo": app.repository, "commit": COMMIT_B}, users["admin"].id,
        )
        grant = create_grant(
            db, ws.id, subject_type=SUBJECT_PDLC_PROMOTION, subject_id=str(app.id),
            details={"app_id": str(app.id), "env_name": "prod", "image_digest": DIGEST_A, "commit_sha": COMMIT_A},
        )
        grant_grant(grant, granted_by=f"user:{users['owner'].id}")

        # Provenance cache must require matching commit_sha (reject COMMIT_B for release on COMMIT_A)
        with pytest.raises(GitOpsBridgeError):
            verify_provenance_for_promotion(db, ws.id, app, digest=DIGEST_A, commit_sha=COMMIT_B, release_id=rel.id)
        assert verify_provenance_for_promotion(db, ws.id, app, digest=DIGEST_A, commit_sha=COMMIT_A, release_id=rel.id)["verified"] is True

        ws_id, app_id, run_id, other_run_id, rel_id, gid = ws.id, app.id, run_real.id, other_run.id, rel.id, grant.id
        owner = SimpleNamespace(id=users["owner"].id, clerk_user_id=users["owner"].clerk_user_id, email=users["owner"].email)
        db.commit()

    client = _make_client(ws_id, owner)

    # Without approval_grant_id and request_approval=False -> fails closed 403
    r_deny = client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
        json={"image_digest": DIGEST_A, "commit_sha": COMMIT_A, "source_run_id": str(run_id)},
    )
    assert r_deny.status_code == 403

    # With request_approval=True -> creates pending bound ApprovalGrant and returns awaiting_approval
    with patch("api.pdlc_environments.build_verification_scorecard", return_value={"is_verified_good": True}):
        r_req = client.post(
            f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
            json={"image_digest": DIGEST_A, "commit_sha": COMMIT_A, "source_run_id": str(run_id), "request_approval": True},
        )
    assert r_req.status_code == 201, r_req.text
    req_data = r_req.json()
    assert req_data["status"] == "awaiting_approval" and req_data["promotion"] is None
    with SessionLocal() as db:
        pending = db.query(ApprovalGrant).filter(ApprovalGrant.id == req_data["approval_grant_id"]).one()
        assert pending.status == GrantStatus.PENDING.value
        assert pending.details["app_id"] == str(app_id) and pending.details["commit_sha"] == COMMIT_A

    # A commit that is not the change's own is rejected with 409 Conflict (while facts["app"] matched cleanly!)
    with patch(
        "api.pdlc_environments.build_verification_scorecard",
        return_value={"is_verified_good": True, "head_sha": COMMIT_B},
    ):
        r_sha = client.post(
            f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
            json={
                "image_digest": DIGEST_A, "commit_sha": COMMIT_A,
                "source_run_id": str(other_run_id), "release_id": str(rel_id), "approval_grant_id": gid,
            },
        )
        assert r_sha.status_code == 409


def test_github_pr_idempotent_retry_stale_reconcile_guard_and_legacy_executor_readiness():
    # 1. Idempotent PR opener adopts existing open PR when branch create returns 422
    ws_id = uuid4()
    fake_cred = SimpleNamespace(id=88)
    fake_cfg = {
        "app_id": "111", "installation_id": "222",
        "private_key_pem": "-----BEGIN RSA PRIVATE KEY-----\nTEST\n-----END RSA PRIVATE KEY-----",
        "api_base_url": "https://api.github.com",
    }
    minted = MintedGitHubToken(
        token="ghs_retry_tok", expires_at=time.time() + 1800,
        repositories=("acme/infra-gitops",), permissions={"contents": "write", "pull_requests": "write"},
        api_base_url="https://api.github.com",
    )

    async def _fake_req(method, url, token, *, json_body=None, transport=None):
        if method == "GET" and "/git/ref/heads/main" in url:
            return httpx.Response(200, json={"object": {"sha": "1" * 40}})
        if method == "POST" and "/git/refs" in url:
            return httpx.Response(422, json={"message": "Reference already exists"})
        if method == "GET" and "/pulls?state=open&head=acme:" in url:
            return httpx.Response(200, json=[{"html_url": "https://github.com/acme/infra-gitops/pull/77", "number": 77}])
        return httpx.Response(500, json={})

    payload = {
        "gitops_repository": "acme/infra-gitops", "gitops_branch": "main",
        "head_branch": "automatos/deploy/app-prod-aaaaaaaaaaaa", "title": "promote",
        "commit_message": "chore(deploy)\n\nSigned-off-by: Bot <b@a.app>\n",
        "overlay_path": "clusters/default/prod/app-12345678", "files": {"a.yaml": "kind: ConfigMap\n"},
    }
    with (
        patch("services.pdlc.gitops_bridge.find_workspace_github_app", return_value=(fake_cred, fake_cfg)),
        patch("services.pdlc.gitops_bridge.mint_installation_token", AsyncMock(return_value=minted)),
        patch("services.pdlc.gitops_bridge._github_request", side_effect=_fake_req),
    ):
        res = _open_real_github_pr(None, ws_id, payload)
    assert res.pr_number == 77 and res.pr_url.endswith("/pull/77")

    # 2. Stale promotion reconcile webhook does NOT overwrite env owned by newer live promotion
    with SessionLocal() as db:
        ws, users = _seed_ws(db)
        app = PdlcApp(
            workspace_id=ws.id, name="Legacy + Stale App", repository="acme/legacy-stale", folder=".",
            level=PDLC_LEVEL_CHECKABLE, image_repository="ghcr.io/acme/legacy-stale",
            release_executor_name="my-legacy-runner",
        )
        db.add(app)
        db.flush()
        envs = seed_default_environments_for_app(db, ws.id, app)
        prod = next(e for e in envs if e.env_name == "prod")
        now = datetime.now(timezone.utc)
        old_promo = PdlcEnvironmentPromotion(
            workspace_id=ws.id, app_id=app.id, environment_id=prod.id,
            image_digest=DIGEST_A, commit_sha=COMMIT_A, status=PROMOTION_STATUS_PR_OPENED,
            created_at=now - timedelta(minutes=10),
        )
        new_promo = PdlcEnvironmentPromotion(
            workspace_id=ws.id, app_id=app.id, environment_id=prod.id,
            image_digest=DIGEST_B, commit_sha=COMMIT_B, status=PROMOTION_STATUS_LIVE,
            created_at=now,
        )
        prod.status = ENV_STATUS_LIVE
        prod.last_deployed_digest = DIGEST_B
        db.add_all([old_promo, new_promo])
        db.flush()

        reconcile_gitops_promotion(
            db, promotion_id=old_promo.id, workspace_id=ws.id,
            new_status=PROMOTION_STATUS_FAILED, health_summary={"reason": "late failure"},
        )
        db.refresh(old_promo)
        db.refresh(prod)
        assert old_promo.status == PROMOTION_STATUS_FAILED
        assert prod.status == ENV_STATUS_LIVE and prod.last_deployed_digest == DIGEST_B

        # 3. Newly created app with auto-seeded default env rows (no gitops_repository) + legacy executor
        #    evaluates the legacy custom_executor readiness path instead of gitops_pr!
        readiness = verify_releasable_readiness(db, ws.id, app_id=app.id, actor_id=users["owner"].id)
        assert readiness["deploy_bridge_mode"] == BRIDGE_MODE_CUSTOM_EXECUTOR
        db.commit()
