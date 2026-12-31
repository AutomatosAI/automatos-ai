"""PRD-326 Wave 1 (US-102, US-103): 3-Stage Env Preset, Hardened K8s Renderer, Migration & GitOps PR Bridge tests."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
import yaml
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from api.pdlc_apps import router as pdlc_apps_router
from api.pdlc_changes import router as pdlc_changes_router
from api.pdlc_environments import router as pdlc_envs_router
from config import config
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.approval_grants import SUBJECT_PDLC_PROMOTION as MODEL_SUBJECT_PROMO
from core.models.core import User
from core.models.pdlc_apps import PDLC_LEVEL_CHECKABLE, PDLC_LEVEL_RELEASABLE, PdlcApp
from core.models.pdlc_approvals import APPROVAL_POLICY_SEPARATE, PdlcApprovalSetting
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    BRIDGE_MODE_GITOPS_PR,
    ENV_PRESET_SINGLE_STAGE,
    ENV_PRESET_THREE_STAGE_K8S,
    ENV_STATUS_ARCHIVED,
    GUARDRAIL_ALLOWLIST,
    GUARDRAIL_LIVE,
    GUARDRAIL_SANDBOX,
    PROMOTION_STATUS_DEPLOYING,
    PROMOTION_STATUS_LIVE,
    PROMOTION_STATUS_PR_OPENED,
    PROMOTION_STATUS_ROLLED_BACK,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.services.approval_grants import (
    SUBJECT_PDLC_PROMOTION as SERVICE_SUBJECT_PROMO,
    create_grant,
    grant_grant,
)
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from services.pdlc.app_yaml import AppYamlError, parse_app_yaml
from services.pdlc.env_presets import (
    EnvironmentConfigError,
    apply_env_preset,
    seed_default_environments_for_app,
    validate_bridge_config,
)
from services.pdlc.gitops_bridge import (
    GitOpsBridgeError,
    GitOpsPrResult,
    open_gitops_promotion_pr,
    render_gitops_overlay,
    verify_reconcile_signature,
)
from services.pdlc.k8s_manifest_renderer import (
    ManifestSecurityError,
    SECRET_SYNC_EXTERNAL_SECRETS,
    SECRET_SYNC_SEALED_SECRETS,
    render_environment_manifests,
)
from services.pdlc.release_state import verify_releasable_readiness

DIGEST_OK = "sha256:" + ("a" * 64)
COMMIT_OK = "b" * 40


def _user_snap(u: User) -> SimpleNamespace:
    return SimpleNamespace(id=u.id, clerk_user_id=u.clerk_user_id, email=u.email, name=u.name)


def _seed_ws_and_users(db, *, ws_settings=None):
    ws = Workspace(
        id=uuid4(),
        name=f"PRD326 WS {uuid4().hex[:6]}",
        slug=f"prd326-{uuid4().hex[:8]}",
        settings=ws_settings or {},
    )
    db.add(ws)
    db.flush()
    users = {}
    for role in ("owner", "admin", "viewer"):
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
    app.include_router(pdlc_apps_router)
    app.include_router(pdlc_changes_router)
    app.include_router(pdlc_envs_router)

    ctx = RequestContext(
        workspace_id=ws_id,
        user=UserContext(id=user.clerk_user_id, clerk_user_id=user.clerk_user_id, email=user.email),
        auth_type="clerk",
    )

    def _override_ctx():
        return ctx

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    app.dependency_overrides[get_db] = _override_db
    return TestClient(app)


def _sign_reconcile(body: bytes, secret: str, ts: int) -> dict[str, str]:
    sig = hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + body, hashlib.sha256).hexdigest()
    return {
        "Content-Type": "application/json",
        "X-Automatos-Timestamp": str(ts),
        "X-Automatos-Signature-256": f"sha256={sig}",
    }


def _seed_change_run(db, ws_id, app, started_by_id):
    wf_def = (
        db.query(WorkflowDefinition)
        .filter(WorkflowDefinition.workspace_id == ws_id, WorkflowDefinition.name == "take-ticket-to-merge")
        .first()
    )
    if wf_def is None:
        wf_def = WorkflowDefinition(workspace_id=ws_id, name="take-ticket-to-merge", title="Take a ticket to merge", latest_version=1)
        db.add(wf_def)
        db.flush()
        db.add(WorkflowVersion(definition_id=wf_def.id, version=1, source="name: take-ticket-to-merge\nsteps: []\n", digest="e" * 64))
    run = WorkflowRun(
        workspace_id=ws_id, definition_id=wf_def.id, version=1,
        title="Release run", about="Release verification", state="running",
        facts={"app_id": str(app.id), "repo": app.repository}, started_by=started_by_id,
        record={"steps": {"final-head": {"state": "done", "answer": {"commit": COMMIT_OK}}}},
    )
    db.add(run)
    db.flush()
    return run


def test_us102_default_3stage_seeding_override_and_non_destructive_preset():
    assert MODEL_SUBJECT_PROMO == "pdlc_promotion"
    assert SERVICE_SUBJECT_PROMO == "pdlc_promotion"

    with SessionLocal() as db:
        ws_default, users_d = _seed_ws_and_users(db)
        ws_single, users_s = _seed_ws_and_users(db, ws_settings={"pdlc_default_env_preset": ENV_PRESET_SINGLE_STAGE})
        ws_d_id, ws_s_id = ws_default.id, ws_single.id
        owner_d, owner_s = _user_snap(users_d["owner"]), _user_snap(users_s["owner"])
        db.commit()

    c_default = _make_client(ws_d_id, owner_d)
    r1 = c_default.post("/api/v1/pdlc/apps", json={"name": "Factory Sim", "repository": "acme/factory-sim"})
    assert r1.status_code == 201, r1.text
    app_id = r1.json()["id"]
    assert r1.json()["env_preset"] == ENV_PRESET_THREE_STAGE_K8S

    envs_res = c_default.get(f"/api/v1/pdlc/apps/{app_id}/environments")
    assert envs_res.status_code == 200
    stages = envs_res.json()["environments"]
    assert [(s["env_name"], s["guardrail_mode"], s["require_human_approval"], s["replicas"]) for s in stages] == [
        ("dev", GUARDRAIL_SANDBOX, False, 1),
        ("stg", GUARDRAIL_ALLOWLIST, False, 1),
        ("prod", GUARDRAIL_LIVE, True, 2),
    ]

    # Non-destructive preset switch: dev has a promotion -> archived, never cascade-deleted!
    with SessionLocal() as db:
        app_row = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        dev_env = db.query(PdlcAppEnvironment).filter(
            PdlcAppEnvironment.app_id == app_row.id, PdlcAppEnvironment.env_name == "dev",
        ).one()
        promo = PdlcEnvironmentPromotion(
            workspace_id=ws_d_id, app_id=app_row.id, environment_id=dev_env.id,
            image_digest=DIGEST_OK, commit_sha=COMMIT_OK, status=PROMOTION_STATUS_LIVE,
        )
        db.add(promo)
        db.flush()
        apply_env_preset(db, ws_d_id, app_row, preset=ENV_PRESET_SINGLE_STAGE, actor_id=owner_d.id)
        db.commit()
        db.refresh(dev_env)
        assert dev_env.status == ENV_STATUS_ARCHIVED
        assert db.query(PdlcEnvironmentPromotion).filter(PdlcEnvironmentPromotion.id == promo.id).first() is not None

    # Workspace override -> single_stage
    c_single = _make_client(ws_s_id, owner_s)
    r2 = c_single.post("/api/v1/pdlc/apps", json={"name": "Simple Svc", "repository": "acme/simple-svc"})
    assert r2.status_code == 201
    stages_s = c_single.get(f"/api/v1/pdlc/apps/{r2.json()['id']}/environments").json()["environments"]
    assert len(stages_s) == 1 and stages_s[0]["env_name"] == "prod" and stages_s[0]["require_human_approval"] is True


def test_us102_k8s_manifest_renderer_hardening_and_zero_plaintext_secrets(monkeypatch):
    monkeypatch.setattr(config, "AUTOMATOS_PUBLIC_WEBHOOK_HOST", "https://hooks.automatos.app")

    dev_files = render_environment_manifests(
        app_slug="factory-sim", workspace_slug="acme", env_name="dev", namespace="factory-sim-dev",
        guardrail_mode=GUARDRAIL_SANDBOX, replicas=1, image_ref=f"ghcr.io/acme/factory-sim@{DIGEST_OK}",
        secret_sync_mode=SECRET_SYNC_EXTERNAL_SECRETS,
    )
    assert "pdb.yaml" not in dev_files
    dep = yaml.safe_load(dev_files["deployment.yaml"])
    assert dep["spec"]["template"]["spec"]["automountServiceAccountToken"] is False
    c_sec = dep["spec"]["template"]["spec"]["containers"][0]["securityContext"]
    assert c_sec["runAsNonRoot"] is True and c_sec["readOnlyRootFilesystem"] is True
    assert c_sec["allowPrivilegeEscalation"] is False and c_sec["capabilities"]["drop"] == ["ALL"]
    assert yaml.safe_load(dev_files["configmap.yaml"])["data"]["EMAIL_MODE"] == "sandbox"
    assert len(yaml.safe_load(dev_files["networkpolicy.yaml"])["spec"]["egress"]) == 1

    prod_files = render_environment_manifests(
        app_slug="factory-sim", workspace_slug="acme", env_name="prod", namespace="factory-sim-prod",
        guardrail_mode=GUARDRAIL_LIVE, replicas=2, image_ref=f"ghcr.io/acme/factory-sim@{DIGEST_OK}",
        secret_sync_mode=SECRET_SYNC_SEALED_SECRETS,
        encrypted_data={"NOTIFICATION_WEBHOOK_SECRET": "AgA" + "A" * 29},
    )
    assert "pdb.yaml" in prod_files
    np_prod = yaml.safe_load(prod_files["networkpolicy.yaml"])
    assert np_prod["metadata"]["annotations"]["automatos.ai/allowed-egress-hosts"] == "hooks.automatos.app"
    assert yaml.safe_load(prod_files["sealedsecret.yaml"])["kind"] == "SealedSecret"

    # Cert-only sealed_secrets without pre-sealed kubeseal encrypted_data must fail closed
    with pytest.raises(ManifestSecurityError):
        render_environment_manifests(
            app_slug="factory-sim", workspace_slug="acme", env_name="prod", namespace="factory-sim-prod",
            guardrail_mode=GUARDRAIL_LIVE, replicas=2, image_ref=f"ghcr.io/acme/factory-sim@{DIGEST_OK}",
            secret_sync_mode=SECRET_SYNC_SEALED_SECRETS,
            bridge_config={"sealed_secret_cert_pem": "-----BEGIN PUBLIC KEY-----\nTEST\n-----END PUBLIC KEY-----"},
        )

    with pytest.raises(ManifestSecurityError):
        render_environment_manifests(
            app_slug="factory-sim", workspace_slug="acme", env_name="prod", namespace="factory-sim-prod",
            guardrail_mode=GUARDRAIL_LIVE, replicas=2, image_ref=f"ghcr.io/acme/factory-sim@{DIGEST_OK}",
            secret_sync_mode="plaintext",
        )


def test_us102_verify_releasable_bridges_app_yaml_and_recursive_secret_filter():
    valid_yaml = """
version: 1
check: "pytest -q"
environments:
  preset: "three_stage_k8s"
  stages:
    - name: "dev"
      namespace: "acme-dev"
      guardrail_mode: "sandbox"
      replicas: 1
      auto_promote: true
    - name: "prod"
      namespace: "acme-prod"
      guardrail_mode: "live"
      replicas: 2
      require_human_approval: true
deploy_bridge:
  mode: "gitops_pr"
  gitops_repository: "acme/infra-gitops"
  gitops_branch: "main"
  secret_sync: "external_secrets"
"""
    cfg = parse_app_yaml(valid_yaml)
    assert cfg.environments["preset"] == "three_stage_k8s"
    assert cfg.deploy_bridge["gitops_repository"] == "acme/infra-gitops"

    for bad in (
        "version: 1\ndeploy_bridge:\n  mode: gitops_pr\n  secret: supersecret\n",
        "version: 1\nenvironments:\n  preset: three_stage_k8s\n  egress_hosts: ['evil.example']\n",
        "version: 1\nenvironments:\n  stages:\n    - name: '../escape'\n",
        "version: 1\ndeploy_bridge:\n  mode: gitops_pr\n  cluster_slug: 'a/b'\n",
        "version: 1\ndeploy_bridge:\n  mode: gitops_pr\n  gitops_repository: 'acme/../escape'\n",
        "version: 1\ndeploy_bridge:\n  mode: gitops_pr\n  gitops_repository: 'not-a-repo-slug'\n",
    ):
        with pytest.raises(AppYamlError):
            parse_app_yaml(bad)

    # Recursive nested secret detection & stringData rejection
    for bad_cfg in (
        {"stringData": {"k": "v"}},
        {"nested": {"items": ["ok", "gtok_abcdefgh123456"]}},
        {"nested": {"hdr": "Bearer 1234567890abcdef12345"}},
        {"nested": {"slack": "xoxb-123456789012345"}},
    ):
        with pytest.raises(EnvironmentConfigError):
            validate_bridge_config(bad_cfg)

    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        app_g = PdlcApp(
            workspace_id=ws.id, name="GitOps App", repository="acme/gitops-app", folder=".",
            level=PDLC_LEVEL_CHECKABLE, image_repository="ghcr.io/acme/gitops-app",
            deploy_bridge_mode=BRIDGE_MODE_GITOPS_PR,
        )
        db.add(app_g)
        db.flush()
        envs_g = seed_default_environments_for_app(db, ws.id, app_g)
        assert verify_releasable_readiness(db, ws.id, app_id=app_g.id, actor_id=users["owner"].id)["verified"] is False
        for e in envs_g:
            e.bridge_config = {"gitops_repository": "acme/infra-gitops", "secret_sync": SECRET_SYNC_EXTERNAL_SECRETS}
        db.flush()
        assert verify_releasable_readiness(db, ws.id, app_id=app_g.id, actor_id=users["owner"].id)["verified"] is True

        app_c = PdlcApp(
            workspace_id=ws.id, name="Cluster App", repository="acme/cluster-app", folder=".",
            level=PDLC_LEVEL_CHECKABLE, image_repository="ghcr.io/acme/cluster-app",
            deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        )
        db.add(app_c)
        db.flush()
        envs_c = seed_default_environments_for_app(db, ws.id, app_c, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT)
        for e in envs_c:
            e.bridge_config = {"cluster_slug": "k3s-private-01", "secret_sync": "cluster_agent"}
        db.flush()
        r_c = verify_releasable_readiness(db, ws.id, app_id=app_c.id, actor_id=users["owner"].id)
        assert r_c["verified"] is True and r_c["deploy_bridge_mode"] == BRIDGE_MODE_CLUSTER_AGENT


def test_us102_migration_idempotent_under_create_all():
    mig_path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd326_w1_pdlc_envs_and_gitops_20261230.py"
    spec = importlib.util.spec_from_file_location("prd326_w1_mig_check", mig_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.revision == "prd326_w1_pdlc_envs_and_gitops_20261230"
    assert mod.down_revision == "prd325_w3_compound_learnings_20261229"

    engine = create_engine(config.DATABASE_URL)
    schema = f"t_prd326_w1_{uuid4().hex[:10]}"
    try:
        with engine.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA {schema}"))
            conn.execute(text(f"SET LOCAL search_path TO {schema}"))
            conn.execute(text("CREATE TABLE workspaces (id UUID PRIMARY KEY)"))
            conn.execute(text("CREATE TABLE users (id SERIAL PRIMARY KEY)"))
            conn.execute(text("CREATE TABLE workflow_runs (id UUID PRIMARY KEY)"))
            conn.execute(text("CREATE TABLE approval_grants (id SERIAL PRIMARY KEY)"))
            conn.execute(text("CREATE TABLE pdlc_apps (id UUID PRIMARY KEY, workspace_id UUID REFERENCES workspaces(id))"))
            conn.execute(text("CREATE TABLE pdlc_releases (id UUID PRIMARY KEY)"))

        def _run(step: str) -> None:
            with engine.connect() as conn:
                conn.execute(text(f"SET search_path TO {schema}"))
                conn.commit()
                ctx = MigrationContext.configure(conn)
                with Operations.context(ctx), ctx.begin_transaction():
                    getattr(mod, step)()

        _run("upgrade")
        _run("upgrade")  # idempotent when tables/columns/indexes already exist (create_all)
        with engine.connect() as conn:
            conn.execute(text(f"SET search_path TO {schema}"))
            insp = inspect(conn)
            assert "pdlc_app_environments" in insp.get_table_names()
            assert "pdlc_environment_promotions" in insp.get_table_names()
        _run("downgrade")
        _run("upgrade")
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
        engine.dispose()


def test_us103_gitops_bridge_real_fail_closed_prod_gates_and_reconcile(monkeypatch):
    secret = "reconcile-hmac-test-secret"
    monkeypatch.setattr(config, "PDLC_GITOPS_RECONCILE_SECRET", secret)

    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        db.add(PdlcApprovalSetting(workspace_id=ws.id, policy=APPROVAL_POLICY_SEPARATE))
        app = PdlcApp(
            workspace_id=ws.id, name="Billing API", repository="acme/billing-api", folder=".",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/billing-api",
            deploy_bridge_mode=BRIDGE_MODE_GITOPS_PR,
        )
        other_app = PdlcApp(
            workspace_id=ws.id, name="Other API", repository="acme/other-api", folder=".",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/other-api",
        )
        db.add_all([app, other_app])
        db.flush()
        envs = seed_default_environments_for_app(db, ws.id, app)
        for e in envs:
            e.bridge_config = {
                "gitops_repository": "acme/infra-gitops",
                "gitops_branch": "main",
                "cluster_slug": "prod-k3s",
                "secret_sync": SECRET_SYNC_EXTERNAL_SECRETS,
            }
        rel = PdlcRelease(
            workspace_id=ws.id, app_id=app.id, commit_sha=COMMIT_OK,
            image_digest=DIGEST_OK, image_ref=f"ghcr.io/acme/billing-api@{DIGEST_OK}",
            provenance_verified=True, provenance_summary={"mode": "github_attestations"}, status="released",
        )
        other_rel = PdlcRelease(
            workspace_id=ws.id, app_id=other_app.id, commit_sha=COMMIT_OK,
            image_digest=DIGEST_OK, image_ref=f"ghcr.io/acme/other-api@{DIGEST_OK}",
            provenance_verified=True, status="released",
        )
        db.add_all([rel, other_rel])
        run_app = _seed_change_run(db, ws.id, app, users["admin"].id)
        run_other = _seed_change_run(db, ws.id, other_app, users["admin"].id)

        # Default PR opener fails closed when no GitHub App credential is configured (zero fake PR URLs!)
        with pytest.raises(GitOpsBridgeError, match="GitHub App"):
            open_gitops_promotion_pr(db, ws.id, app, envs[0], image_digest=DIGEST_OK, commit_sha=COMMIT_OK, release_id=rel.id)

        # GitOps overlay refuses secret_sync='cluster_agent'
        envs[0].bridge_config = {**envs[0].bridge_config, "secret_sync": "cluster_agent"}
        with pytest.raises(GitOpsBridgeError):
            render_gitops_overlay(app, envs[0], image_digest=DIGEST_OK)
        envs[0].bridge_config = {**envs[0].bridge_config, "secret_sync": SECRET_SYNC_EXTERNAL_SECRETS}

        # Grants: self-approved, wrong-env bound, and valid independent
        self_grant = create_grant(
            db, ws.id, subject_type=MODEL_SUBJECT_PROMO, subject_id=str(app.id),
            details={"pr_author_user_id": users["owner"].id, "env_name": "prod", "image_digest": DIGEST_OK},
        )
        grant_grant(self_grant, granted_by=f"user:{users['owner'].id}")

        wrong_env_grant = create_grant(
            db, ws.id, subject_type=MODEL_SUBJECT_PROMO, subject_id=str(app.id),
            details={"pr_author_user_id": users["admin"].id, "env_name": "stg", "image_digest": DIGEST_OK},
        )
        grant_grant(wrong_env_grant, granted_by=f"user:{users['owner'].id}")

        indep_grant = create_grant(
            db, ws.id, subject_type=MODEL_SUBJECT_PROMO, subject_id=str(app.id),
            details={"pr_author_user_id": users["admin"].id, "env_name": "prod", "image_digest": DIGEST_OK},
        )
        grant_grant(indep_grant, granted_by=f"user:{users['owner'].id}")

        ws_id, app_id, rel_id, other_rel_id = ws.id, app.id, rel.id, other_rel.id
        run_id, other_run_id = run_app.id, run_other.id
        owner = _user_snap(users["owner"])
        self_gid, wrong_gid, indep_gid = self_grant.id, wrong_env_grant.id, indep_grant.id
        db.commit()

    client = _make_client(ws_id, owner)

    # Preview accepts commit_sha and returns secret_mode + warnings + files
    prev = client.post(
        f"/api/v1/pdlc/apps/{app_id}/gitops/preview",
        json={"env_name": "prod", "image_digest": DIGEST_OK, "commit_sha": COMMIT_OK},
    )
    assert prev.status_code == 200
    assert prev.json()["secret_mode"] == SECRET_SYNC_EXTERNAL_SECRETS
    assert isinstance(prev.json()["warnings"], list) and prev.json()["files"]

    # Cross-app release_id rejected (404)
    assert client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_id), "release_id": str(other_rel_id), "approval_grant_id": indep_gid},
    ).status_code == 404

    # Missing source_run_id on prod rejected (400)
    assert client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "release_id": str(rel_id), "approval_grant_id": indep_gid},
    ).status_code == 400

    # Cross-app source_run_id rejected (403)
    assert client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(other_run_id), "release_id": str(rel_id), "approval_grant_id": indep_gid},
    ).status_code == 403

    # Wrong env_name bound grant rejected (403) & self-approval rejected (403)
    assert client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_id), "release_id": str(rel_id), "approval_grant_id": wrong_gid},
    ).status_code == 403
    assert client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_id), "release_id": str(rel_id), "approval_grant_id": self_gid},
    ).status_code == 403

    # Valid prod promotion with green scorecard & DI GitHub PR opener succeeds -> 201
    fake_pr = GitOpsPrResult(
        pr_url="https://github.com/acme/infra-gitops/pull/42", pr_number=42,
        branch="automatos/deploy/billing-api-prod-aaaaaaaaaaaa",
        commit_message=f"chore(deploy)\n\nAutomatos-Attestation-Digest: {DIGEST_OK}\nSigned-off-by: Bot <bot@automatos.app>\n",
        overlay_path="clusters/prod-k3s/prod/billing-api", files={},
    )
    with (
        patch("api.pdlc_environments.build_verification_scorecard", return_value={"is_verified_good": True}),
        patch("api.pdlc_environments.open_gitops_promotion_pr", return_value=fake_pr),
    ):
        r_prod = client.post(
            f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
            json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_id), "release_id": str(rel_id), "approval_grant_id": indep_gid},
        )
        assert r_prod.status_code == 201, r_prod.text
        promo_id = r_prod.json()["id"]
        assert r_prod.json()["status"] == PROMOTION_STATUS_PR_OPENED

        # Single-use ApprovalGrant replay rejected with 409 Conflict!
        r_replay = client.post(
            f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
            json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_id), "release_id": str(rel_id), "approval_grant_id": indep_gid},
        )
        assert r_replay.status_code == 409

    # GET /promotions returns canonical "promotions" key
    promos_resp = client.get(f"/api/v1/pdlc/apps/{app_id}/promotions")
    assert promos_resp.status_code == 200 and len(promos_resp.json()["promotions"]) == 1

    # Reconcile webhook: stale timestamp -> 401; valid timestamp + delivery dedup + monotonic guard
    body_live = json.dumps({
        "workspace_id": str(ws_id), "promotion_id": promo_id,
        "status": PROMOTION_STATUS_LIVE, "health_summary": {"summary": "2/2 ready"},
    }).encode("utf-8")
    now_ts = int(time.time())
    assert client.post("/api/v1/pdlc/gitops/reconcile-webhook", content=body_live, headers=_sign_reconcile(body_live, secret, now_ts - 999)).status_code == 401
    assert verify_reconcile_signature(body_live, _sign_reconcile(body_live, secret, now_ts)["X-Automatos-Signature-256"], str(now_ts)) is True

    headers_live = {**_sign_reconcile(body_live, secret, now_ts), "X-Automatos-Delivery-Id": "deliv-1"}
    r_live = client.post("/api/v1/pdlc/gitops/reconcile-webhook", content=body_live, headers=headers_live)
    assert r_live.status_code == 200 and r_live.json()["deduplicated"] is False
    # Duplicate delivery ID -> idempotent 200 deduplicated
    r_dup = client.post("/api/v1/pdlc/gitops/reconcile-webhook", content=body_live, headers=headers_live)
    assert r_dup.status_code == 200 and r_dup.json()["deduplicated"] is True

    # Backward transition live -> deploying rejected (409)
    body_back = json.dumps({"workspace_id": str(ws_id), "promotion_id": promo_id, "status": PROMOTION_STATUS_DEPLOYING}).encode("utf-8")
    assert client.post(
        "/api/v1/pdlc/gitops/reconcile-webhook", content=body_back,
        headers={**_sign_reconcile(body_back, secret, now_ts), "X-Automatos-Delivery-Id": "deliv-2"},
    ).status_code == 409

    # Explicit rollback live -> rolled_back succeeds, then rolled_back -> live rejected (409)
    body_rb = json.dumps({"workspace_id": str(ws_id), "promotion_id": promo_id, "status": PROMOTION_STATUS_ROLLED_BACK}).encode("utf-8")
    assert client.post(
        "/api/v1/pdlc/gitops/reconcile-webhook", content=body_rb,
        headers={**_sign_reconcile(body_rb, secret, now_ts), "X-Automatos-Delivery-Id": "deliv-3"},
    ).status_code == 200
    assert client.post(
        "/api/v1/pdlc/gitops/reconcile-webhook", content=body_live,
        headers={**_sign_reconcile(body_live, secret, now_ts), "X-Automatos-Delivery-Id": "deliv-4"},
    ).status_code == 409

    with SessionLocal() as db:
        actions = {row.action for row in db.query(AuditLog).filter(AuditLog.workspace_id == ws_id).all()}
        assert {"pdlc.promotion.started", "pdlc.gitops.reconciled"} <= actions


def test_us103_unconditional_provenance_and_put_environments_contract(monkeypatch):
    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        app = PdlcApp(
            workspace_id=ws.id, name="Cluster Svc", repository="acme/cluster-svc", folder=".",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/cluster-svc",
            deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        )
        db.add(app)
        db.flush()
        seed_default_environments_for_app(db, ws.id, app, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT)
        ws_id, app_id, owner = ws.id, app.id, _user_snap(users["owner"])
        db.commit()

    client = _make_client(ws_id, owner)

    # PUT accepts canonical { environments } and returns { environments }
    r_put = client.put(
        f"/api/v1/pdlc/apps/{app_id}/environments",
        json={"environments": [{"env_name": "dev", "guardrail_mode": "sandbox", "replicas": 1, "deploy_bridge_mode": "cluster_agent"}]},
    )
    assert r_put.status_code == 200 and len(r_put.json()["environments"]) == 1

    # Even on cluster_agent (non-gitops) dev stage, unattested digest fails closed (422)
    r_unatt = client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/dev/promote",
        json={"image_digest": "sha256:" + ("f" * 64), "commit_sha": COMMIT_OK},
    )
    assert r_unatt.status_code == 422

    # Independent approval lock blocks self-approval even under flexible workspace policy
    with SessionLocal() as db:
        app_row = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        apply_env_preset(db, ws_id, app_row, preset=ENV_PRESET_THREE_STAGE_K8S, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT)
        run = _seed_change_run(db, ws_id, app_row, owner.id)
        rel = PdlcRelease(
            workspace_id=ws_id, app_id=app_id, commit_sha=COMMIT_OK,
            image_digest=DIGEST_OK, image_ref=f"ghcr.io/acme/cluster-svc@{DIGEST_OK}", provenance_verified=True, status="released",
        )
        db.add(rel)
        grant = create_grant(
            db, ws_id, subject_type=MODEL_SUBJECT_PROMO, subject_id=str(app_id),
            details={"requested_by": owner.id, "env_name": "prod", "image_digest": DIGEST_OK},
        )
        grant_grant(grant, granted_by=f"user:{owner.id}")
        run_id, rel_id, gid = run.id, rel.id, grant.id
        db.commit()

    fake_caps = SimpleNamespace(**{**editions.current().__dict__, "independent_approval_lock": editions.LOCK_PRODUCTION_AND_SENSITIVE})
    monkeypatch.setattr(editions, "current", lambda: fake_caps)
    r_lock = client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_id), "release_id": str(rel_id), "approval_grant_id": gid},
    )
    assert r_lock.status_code == 403


def test_us103_real_github_pr_opener_mint_signature_and_ssrf_pinned_requests():
    from unittest.mock import AsyncMock
    import httpx
    from core.credentials.drivers.github_app import MintedGitHubToken
    from services.pdlc.gitops_bridge import _open_real_github_pr

    ws_id = uuid4()
    fake_cred = SimpleNamespace(id=77)
    fake_cfg = {
        "app_id": "12345",
        "installation_id": "67890",
        "private_key_pem": "-----BEGIN RSA PRIVATE KEY-----\nTEST\n-----END RSA PRIVATE KEY-----",
        "api_base_url": "https://api.github.com",
        "allowed_repositories": "acme/infra-gitops",
    }
    minted = MintedGitHubToken(
        token="ghs_minted_test_token_12345",
        expires_at=time.time() + 1800,
        repositories=("acme/infra-gitops",),
        permissions={"contents": "write", "pull_requests": "write"},
        api_base_url="https://api.github.com",
    )
    mint_mock = AsyncMock(return_value=minted)
    seen_calls: list[tuple[str, str]] = []

    async def _fake_github_request(method, url, token, *, json_body=None, transport=None):
        assert token == minted.token
        seen_calls.append((method, url))
        if method == "GET" and "/git/ref/heads/main" in url:
            return httpx.Response(200, json={"object": {"sha": "1" * 40}})
        if method == "POST" and "/git/refs" in url:
            return httpx.Response(201, json={"ref": "refs/heads/test"})
        if method == "GET" and "/contents/" in url:
            return httpx.Response(404, json={"message": "Not Found"})
        if method == "PUT" and "/contents/" in url:
            assert "Automatos-Attestation-Digest:" in json_body["message"]
            assert "Signed-off-by:" in json_body["message"]
            return httpx.Response(201, json={"content": {"sha": "2" * 40}})
        if method == "POST" and "/pulls" in url:
            return httpx.Response(201, json={"html_url": "https://github.com/acme/infra-gitops/pull/91", "number": 91})
        return httpx.Response(500, json={})

    payload = {
        "gitops_repository": "acme/infra-gitops",
        "gitops_branch": "main",
        "head_branch": "automatos/deploy/billing-prod-aaaaaaaaaaaa",
        "title": "chore(deploy): promote billing to prod @ aaaaaaaaaaaa",
        "commit_message": f"chore(deploy)\n\nAutomatos-Attestation-Digest: {DIGEST_OK}\nSigned-off-by: Bot <bot@automatos.app>\n",
        "overlay_path": "clusters/default/prod/billing",
        "files": {"clusters/default/prod/billing/kustomization.yaml": "kind: Kustomization\n"},
    }
    with (
        patch("services.pdlc.gitops_bridge.find_workspace_github_app", return_value=(fake_cred, fake_cfg)),
        patch("services.pdlc.gitops_bridge.mint_installation_token", mint_mock),
        patch("services.pdlc.gitops_bridge._github_request", side_effect=_fake_github_request),
    ):
        res = _open_real_github_pr(None, ws_id, payload)

    assert res.pr_number == 91 and res.pr_url == "https://github.com/acme/infra-gitops/pull/91"
    mint_mock.assert_awaited_once()
    kw = mint_mock.await_args.kwargs
    assert kw["app_id"] == "12345" and kw["installation_id"] == "67890"
    assert kw["repository"] == "acme/infra-gitops"
    assert kw["permissions"] == {"contents": "write", "pull_requests": "write"}
    assert kw["workspace_id"] == ws_id and kw["credential"] is fake_cred
    assert any(m == "POST" and "/pulls" in u for m, u in seen_calls)


def test_us103_monorepo_run_blueprint_binding_and_fallback_webhook_dedup(monkeypatch):
    from core.models.approval_grants import SUBJECT_PDLC_BLUEPRINT

    secret = "reconcile-fallback-secret"
    monkeypatch.setattr(config, "PDLC_GITOPS_RECONCILE_SECRET", secret)

    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        # Two monorepo apps sharing the SAME repository but different folders
        app_a = PdlcApp(
            workspace_id=ws.id, name="Mono A", repository="acme/mono", folder="apps/a",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/mono-a",
            deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        )
        app_b = PdlcApp(
            workspace_id=ws.id, name="Mono B", repository="acme/mono", folder="apps/b",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/mono-b",
            deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        )
        db.add_all([app_a, app_b])
        db.flush()
        seed_default_environments_for_app(db, ws.id, app_a, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT)
        seed_default_environments_for_app(db, ws.id, app_b, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT)
        run_a = _seed_change_run(db, ws.id, app_a, users["admin"].id)
        run_b = _seed_change_run(db, ws.id, app_b, users["admin"].id)
        rel_b = PdlcRelease(
            workspace_id=ws.id, app_id=app_b.id, commit_sha=COMMIT_OK,
            image_digest=DIGEST_OK, image_ref=f"ghcr.io/acme/mono-b@{DIGEST_OK}", provenance_verified=True, status="released",
        )
        db.add(rel_b)
        bp_id = uuid4()
        # Blueprint grant WITHOUT details.app_id -> rejected when replayed against app_b
        bp_no_app = create_grant(
            db, ws.id, subject_type=SUBJECT_PDLC_BLUEPRINT, subject_id=str(bp_id),
            details={"pr_author_user_id": users["admin"].id, "env_name": "prod"},
        )
        grant_grant(bp_no_app, granted_by=f"user:{users['owner'].id}", by_blueprint_approve=True)
        # Grant bound to details.blueprint_id -> rejected if request omits blueprint_id
        bp_required = create_grant(
            db, ws.id, subject_type=SUBJECT_PDLC_BLUEPRINT, subject_id=str(app_b.id),
            details={"pr_author_user_id": users["admin"].id, "app_id": str(app_b.id), "blueprint_id": str(bp_id)},
        )
        grant_grant(bp_required, granted_by=f"user:{users['owner'].id}", by_blueprint_approve=True)
        # Valid promo on dev for fallback dedup test
        dev_b = db.query(PdlcAppEnvironment).filter(PdlcAppEnvironment.app_id == app_b.id, PdlcAppEnvironment.env_name == "dev").one()
        promo = PdlcEnvironmentPromotion(
            workspace_id=ws.id, app_id=app_b.id, environment_id=dev_b.id,
            image_digest=DIGEST_OK, commit_sha=COMMIT_OK, status=PROMOTION_STATUS_PR_OPENED,
        )
        db.add(promo)
        db.flush()
        ws_id, app_b_id, run_a_id, run_b_id, rel_b_id = ws.id, app_b.id, run_a.id, run_b.id, rel_b.id
        bp_no_app_gid, bp_req_gid, promo_id = bp_no_app.id, bp_required.id, promo.id
        owner = _user_snap(users["owner"])
        db.commit()

    client = _make_client(ws_id, owner)
    # 1. Monorepo app_a run cannot promote app_b even though repo == 'acme/mono'
    assert client.post(
        f"/api/v1/pdlc/apps/{app_b_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_a_id), "release_id": str(rel_b_id), "approval_grant_id": bp_req_gid, "blueprint_id": str(bp_id)},
    ).status_code == 403
    # 2. Blueprint grant missing details.app_id rejected (403)
    assert client.post(
        f"/api/v1/pdlc/apps/{app_b_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_b_id), "release_id": str(rel_b_id), "approval_grant_id": bp_no_app_gid, "blueprint_id": str(bp_id)},
    ).status_code == 403
    # 3. Grant with details.blueprint_id rejected when request omits blueprint_id (403)
    assert client.post(
        f"/api/v1/pdlc/apps/{app_b_id}/environments/prod/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_b_id), "release_id": str(rel_b_id), "approval_grant_id": bp_req_gid},
    ).status_code == 403
    # 4. Reconcile webhook without X-Automatos-Delivery-Id still deduplicates via ts+sha256 fallback
    body = json.dumps({"workspace_id": str(ws_id), "promotion_id": str(promo_id), "status": PROMOTION_STATUS_LIVE}).encode("utf-8")
    hdrs = _sign_reconcile(body, secret, int(time.time()))
    r1 = client.post("/api/v1/pdlc/gitops/reconcile-webhook", content=body, headers=hdrs)
    assert r1.status_code == 200 and r1.json()["deduplicated"] is False
    r2 = client.post("/api/v1/pdlc/gitops/reconcile-webhook", content=body, headers=hdrs)
    assert r2.status_code == 200 and r2.json()["deduplicated"] is True
