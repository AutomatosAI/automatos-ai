"""PRD-326 Wave 2B (US-204, US-206): Cluster Agent control-plane lifecycle, promotion wiring,
migration idempotency, and Auto tool ``platform_pdlc_list_clusters`` tests.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect as sa_inspect, text

from api.pdlc_clusters import router as pdlc_clusters_router
from api.pdlc_environments import router as pdlc_envs_router
from config import config
from consumers.chatbot.auto import _PLATFORM_KEYWORDS
from consumers.chatbot.intent_classifier import SmartIntentClassifier
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.core import User
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_clusters import (
    CLUSTER_JOB_STATUS_EXPIRED,
    CLUSTER_JOB_STATUS_ROLLED_BACK,
    CLUSTER_JOB_STATUS_SUCCEEDED,
    CLUSTER_JOB_TYPE_DEPLOY,
    CLUSTER_STATUS_ONLINE,
    CLUSTER_STATUS_REVOKED,
    PdlcClusterAgent,
    PdlcClusterJob,
)
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    ENV_PRESET_THREE_STAGE_K8S,
    PROMOTION_STATUS_LIVE,
    PdlcEnvironmentPromotion,
)
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.security.server_key_excluded import A_PERSON_ONLY, EXCLUDED
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.driver_aware_actions import DRIVER_AWARE_ACTIONS
from modules.tools.discovery.handlers_pdlc_concierge import PDLC_CONCIERGE_HANDLERS
from modules.tools.discovery.room_reads import ALLOWED_IN_A_ROOM
from services.pdlc.cluster_agent_service import enqueue_cluster_job
from services.pdlc.cluster_job_signer import canonical_pop_message, verify_job_envelope_signature
from services.pdlc.env_presets import apply_env_preset
from services.pdlc.timeline import build_change_timeline

DIGEST_OK = "sha256:" + ("a" * 64)
COMMIT_OK = "c" * 40


def _gen_agent_keys():
    ed_priv = ed25519.Ed25519PrivateKey.generate()
    x_priv = x25519.X25519PrivateKey.generate()
    ed_pub_b64 = base64.b64encode(ed_priv.public_key().public_bytes_raw()).decode("ascii")
    x_pub_b64 = base64.b64encode(x_priv.public_key().public_bytes_raw()).decode("ascii")
    return ed_priv, ed_pub_b64, x_priv, x_pub_b64


def _pop_headers(
    ed_priv: ed25519.Ed25519PrivateKey, poll_cred: str, method: str, path: str, raw_body: bytes, *, ts: int | None = None,
) -> dict[str, str]:
    ts_str = str(int(time.time()) if ts is None else ts)
    msg = canonical_pop_message(method, path, ts_str, raw_body)
    sig_b64 = base64.b64encode(ed_priv.sign(msg)).decode("ascii")
    return {
        "Authorization": f"Bearer {poll_cred}",
        "X-Automatos-Timestamp": ts_str,
        "X-Automatos-Pop-Signature": sig_b64,
        "Content-Type": "application/json",
    }


def _seed_ws_and_users(db):
    ws = Workspace(id=uuid4(), name=f"W2B WS {uuid4().hex[:6]}", slug=f"w2b-{uuid4().hex[:8]}", settings={})
    db.add(ws)
    db.flush()
    users = {}
    for role in ("owner", "admin", "viewer"):
        uid = uuid4().hex[:8]
        u = User(username=f"{role}_{uid}", clerk_user_id=f"clk_{role}_{uid}", email=f"{role}_{uid}@example.test", name=role.title())
        db.add(u)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=u.id, role=role))
        users[role] = SimpleNamespace(id=u.id, clerk_user_id=u.clerk_user_id, email=u.email, name=u.name)
    db.flush()
    return ws.id, users


def _make_client(ws_id: UUID, user: SimpleNamespace | None) -> TestClient:
    app = FastAPI()
    app.include_router(pdlc_clusters_router)
    app.include_router(pdlc_envs_router)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    if user is not None:
        async def _override_ctx():
            return RequestContext(
                workspace_id=ws_id,
                user=UserContext(id=str(user.clerk_user_id), clerk_user_id=user.clerk_user_id, email=user.email),
                auth_type="clerk",
            )
        app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    return TestClient(app)


def _seed_cluster_app_and_run(db, ws_id: UUID, owner_id: int, cluster_slug: str):
    app = PdlcApp(
        workspace_id=ws_id, name="acme-factory", repository="acme/factory",
        default_branch="main", image_repository="ghcr.io/acme/factory",
        provenance_mode="github_attestations", env_preset=ENV_PRESET_THREE_STAGE_K8S,
        deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
    )
    db.add(app)
    db.flush()
    apply_env_preset(
        db, ws_id, app, preset=ENV_PRESET_THREE_STAGE_K8S,
        deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        bridge_config={"cluster_slug": cluster_slug, "secret_sync": "cluster_agent"},
        actor_id=owner_id,
    )
    defn = WorkflowDefinition(workspace_id=ws_id, name="take-ticket-to-merge", title="Take Ticket", latest_version=1)
    db.add(defn)
    db.flush()
    db.add(WorkflowVersion(definition_id=defn.id, version=1, source="name: take-ticket-to-merge\nsteps: []\n", digest="1" * 64))
    db.flush()
    run = WorkflowRun(
        workspace_id=ws_id, definition_id=defn.id, version=1,
        title="Ship feature via cluster agent", about="Cluster agent rollout", state="running", started_by=owner_id,
        facts={"app_id": str(app.id), "repo": app.repository},
        record={"steps": {"final-head": {"state": "done", "answer": {"commit": COMMIT_OK}}}},
    )
    db.add(run)
    rel = PdlcRelease(
        workspace_id=ws_id, app_id=app.id, commit_sha=COMMIT_OK,
        image_digest=DIGEST_OK, image_ref=f"ghcr.io/acme/factory@{DIGEST_OK}", provenance_verified=True, status="released",
    )
    db.add(rel)
    db.flush()
    return app.id, run.id, rel.id


def test_us204_migration_idempotent_under_create_all():
    mig_path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd326_w2b_cluster_agents_20261230.py"
    spec = importlib.util.spec_from_file_location("prd326_w2b_mig_check", mig_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.revision == "prd326_w2b_cluster_agents_20261230"
    assert mod.down_revision == "prd326_w2a_automation_blueprints_20261230"

    engine = create_engine(config.DATABASE_URL)
    schema = f"t_prd326_w2b_{uuid4().hex[:10]}"
    try:
        with engine.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA {schema}"))
            conn.execute(text(f"SET LOCAL search_path TO {schema}"))
            conn.execute(text("CREATE TABLE workspaces (id UUID PRIMARY KEY)"))
            conn.execute(text("CREATE TABLE pdlc_environment_promotions (id UUID PRIMARY KEY)"))

        def _run(step: str) -> None:
            from alembic.migration import MigrationContext
            from alembic.operations import Operations

            with engine.begin() as conn:
                conn.execute(text(f"SET LOCAL search_path TO {schema}"))
                ctx = MigrationContext.configure(conn)
                with Operations.context(ctx):
                    getattr(mod, step)()

        _run("upgrade")
        _run("upgrade")  # idempotent under pre-existing tables/indexes
        with engine.begin() as conn:
            conn.execute(text(f"SET LOCAL search_path TO {schema}"))
            tables = set(sa_inspect(conn).get_table_names())
            assert {"pdlc_cluster_agents", "pdlc_cluster_jobs"} <= tables
        _run("downgrade")
        _run("upgrade")
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
        engine.dispose()


def _bootstrap_and_register_primary(admin_client: TestClient, anon_client: TestClient, ws_id: UUID):
    ed_priv, ed_pub, _x_priv, x_pub = _gen_agent_keys()
    r_boot = admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={
            "name": "Primary k3s", "cluster_slug": "k3s-primary",
            "allowed_namespaces": ["acme-factory-dev", "acme-factory-stg", "acme-factory-prod"],
            "sandbox_namespace": "automatos-sandbox",
            "managed_secret_names": ["acme-factory-dev-webhook-secret", "acme-factory-prod-webhook-secret"],
        },
    )
    assert r_boot.status_code == 201, r_boot.text
    boot = r_boot.json()
    boot_token, cluster_id = boot["bootstrap_token"], boot["cluster"]["id"]
    assert "helm install automatos-agent-k3s-primary" in boot["helm_install_command"]
    assert "--set-string bootstrapToken=" in boot["helm_install_command"]
    assert "auth.bootstrapToken" not in boot["helm_install_command"]
    assert "bootstrap_token_hash" not in boot["cluster"]
    with SessionLocal() as db:
        agent_row = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == UUID(cluster_id)).one()
        assert agent_row.bootstrap_token_hash and agent_row.bootstrap_token_hash != boot_token
        audits = db.query(AuditLog).filter(AuditLog.workspace_id == ws_id, AuditLog.action == "pdlc.cluster.bootstrap_created").all()
        assert len(audits) == 1 and boot_token not in json.dumps(audits[0].details)
    r_reg = anon_client.post(
        "/api/v1/pdlc/clusters/register",
        json={"bootstrap_token": boot_token, "agent_public_key_ed25519": ed_pub, "secret_encryption_public_key_x25519": x_pub, "agent_version": "0.1.0"},
    )
    assert r_reg.status_code == 200, r_reg.text
    reg = r_reg.json()
    assert reg["cluster"]["status"] == CLUSTER_STATUS_ONLINE and reg["key_id"].startswith("k1-")
    assert reg["allowed_namespaces"] == ["acme-factory-dev", "acme-factory-stg", "acme-factory-prod"]
    assert reg["managed_secret_names"] == ["acme-factory-dev-webhook-secret", "acme-factory-prod-webhook-secret"]
    assert reg["control_plane_kid"].startswith("cp-")
    with SessionLocal() as db:
        agent_row = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == UUID(cluster_id)).one()
        assert agent_row.bootstrap_token_consumed_at is not None and agent_row.bootstrap_token_hash is None
        assert agent_row.poll_credential_hash and agent_row.poll_credential_hash != reg["poll_credential"]
    return cluster_id, reg, ed_priv


def test_us204_full_control_plane_promotion_poll_report_and_timeline():
    with SessionLocal() as db:
        ws_id, users = _seed_ws_and_users(db)
        db.commit()
    admin_client, anon_client = _make_client(ws_id, users["owner"]), _make_client(ws_id, None)
    cluster_id, reg, ed_priv = _bootstrap_and_register_primary(admin_client, anon_client, ws_id)
    poll_cred, cp_pub = reg["poll_credential"], reg["control_plane_public_key_ed25519"]
    with SessionLocal() as db:
        app_id, run_id, rel_id = _seed_cluster_app_and_run(db, ws_id, users["owner"].id, "k3s-primary")
        db.commit()
    r_promo = admin_client.post(
        f"/api/v1/pdlc/apps/{app_id}/environments/dev/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "source_run_id": str(run_id), "release_id": str(rel_id)},
    )
    assert r_promo.status_code == 201 and r_promo.json()["cluster_job_id"] and r_promo.json()["status"] == "deploying"
    promo = r_promo.json()
    jobs_payload = admin_client.get(f"/api/v1/pdlc/clusters/{cluster_id}/jobs").json()["jobs"]
    assert len(jobs_payload) == 1 and "signed_envelope" not in jobs_payload[0]

    poll_path = f"/api/v1/pdlc/clusters/{cluster_id}/poll"
    poll_body = json.dumps({"max_jobs": 5, "agent_version": "0.1.0"}).encode("utf-8")
    leased = anon_client.post(poll_path, content=poll_body, headers=_pop_headers(ed_priv, poll_cred, "POST", poll_path, poll_body)).json()["jobs"]
    assert len(leased) == 1 and verify_job_envelope_signature(leased[0]["signed_envelope"], cp_pub) is True
    job_id, env = leased[0]["id"], leased[0]["signed_envelope"]
    assert env["kid"] == reg["key_id"] and env["control_plane_kid"] == reg["control_plane_kid"] and len(env["nonce"]) == 64
    p = env["payload"]
    assert p["deployment_name"] == "acme-factory" and p["expected_digest"] == DIGEST_OK and p["image"].endswith(f"@{DIGEST_OK}")
    assert p["configmap_manifest"]["kind"] == "ConfigMap" and p["configmap_manifest"]["metadata"]["name"] == "acme-factory-config"
    sc = p["manifest"]["spec"]["template"]["spec"]["containers"][0]["securityContext"]
    assert sc["runAsNonRoot"] is True and sc["readOnlyRootFilesystem"] is True and sc["allowPrivilegeEscalation"] is False
    assert "ALL" in sc["capabilities"]["drop"]

    rep_path = f"/api/v1/pdlc/clusters/{cluster_id}/jobs/{job_id}/report"
    for rep_status, summary in (("running", {"summary": "Rolling out 0/1"}), ("succeeded", {"summary": "1/1 ready · emails suppressed"})):
        rep_body = json.dumps({"status": rep_status, "result_summary": summary}).encode("utf-8")
        assert anon_client.post(rep_path, content=rep_body, headers=_pop_headers(ed_priv, poll_cred, "POST", rep_path, rep_body)).status_code == 200
    with SessionLocal() as db:
        job_row = db.query(PdlcClusterJob).filter(PdlcClusterJob.id == UUID(job_id)).one()
        assert job_row.status == CLUSTER_JOB_STATUS_SUCCEEDED and job_row.signed_envelope == {"purged": True, "job_type": CLUSTER_JOB_TYPE_DEPLOY, "kid": reg["key_id"], "digest": env["digest"]}
        assert db.query(PdlcEnvironmentPromotion).filter(PdlcEnvironmentPromotion.id == UUID(promo["id"])).one().status == PROMOTION_STATUS_LIVE
        tl = build_change_timeline(db, ws_id, db.query(WorkflowRun).filter(WorkflowRun.id == run_id).one())
        assert tl["deploy_bridge"]["cluster_agent_id"] == cluster_id
        assert next(s for s in tl["stages"] if s["key"] == "dev")["status"] == "completed"


def _seed_edge_cluster_and_job(admin_client: TestClient, anon_client: TestClient, ws_id: UUID):
    ed1, ed1_pub, _x1, x1_pub = _gen_agent_keys()
    r_boot = admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={"name": "Edge k3s", "cluster_slug": "k3s-edge", "allowed_namespaces": ["edge-dev", "edge-prod"]},
    )
    boot_token, cluster_id = r_boot.json()["bootstrap_token"], r_boot.json()["cluster"]["id"]
    reg = anon_client.post(
        "/api/v1/pdlc/clusters/register",
        json={"bootstrap_token": boot_token, "agent_public_key_ed25519": ed1_pub, "secret_encryption_public_key_x25519": x1_pub},
    ).json()
    with SessionLocal() as db:
        agent = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == UUID(cluster_id)).one()
        queued = enqueue_cluster_job(
            db, ws_id, agent=agent, job_type=CLUSTER_JOB_TYPE_DEPLOY, target_namespace="edge-dev",
            payload={"image_ref": f"ghcr.io/acme/app@{DIGEST_OK}", "provenance_verified": True},
        )
        queued_id = queued.id
        db.commit()
    return cluster_id, reg["poll_credential"], ed1, queued_id


def test_us204_key_rotation_rollback_and_revocation():
    with SessionLocal() as db:
        ws_id, users = _seed_ws_and_users(db)
        db.commit()
    admin_client, anon_client = _make_client(ws_id, users["owner"]), _make_client(ws_id, None)
    cluster_id, poll_cred_1, ed1, queued_id = _seed_edge_cluster_and_job(admin_client, anon_client, ws_id)
    ed2, ed2_pub, _x2, x2_pub = _gen_agent_keys()

    # Human-admin rotation WITHOUT new public keys sets rotation_requested without locking out the live agent!
    rot_path = f"/api/v1/pdlc/clusters/{cluster_id}/rotate-keys"
    r_req = admin_client.post(rot_path, json={})
    assert r_req.status_code == 200 and r_req.json()["rotation_requested"] is True
    assert "poll_credential" not in r_req.json() and r_req.json()["cluster"]["rotation_requested"] is True

    # Live agent can still poll with poll_cred_1 + ed1, sees rotate_keys_requested=True, and leases queued job!
    poll_path, poll_body = f"/api/v1/pdlc/clusters/{cluster_id}/poll", b"{}"
    r_poll = anon_client.post(poll_path, content=poll_body, headers=_pop_headers(ed1, poll_cred_1, "POST", poll_path, poll_body))
    assert r_poll.status_code == 200 and r_poll.json()["rotate_keys_requested"] is True
    assert r_poll.json()["jobs"][0]["id"] == str(queued_id)

    # Agent performs PoP-signed key rotation with fresh keys -> clears rotation_requested & keeps bounded overlap
    rot_body = json.dumps({"agent_public_key_ed25519": ed2_pub, "secret_encryption_public_key_x25519": x2_pub}).encode("utf-8")
    rot = anon_client.post(rot_path, content=rot_body, headers=_pop_headers(ed1, poll_cred_1, "POST", rot_path, rot_body)).json()
    assert rot["key_id"].startswith("k2-") and rot["poll_credential"] != poll_cred_1
    assert rot["cluster"]["rotation_requested"] is False
    poll_cred_2 = rot["poll_credential"]

    # Overlap window: old cred + old key still succeeds BEFORE new cred is used, and NEVER leaks into capabilities
    assert all(isinstance(c, str) for c in rot["cluster"]["capabilities"])
    assert anon_client.post(poll_path, content=poll_body, headers=_pop_headers(ed1, poll_cred_1, "POST", poll_path, poll_body)).status_code == 200
    # First authenticated request with NEW cred + key immediately clears overlap -> old cred now fails 401!
    rep_path = f"/api/v1/pdlc/clusters/{cluster_id}/jobs/{queued_id}/report"
    rep_body = json.dumps({"status": "rolled_back", "summary": {"reason": "readiness_timeout"}}).encode("utf-8")
    assert anon_client.post(rep_path, content=rep_body, headers=_pop_headers(ed2, poll_cred_2, "POST", rep_path, rep_body)).status_code == 200
    assert anon_client.post(poll_path, content=poll_body, headers=_pop_headers(ed1, poll_cred_1, "POST", poll_path, poll_body)).status_code == 401

    with SessionLocal() as db:
        agent = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == UUID(cluster_id)).one()
        pending_id = enqueue_cluster_job(
            db, ws_id, agent=agent, job_type=CLUSTER_JOB_TYPE_DEPLOY, target_namespace="edge-prod",
            payload={"image_ref": f"ghcr.io/acme/app@{DIGEST_OK}", "provenance_verified": True},
        ).id
        db.commit()
    assert admin_client.post(f"/api/v1/pdlc/clusters/{cluster_id}/revoke").json()["cluster"]["status"] == CLUSTER_STATUS_REVOKED
    assert anon_client.post(poll_path, content=poll_body, headers=_pop_headers(ed2, poll_cred_2, "POST", poll_path, poll_body)).status_code == 401
    with SessionLocal() as db:
        pjob = db.query(PdlcClusterJob).filter(PdlcClusterJob.id == pending_id).one()
        rjob = db.query(PdlcClusterJob).filter(PdlcClusterJob.id == queued_id).one()
        assert pjob.status == CLUSTER_JOB_STATUS_EXPIRED and pjob.signed_envelope.get("purged") is True
        assert rjob.status == CLUSTER_JOB_STATUS_ROLLED_BACK and rjob.signed_envelope.get("purged") is True


def test_us206_auto_tool_platform_pdlc_list_clusters_registered_and_executes():
    registry = get_action_registry()
    defn = registry.get("platform_pdlc_list_clusters")
    assert defn is not None
    assert defn.permission_level == "read" and defn.admin_only is False and defn.super_admin_only is False
    assert EXCLUDED["platform_pdlc_list_clusters"] == A_PERSON_ONLY
    assert "platform_pdlc_list_clusters" in ALLOWED_IN_A_ROOM
    assert "platform_pdlc_list_clusters" in DRIVER_AWARE_ACTIONS
    assert "platform_pdlc_list_clusters" in _PLATFORM_KEYWORDS
    hints = SmartIntentClassifier()._get_platform_tool_hints("list connected cluster agents for pdlc")
    assert "platform_pdlc_list_clusters" in hints

    with SessionLocal() as db:
        ws_id, users = _seed_ws_and_users(db)
        db.commit()
    admin_client = _make_client(ws_id, users["owner"])
    admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={"name": "Auto Tool Cluster", "cluster_slug": "k3s-auto", "allowed_namespaces": ["app-dev"]},
    )
    with SessionLocal() as db:
        res = asyncio.run(PDLC_CONCIERGE_HANDLERS["platform_pdlc_list_clusters"](
            db, ws_id, {"_driving_user_id": users["viewer"].id},
        ))
        assert res["success"] is True and res["total"] == 1
        assert res["clusters"][0]["cluster_slug"] == "k3s-auto"
        assert "bootstrap_token_hash" not in res["clusters"][0]


def test_us204_rebootstrap_recovery_and_reaper_registration():
    from core.jobs.registry import kind_of
    from services import scheduler_boot
    from services.pdlc import cluster_job_reaper

    assert kind_of(cluster_job_reaper.REAP_CLUSTER_JOBS_KIND) is not None
    assert (None, "ClusterJobReaperScheduler", "services.pdlc.cluster_job_reaper", "get_cluster_job_reaper_scheduler") in scheduler_boot._BEFORE_SCHEDULED_TASKS

    with SessionLocal() as db:
        ws_id, users = _seed_ws_and_users(db)
        db.commit()
    admin_client, anon_client = _make_client(ws_id, users["owner"]), _make_client(ws_id, None)
    r1 = admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={"name": "Recover k3s", "cluster_slug": "k3s-recover", "allowed_namespaces": ["app-dev"]},
    )
    assert r1.status_code == 201
    # Rebootstrap while pending_registration succeeds with a fresh token on the same cluster row
    r2 = admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={"name": "Recover k3s v2", "cluster_slug": "k3s-recover", "allowed_namespaces": ["app-dev", "app-stg"]},
    )
    assert r2.status_code == 201 and r2.json()["cluster"]["id"] == r1.json()["cluster"]["id"]
    assert r2.json()["bootstrap_token"] != r1.json()["bootstrap_token"]
    _ed, ed_pub, _x, x_pub = _gen_agent_keys()
    # Old bootstrap token is invalidated; new token registers cleanly
    assert anon_client.post(
        "/api/v1/pdlc/clusters/register",
        json={"bootstrap_token": r1.json()["bootstrap_token"], "agent_public_key_ed25519": ed_pub, "secret_encryption_public_key_x25519": x_pub},
    ).status_code == 401
    assert anon_client.post(
        "/api/v1/pdlc/clusters/register",
        json={"bootstrap_token": r2.json()["bootstrap_token"], "agent_public_key_ed25519": ed_pub, "secret_encryption_public_key_x25519": x_pub},
    ).status_code == 200
    # Once online or revoked, rebootstrap fails 409
    assert admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={"name": "Online Blocked", "cluster_slug": "k3s-recover", "allowed_namespaces": ["app-dev"]},
    ).status_code == 409
    admin_client.post(f"/api/v1/pdlc/clusters/{r1.json()['cluster']['id']}/revoke")
    assert admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={"name": "Revoked Blocked", "cluster_slug": "k3s-recover", "allowed_namespaces": ["app-dev"]},
    ).status_code == 409
