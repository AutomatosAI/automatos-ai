"""PRD-326 Wave 2B (US-204): Cluster Agent cryptographic & security boundary tests.

Proves:
- Single-use ``bootstrap_token`` rejects replay and expiry (401/409).
- Ed25519 PoP request signing rejects missing/wrong/expired credentials, stale timestamps
  (±60s), tampered bodies, and wrong keys.
- Namespace & ``managed_secret_names`` allowlists block ``kube-system``, wildcards,
  ``automatos-agent-identity``, and ``sh.helm.release.*``.
- ``X25519`` sealed-box secret sync encrypts per-env secrets with zero plaintext in DB,
  authenticates AAD/ciphertext, and purges ciphertext immediately on completion OR expiry.
- SaaS edition fails closed if ``PDLC_CLUSTER_SIGNING_PRIVATE_KEY_B64`` is unset, and
  job envelope TTL is strictly capped at ``<= 300s``.
- Cross-workspace tenant isolation holds on all human & machine endpoints.
"""

from __future__ import annotations

import base64
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.pdlc_clusters import router as pdlc_clusters_router
from api.pdlc_environments import router as pdlc_envs_router
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.core import User
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_blueprints import SECRET_DELIVERY_CLUSTER_AGENT
from core.models.pdlc_clusters import (
    CLUSTER_JOB_STATUS_EXPIRED,
    CLUSTER_JOB_STATUS_RUNNING,
    CLUSTER_JOB_TYPE_DEPLOY,
    CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK,
    CLUSTER_JOB_TYPE_SYNC_SECRET,
    PdlcClusterAgent,
    PdlcClusterJob,
)
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    ENV_PRESET_THREE_STAGE_K8S,
    ENV_STATUS_LIVE,
    PROMOTION_STATUS_DEPLOYING,
    PROMOTION_STATUS_FAILED,
    PROMOTION_STATUS_LIVE,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.models.pdlc_releases import PdlcRelease
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from services.pdlc.cluster_agent_service import (
    ClusterAgentError,
    enqueue_cluster_job,
    enqueue_promotion_deploy_job,
    poll_cluster_jobs,
    report_cluster_job,
    sweep_expired_cluster_jobs,
)
from services.pdlc.cluster_job_signer import (
    ClusterCryptoError,
    canonical_pop_message,
    control_plane_public_key_and_kid,
    open_sealed_secret,
    resolve_control_plane_signing_key,
    sign_job_envelope,
)
from services.pdlc.env_presets import apply_env_preset
from services.pdlc.secret_bridge import SecretBridgeError, dispatch_secret_sync

DIGEST_OK = "sha256:" + ("d" * 64)
COMMIT_OK = "e" * 40


def _gen_keys():
    ed_priv = ed25519.Ed25519PrivateKey.generate()
    x_priv = x25519.X25519PrivateKey.generate()
    return (
        ed_priv,
        base64.b64encode(ed_priv.public_key().public_bytes_raw()).decode("ascii"),
        x_priv,
        base64.b64encode(x_priv.public_key().public_bytes_raw()).decode("ascii"),
    )


def _pop_headers(ed_priv, poll_cred: str, method: str, path: str, body: bytes, *, ts: int | None = None) -> dict[str, str]:
    ts_str = str(int(time.time()) if ts is None else ts)
    sig = base64.b64encode(ed_priv.sign(canonical_pop_message(method, path, ts_str, body))).decode("ascii")
    return {
        "Authorization": f"Bearer {poll_cred}",
        "X-Automatos-Timestamp": ts_str,
        "X-Automatos-Pop-Signature": sig,
        "Content-Type": "application/json",
    }


def _seed_ws(db):
    ws = Workspace(id=uuid4(), name=f"Sec WS {uuid4().hex[:6]}", slug=f"sec-{uuid4().hex[:8]}", settings={})
    db.add(ws)
    db.flush()
    uid = uuid4().hex[:8]
    u = User(username=f"owner_{uid}", clerk_user_id=f"clk_sec_{uid}", email=f"sec_{uid}@example.test", name="Owner")
    db.add(u)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=u.id, role="owner"))
    db.flush()
    return ws.id, SimpleNamespace(id=u.id, clerk_user_id=u.clerk_user_id, email=u.email)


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


def _bootstrap_and_register(admin_client: TestClient, anon_client: TestClient, slug: str = "sec-k3s"):
    ed_priv, ed_pub, x_priv, x_pub = _gen_keys()
    r_boot = admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={
            "name": "Sec Cluster",
            "cluster_slug": slug,
            "allowed_namespaces": ["acme-dev", "acme-prod"],
            "sandbox_namespace": "automatos-sandbox",
            "managed_secret_names": ["acme-app-webhook-secret"],
        },
    )
    assert r_boot.status_code == 201, r_boot.text
    boot_token = r_boot.json()["bootstrap_token"]
    cluster_id = r_boot.json()["cluster"]["id"]
    r_reg = anon_client.post(
        "/api/v1/pdlc/clusters/register",
        json={"bootstrap_token": boot_token, "agent_public_key_ed25519": ed_pub, "secret_encryption_public_key_x25519": x_pub},
    )
    assert r_reg.status_code == 200, r_reg.text
    return cluster_id, boot_token, r_reg.json()["poll_credential"], ed_priv, ed_pub, x_priv, x_pub


def test_us204_bootstrap_token_single_use_and_expiry():
    with SessionLocal() as db:
        ws_id, owner = _seed_ws(db)
        db.commit()
    admin_client = _make_client(ws_id, owner)
    anon_client = _make_client(ws_id, None)
    _cid, boot_token, _poll, _ed, ed_pub, _x, x_pub = _bootstrap_and_register(admin_client, anon_client, "single-use")

    # Second registration with identical bootstrap token MUST fail 401 or 409
    r_replay = anon_client.post(
        "/api/v1/pdlc/clusters/register",
        json={"bootstrap_token": boot_token, "agent_public_key_ed25519": ed_pub, "secret_encryption_public_key_x25519": x_pub},
    )
    assert r_replay.status_code in (401, 409)

    # Expired bootstrap token fails 401
    r_boot2 = admin_client.post(
        "/api/v1/pdlc/clusters/bootstrap-token",
        json={"name": "Expired", "cluster_slug": "expired-k3s", "allowed_namespaces": ["app-dev"]},
    )
    exp_token = r_boot2.json()["bootstrap_token"]
    exp_id = UUID(r_boot2.json()["cluster"]["id"])
    with SessionLocal() as db:
        row = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == exp_id).one()
        row.bootstrap_token_expires_at = datetime.now(timezone.utc) - timedelta(seconds=10)
        db.commit()
    r_exp = anon_client.post(
        "/api/v1/pdlc/clusters/register",
        json={"bootstrap_token": exp_token, "agent_public_key_ed25519": ed_pub, "secret_encryption_public_key_x25519": x_pub},
    )
    assert r_exp.status_code == 401


def test_us204_pop_signature_skew_tamper_and_expired_poll_cred_rejected():
    with SessionLocal() as db:
        ws_id, owner = _seed_ws(db)
        db.commit()
    admin_client = _make_client(ws_id, owner)
    anon_client = _make_client(ws_id, None)
    cluster_id, _bt, poll_cred, ed_priv, _ed_pub, _x, _xp = _bootstrap_and_register(admin_client, anon_client, "pop-check")
    poll_path = f"/api/v1/pdlc/clusters/{cluster_id}/poll"
    body = b'{"max_jobs": 2}'

    # Missing signature header
    assert anon_client.post(poll_path, content=body, headers={"Authorization": f"Bearer {poll_cred}"}).status_code == 401
    # Wrong bearer credential
    assert anon_client.post(poll_path, content=body, headers=_pop_headers(ed_priv, "amca_poll_wrong", "POST", poll_path, body)).status_code == 401
    # Stale timestamp (> 60s skew) and non-finite NaN/Inf timestamps
    assert anon_client.post(
        poll_path, content=body, headers=_pop_headers(ed_priv, poll_cred, "POST", poll_path, body, ts=int(time.time()) - 120),
    ).status_code == 401
    for bad_ts in ("nan", "inf", "-inf"):
        bad_hdrs = {**_pop_headers(ed_priv, poll_cred, "POST", poll_path, body), "X-Automatos-Timestamp": bad_ts}
        assert anon_client.post(poll_path, content=body, headers=bad_hdrs).status_code == 401
    # Tampered body after signing
    hdrs = _pop_headers(ed_priv, poll_cred, "POST", poll_path, body)
    assert anon_client.post(poll_path, content=b'{"max_jobs": 9}', headers=hdrs).status_code == 401
    # Wrong Ed25519 key
    other_ed, _, _, _ = _gen_keys()
    assert anon_client.post(poll_path, content=body, headers=_pop_headers(other_ed, poll_cred, "POST", poll_path, body)).status_code == 401

    # Expired poll credential
    with SessionLocal() as db:
        row = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == UUID(cluster_id)).one()
        row.poll_credential_expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        db.commit()
    assert anon_client.post(poll_path, content=body, headers=_pop_headers(ed_priv, poll_cred, "POST", poll_path, body)).status_code == 401


def test_us204_allowlists_forbidden_secrets_namespaces_and_digests():
    with SessionLocal() as db:
        ws_id, owner = _seed_ws(db)
        db.commit()
    admin_client = _make_client(ws_id, owner)
    anon_client = _make_client(ws_id, None)

    # kube-system, empty namespaces, wildcard secrets, identity/helm secrets all rejected
    for bad in (
        {"name": "Bad1", "cluster_slug": "bad-1", "allowed_namespaces": ["kube-system"]},
        {"name": "Bad2", "cluster_slug": "bad-2", "allowed_namespaces": ["app-dev"], "managed_secret_names": ["*"]},
        {"name": "Bad3", "cluster_slug": "bad-3", "allowed_namespaces": ["app-dev"], "managed_secret_names": ["automatos-agent-identity"]},
        {"name": "Bad4", "cluster_slug": "bad-4", "allowed_namespaces": ["app-dev"], "managed_secret_names": ["sh.helm.release.v1.agent"]},
        {"name": "Bad5", "cluster_slug": "bad-5", "allowed_namespaces": ["app-dev"], "sandbox_namespace": "app-dev"},
    ):
        assert admin_client.post("/api/v1/pdlc/clusters/bootstrap-token", json=bad).status_code == 400

    cluster_id, _bt, _pc, _ed, _ep, _x, _xp = _bootstrap_and_register(admin_client, anon_client, "policy-k3s")
    with SessionLocal() as db:
        agent = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == UUID(cluster_id)).one()
        # Disallowed namespace
        with pytest.raises(ClusterAgentError):
            enqueue_cluster_job(
                db, ws_id, agent=agent, job_type=CLUSTER_JOB_TYPE_DEPLOY, target_namespace="other-ns",
                payload={"image_ref": f"ghcr.io/acme/app@{DIGEST_OK}", "provenance_verified": True},
            )
        # Mutable tag (no @sha256:)
        with pytest.raises(ClusterAgentError):
            enqueue_cluster_job(
                db, ws_id, agent=agent, job_type=CLUSTER_JOB_TYPE_DEPLOY, target_namespace="acme-dev",
                payload={"image_ref": "ghcr.io/acme/app:latest", "provenance_verified": True},
            )
        # Unattested digest
        with pytest.raises(ClusterAgentError):
            enqueue_cluster_job(
                db, ws_id, agent=agent, job_type=CLUSTER_JOB_TYPE_DEPLOY, target_namespace="acme-dev",
                payload={"image_ref": f"ghcr.io/acme/app@{DIGEST_OK}", "provenance_verified": False},
            )
        # Unlisted secret name for sync_secret
        with pytest.raises(ClusterAgentError):
            enqueue_cluster_job(
                db, ws_id, agent=agent, job_type=CLUSTER_JOB_TYPE_SYNC_SECRET, target_namespace="acme-prod",
                payload={"secret_name": "unlisted-secret"}, secret_data={"K": "V"},
            )
        # Sandbox job outside isolated sandbox_namespace
        with pytest.raises(ClusterAgentError):
            enqueue_cluster_job(
                db, ws_id, agent=agent, job_type=CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK, target_namespace="acme-dev",
                payload={"command": "pytest"},
            )


def test_us204_x25519_sealed_secret_sync_and_expiry_ciphertext_purge():
    with SessionLocal() as db:
        ws_id, owner = _seed_ws(db)
        db.commit()
    admin_client = _make_client(ws_id, owner)
    anon_client = _make_client(ws_id, None)
    cluster_id, _bt, _pc, _ed, _ep, x_priv, _xp = _bootstrap_and_register(admin_client, anon_client, "x25519-k3s")

    raw_secret = "test-val-" + ("a" * 24)
    with SessionLocal() as db:
        dispatch = dispatch_secret_sync(
            SECRET_DELIVERY_CLUSTER_AGENT,
            workspace_slug="acme-ws", app_slug="acme-app", env_name="prod",
            secret_env_key="NOTIFICATION_WEBHOOK_SECRET", secret_value=raw_secret,
            bridge_config={"cluster_slug": "x25519-k3s"},
            db=db, workspace_id=ws_id, target_namespace="acme-prod", actor_id=owner.id,
            rollout_restart_annotation="automatos.ai/secret-fp=deadbeef1234",
        )
        assert dispatch["status"] == "cluster_secret_job_queued"
        assert dispatch["target_secret_name"] == "acme-app-webhook-secret"
        assert raw_secret not in json.dumps(dispatch)
        job_id = UUID(dispatch["cluster_job_id"])
        job = db.query(PdlcClusterJob).filter(PdlcClusterJob.id == job_id).one()
        assert job.signed_envelope["payload"]["rollout_restart_annotation"] == "automatos.ai/secret-fp=deadbeef1234"
        # Zero plaintext in persisted DB signed_envelope
        assert raw_secret not in json.dumps(job.signed_envelope)
        sealed = job.signed_envelope["payload"]["sealed_secret"]
        decrypted = open_sealed_secret(x_priv, sealed)
        assert decrypted == {"NOTIFICATION_WEBHOOK_SECRET": raw_secret}
        # Tampered AAD fails decryption
        with pytest.raises(ClusterCryptoError):
            open_sealed_secret(x_priv, {**sealed, "aad": "tampered"})
        # Force expiry -> poll_cluster_jobs expires AND immediately purges ciphertext!
        job.signed_envelope = {**job.signed_envelope, "expires_at": (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()}
        db.flush()
        agent = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == UUID(cluster_id)).one()
        poll_cluster_jobs(db, agent)
        db.commit()

    with SessionLocal() as db:
        purged = db.query(PdlcClusterJob).filter(PdlcClusterJob.id == job_id).one()
        assert purged.status == CLUSTER_JOB_STATUS_EXPIRED and purged.completed_at is not None
        assert purged.signed_envelope.get("purged") is True
        assert "payload" not in purged.signed_envelope and "ciphertext" not in json.dumps(purged.signed_envelope)


def test_us204_saas_signing_key_fail_closed_and_ttl_cap(monkeypatch):
    env, _nonce, exp_dt = sign_job_envelope(
        job_id=uuid4(), job_type="deploy", target_namespace="app-dev", kid="k1-abc", payload={}, ttl_seconds=9999,
    )
    issued = datetime.fromisoformat(env["issued_at"])
    assert (exp_dt - issued).total_seconds() <= 300

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "PDLC_CLUSTER_SIGNING_PRIVATE_KEY_B64", "")
    with pytest.raises(ClusterCryptoError):
        resolve_control_plane_signing_key()


def test_us204_secret_bridge_fails_closed_when_cluster_args_missing():
    sample_val = "test-val-" + ("b" * 24)
    with pytest.raises(SecretBridgeError):
        dispatch_secret_sync(
            SECRET_DELIVERY_CLUSTER_AGENT, workspace_slug="b", app_slug="iso-app", env_name="prod",
            secret_env_key="WEBHOOK_SECRET", secret_value=sample_val, bridge_config={},
        )
    with pytest.raises(SecretBridgeError):
        dispatch_secret_sync(
            SECRET_DELIVERY_CLUSTER_AGENT, workspace_slug="b", app_slug="iso-app", env_name="prod",
            secret_env_key="WEBHOOK_SECRET", secret_value=sample_val,
            bridge_config={"cluster_slug": "iso-k3s"}, target_namespace="acme-prod",
        )


def test_us204_cross_workspace_tenant_isolation():
    with SessionLocal() as db:
        ws_a, owner_a = _seed_ws(db)
        ws_b, owner_b = _seed_ws(db)
        app_b = PdlcApp(
            workspace_id=ws_b, name="iso-app", repository="iso/app", default_branch="main",
            image_repository="ghcr.io/iso/app", provenance_mode="github_attestations",
            env_preset=ENV_PRESET_THREE_STAGE_K8S, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        )
        db.add(app_b)
        db.flush()
        apply_env_preset(
            db, ws_b, app_b, preset=ENV_PRESET_THREE_STAGE_K8S,
            deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
            bridge_config={"cluster_slug": "iso-k3s"}, actor_id=owner_b.id,
        )
        rel_b = PdlcRelease(
            workspace_id=ws_b, app_id=app_b.id, commit_sha=COMMIT_OK,
            image_digest=DIGEST_OK, image_ref=f"ghcr.io/iso/app@{DIGEST_OK}", provenance_verified=True, status="released",
        )
        db.add(rel_b)
        app_b_id, rel_b_id = app_b.id, rel_b.id
        db.commit()

    client_a, client_b, anon = _make_client(ws_a, owner_a), _make_client(ws_b, owner_b), _make_client(ws_a, None)
    cid_a, _, _, _, _, _, _ = _bootstrap_and_register(client_a, anon, "iso-k3s")
    assert client_b.get(f"/api/v1/pdlc/clusters/{cid_a}/jobs").status_code == 404
    assert client_b.post(f"/api/v1/pdlc/clusters/{cid_a}/revoke").status_code == 404
    assert client_b.post(f"/api/v1/pdlc/clusters/{cid_a}/rotate-keys", json={}).status_code == 404
    r_fail = client_b.post(
        f"/api/v1/pdlc/apps/{app_b_id}/environments/dev/promote",
        json={"image_digest": DIGEST_OK, "commit_sha": COMMIT_OK, "release_id": str(rel_b_id)},
    )
    assert r_fail.status_code == 422
    with SessionLocal() as db:
        with pytest.raises(SecretBridgeError):
            dispatch_secret_sync(
                SECRET_DELIVERY_CLUSTER_AGENT, workspace_slug="b", app_slug="iso-app", env_name="prod",
                secret_env_key="WEBHOOK_SECRET", secret_value="test-val-" + ("c" * 24),
                bridge_config={"cluster_slug": "iso-k3s"}, db=db, workspace_id=ws_b, target_namespace="acme-prod",
            )


def _load_cluster_agent_modules():
    agent_root = str(Path(__file__).resolve().parents[2] / "services" / "cluster-agent")
    if agent_root not in sys.path:
        sys.path.insert(0, agent_root)
    from agent.config import AgentConfig
    from agent.crypto import unseal_secret_box, verify_signed_envelope
    from agent.k8s_applier import K8sJobApplier
    from agent.k8s_client import RolloutStatus

    return AgentConfig, verify_signed_envelope, unseal_secret_box, K8sJobApplier, RolloutStatus


def _make_fake_k8s(rollout_cls):
    class _FakeK8s:
        def __init__(self):
            self.deployments: dict[tuple[str, str], dict] = {}
            self.configmaps: dict[tuple[str, str], dict] = {}
            self.secrets: dict[tuple[str, str], dict] = {}

        def upsert_configmap(self, namespace: str, name: str, manifest: dict) -> None:
            self.configmaps[(namespace, name)] = manifest

        def get_deployment(self, namespace: str, name: str):
            return self.deployments.get((namespace, name))

        def apply_deployment(self, namespace: str, name: str, manifest: dict) -> None:
            self.deployments[(namespace, name)] = manifest

        def get_deployment_rollout_status(self, namespace: str, name: str):
            return rollout_cls(
                ready=True, ready_replicas=1, desired_replicas=1, updated_replicas=1, available_replicas=1, revision=2,
            )

        def rollback_deployment(self, namespace: str, name: str, target_revision=None) -> None:
            return None

        def upsert_secret(self, namespace: str, name: str, data_b64: dict, labels: dict) -> None:
            self.secrets[(namespace, name)] = data_b64

        def run_sandbox_job(self, namespace: str, job_spec: dict, timeout_seconds: int):
            return {"ok": True}

    return _FakeK8s()


def _seed_interop_envelopes(slug: str, raw_secret: str):
    with SessionLocal() as db:
        ws_id, owner = _seed_ws(db)
        app = PdlcApp(
            workspace_id=ws_id, name="interop-app", repository="acme/interop-app", default_branch="main",
            image_repository="ghcr.io/acme/interop-app", provenance_mode="github_attestations",
            env_preset=ENV_PRESET_THREE_STAGE_K8S, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        )
        db.add(app)
        db.flush()
        envs = apply_env_preset(
            db, ws_id, app, preset=ENV_PRESET_THREE_STAGE_K8S, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
            bridge_config={"cluster_slug": slug}, actor_id=owner.id,
        )
        prod_env = next(e for e in envs if e.env_name == "prod")
        prod_env.namespace = "acme-prod"
        prod_env_id, app_id = prod_env.id, app.id
        db.commit()

    cid, _bt, _pc, _ed, _ep, x_priv, _xp = _bootstrap_and_register(_make_client(ws_id, owner), _make_client(ws_id, None), slug)
    with SessionLocal() as db:
        agent = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == UUID(cid)).one()
        app_row = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        env_row = db.query(PdlcAppEnvironment).filter(PdlcAppEnvironment.id == prod_env_id).one()
        promo = PdlcEnvironmentPromotion(
            workspace_id=ws_id, app_id=app_id, environment_id=prod_env_id,
            image_digest=DIGEST_OK, commit_sha=COMMIT_OK,
        )
        db.add(promo)
        db.flush()
        _a, deploy_job = enqueue_promotion_deploy_job(
            db, ws_id, app=app_row, env=env_row, promo=promo,
            image_digest=DIGEST_OK, image_ref=f"ghcr.io/acme/interop-app@{DIGEST_OK}",
            commit_sha=COMMIT_OK, actor_id=owner.id,
        )
        sec_dispatch = dispatch_secret_sync(
            SECRET_DELIVERY_CLUSTER_AGENT, workspace_slug="acme", app_slug="acme-app", env_name="prod",
            secret_env_key="NOTIFICATION_WEBHOOK_SECRET", secret_value=raw_secret,
            bridge_config={"cluster_slug": slug}, db=db, workspace_id=ws_id, target_namespace="acme-prod", actor_id=owner.id,
        )
        secret_job = db.query(PdlcClusterJob).filter(PdlcClusterJob.id == UUID(sec_dispatch["cluster_job_id"])).one()
        assert sweep_expired_cluster_jobs(db, workspace_id=ws_id) == 0
        res = (dict(deploy_job.signed_envelope), dict(secret_job.signed_envelope), agent.key_id, x_priv)
        db.commit()
    return res


def test_us204_cross_component_wire_interop_control_plane_to_cluster_agent():
    AgentConfig, verify_signed_envelope, unseal_secret_box, K8sJobApplier, RolloutStatus = _load_cluster_agent_modules()
    raw_secret = "test-val-" + ("d" * 24)
    deploy_env, secret_env, kid, x_priv = _seed_interop_envelopes("interop-k3s", raw_secret)
    cp_pub, cp_kid = control_plane_public_key_and_kid()

    trusted = {cp_kid: cp_pub}
    assert verify_signed_envelope(deploy_env, trusted_ed25519_keys=trusted)["job_type"] == "deploy"
    assert verify_signed_envelope(secret_env, trusted_ed25519_keys=trusted)["job_type"] == "sync_secret"
    buf = unseal_secret_box({kid: x_priv}, secret_env["payload"]["sealed_secret"])
    assert json.loads(buf.decode("utf-8")) == {"NOTIFICATION_WEBHOOK_SECRET": raw_secret}

    cfg = AgentConfig(
        control_plane_url="https://app.automatos.ai", cluster_slug="interop-k3s",
        allowed_namespaces=("acme-dev", "acme-prod"), managed_secret_names=("acme-app-webhook-secret",),
    )
    fake_k8s = _make_fake_k8s(RolloutStatus)
    applier = K8sJobApplier(cfg, fake_k8s, {kid: x_priv})
    assert applier.apply_job(deploy_env).status == "succeeded"
    assert applier.apply_job(secret_env).status == "succeeded"
    assert ("acme-prod", "interop-app") in fake_k8s.deployments
    assert ("acme-prod", "interop-app-config") in fake_k8s.configmaps
    assert ("acme-prod", "acme-app-webhook-secret") in fake_k8s.secrets


def _seed_guard_app_and_agent(slug: str):
    with SessionLocal() as db:
        ws_id, owner = _seed_ws(db)
        app = PdlcApp(
            workspace_id=ws_id, name="guard-app", repository="acme/guard-app", default_branch="main",
            image_repository="ghcr.io/acme/guard-app", provenance_mode="github_attestations",
            env_preset=ENV_PRESET_THREE_STAGE_K8S, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        )
        db.add(app)
        db.flush()
        envs = apply_env_preset(
            db, ws_id, app, preset=ENV_PRESET_THREE_STAGE_K8S, deploy_bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
            bridge_config={"cluster_slug": slug}, actor_id=owner.id,
        )
        prod_env = next(e for e in envs if e.env_name == "prod")
        prod_env.namespace = "acme-prod"
        prod_env_id, app_id = prod_env.id, app.id
        db.commit()
    cid, _bt, _pc, _ed, _ep, _x, _xp = _bootstrap_and_register(_make_client(ws_id, owner), _make_client(ws_id, None), slug)
    return ws_id, owner.id, app_id, prod_env_id, UUID(cid)


def test_us204_abandoned_running_job_reaper_fails_promotion():
    ws_id, owner_id, app_id, prod_env_id, _cid = _seed_guard_app_and_agent("guard-reap")
    with SessionLocal() as db:
        app_row = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        env_row = db.query(PdlcAppEnvironment).filter(PdlcAppEnvironment.id == prod_env_id).one()
        promo = PdlcEnvironmentPromotion(
            workspace_id=ws_id, app_id=app_id, environment_id=prod_env_id,
            image_digest=DIGEST_OK, commit_sha=COMMIT_OK, status=PROMOTION_STATUS_DEPLOYING,
        )
        db.add(promo)
        db.flush()
        _a, run_job = enqueue_promotion_deploy_job(
            db, ws_id, app=app_row, env=env_row, promo=promo,
            image_digest=DIGEST_OK, image_ref=f"ghcr.io/acme/guard-app@{DIGEST_OK}", commit_sha=COMMIT_OK, actor_id=owner_id,
        )
        run_job.status = CLUSTER_JOB_STATUS_RUNNING
        run_job.leased_at = datetime.now(timezone.utc) - timedelta(seconds=700)
        db.flush()
        assert sweep_expired_cluster_jobs(db, workspace_id=ws_id) == 1
        db.refresh(run_job)
        db.refresh(promo)
        assert run_job.status == CLUSTER_JOB_STATUS_EXPIRED and run_job.signed_envelope.get("purged") is True
        assert promo.status == PROMOTION_STATUS_FAILED and promo.health_summary.get("error") == "cluster_job_expired"
        db.commit()


def test_us204_stale_cluster_report_ownership_guard():
    ws_id, owner_id, app_id, prod_env_id, cid = _seed_guard_app_and_agent("guard-own")
    newer_digest = "sha256:" + ("9" * 64)
    with SessionLocal() as db:
        agent = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == cid).one()
        app_row = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        env_row = db.query(PdlcAppEnvironment).filter(PdlcAppEnvironment.id == prod_env_id).one()
        promo_stale = PdlcEnvironmentPromotion(
            workspace_id=ws_id, app_id=app_id, environment_id=prod_env_id,
            image_digest=DIGEST_OK, commit_sha=COMMIT_OK, created_at=datetime.now(timezone.utc) - timedelta(minutes=2),
        )
        promo_new = PdlcEnvironmentPromotion(
            workspace_id=ws_id, app_id=app_id, environment_id=prod_env_id,
            image_digest=newer_digest, commit_sha=COMMIT_OK, status=PROMOTION_STATUS_LIVE, created_at=datetime.now(timezone.utc),
        )
        db.add_all([promo_stale, promo_new])
        db.flush()
        env_row.status = ENV_STATUS_LIVE
        env_row.last_deployed_digest = newer_digest
        _a, stale_job = enqueue_promotion_deploy_job(
            db, ws_id, app=app_row, env=env_row, promo=promo_stale,
            image_digest=DIGEST_OK, image_ref=f"ghcr.io/acme/guard-app@{DIGEST_OK}", commit_sha=COMMIT_OK, actor_id=owner_id,
        )
        report_cluster_job(db, agent, job_id=stale_job.id, new_status="failed", result_summary={"err": "late"})
        db.refresh(env_row)
        assert env_row.status == ENV_STATUS_LIVE and env_row.last_deployed_digest == newer_digest
        db.commit()
