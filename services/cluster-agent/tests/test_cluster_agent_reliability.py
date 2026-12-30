"""Reliability, token rotation, ConfigMap, and pending-report tests (PRD-326 US-205)."""
from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from agent.config import AgentConfig
from agent.control_plane import ControlPlaneClient
from agent.crypto import (
    ENVELOPE_SCHEMA_VERSION,
    derive_control_plane_kid,
    generate_key_bundle,
    seal_secret_box,
    sign_envelope_ed25519,
    verify_pop_signature,
)
from agent.identity_store import (
    PersistedIdentity,
    prune_retained_x25519_keys,
    save_persisted_identity,
)
from agent.k8s_applier import K8sJobApplier, NamespaceNotAllowedError
from agent.k8s_client import InClusterK8sClient, K8sApiError, RolloutStatus
from agent.poller import MAX_PENDING_TERMINAL_REPORTS, ClusterAgentRunner

VALID_DIGEST = "sha256:" + ("c" * 64)
VALID_IMAGE = f"ghcr.io/acme/factory-sim@{VALID_DIGEST}"


def _make_config(**overrides: Any) -> AgentConfig:
    defaults: dict[str, Any] = {
        "control_plane_url": "https://app.automatos.ai",
        "cluster_slug": "acme-k3s-prod",
        "bootstrap_token": "bt_single_use_token",
        "allowed_namespaces": ("acme-dev", "acme-stg", "acme-prod"),
        "managed_secret_names": ("acme-webhook-secret",),
        "sandbox_namespace": "automatos-sandbox",
        "rollout_timeout_seconds": 10,
        "poll_interval_seconds": 1.0,
        "replay_cache_ttl_seconds": 360,
    }
    defaults.update(overrides)
    return AgentConfig(**defaults)


def _hardened_deployment() -> dict[str, Any]:
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "factory-sim"},
        "spec": {
            "replicas": 1,
            "template": {
                "spec": {
                    "securityContext": {"runAsNonRoot": True},
                    "containers": [
                        {
                            "name": "app",
                            "image": VALID_IMAGE,
                            "securityContext": {
                                "runAsNonRoot": True,
                                "allowPrivilegeEscalation": False,
                                "capabilities": {"drop": ["ALL"]},
                            },
                        }
                    ],
                }
            },
        },
    }


def _envelope(
    *,
    kid: str = "k1-a",
    nonce: str = "nonce-rel-1",
    job_id: str = "job-rel-1",
    job_type: str = "deploy",
    target_namespace: str = "acme-dev",
    payload: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    now = time.time()
    return {
        "schema_version": ENVELOPE_SCHEMA_VERSION,
        "kid": kid,
        "nonce": nonce,
        "issued_at": now,
        "expires_at": now + 240.0,
        "job_id": job_id,
        "job_type": job_type,
        "target_namespace": target_namespace,
        "payload": payload if payload is not None else {},
    }


class RecordingK8sStub:
    """In-memory K8s stub recording call order, ConfigMaps, annotations, and failures."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []
        self.secrets: dict[tuple[str, str], dict[str, Any]] = {}
        self.configmaps: dict[tuple[str, str], dict[str, Any]] = {}
        self.patched_annotations: list[tuple[str, str, dict[str, str]]] = []
        self.fail_secret_upserts_remaining: int = 0
        self.raise_http_timeout_on_deploy: bool = False

    def get_deployment(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        return None

    def apply_deployment(self, namespace: str, name: str, manifest: dict[str, Any]) -> dict[str, Any]:
        if self.raise_http_timeout_on_deploy:
            raise httpx.ReadTimeout("Simulated kube-apiserver timeout")
        self.events.append(("apply_deployment", (namespace, name)))
        return manifest

    def patch_deployment_annotations(
        self, namespace: str, name: str, annotations: dict[str, str]
    ) -> dict[str, Any]:
        self.events.append(("patch_deployment_annotations", (namespace, name, annotations)))
        self.patched_annotations.append((namespace, name, dict(annotations)))
        return {"patched": True}

    def rollback_deployment(
        self, namespace: str, name: str, target_revision: Optional[int] = None
    ) -> dict[str, Any]:
        return {"rolled_back": True}

    def get_deployment_rollout_status(self, namespace: str, name: str) -> RolloutStatus:
        return RolloutStatus(
            ready=True, desired_replicas=1, ready_replicas=1,
            updated_replicas=1, available_replicas=1, revision=1,
        )

    def upsert_configmap(
        self, namespace: str, name: str, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        self.events.append(("upsert_configmap", (namespace, name)))
        self.configmaps[(namespace, name)] = dict(manifest)
        return dict(manifest)

    def upsert_secret(
        self, namespace: str, name: str, data_b64: dict[str, str], labels: dict[str, str]
    ) -> dict[str, Any]:
        if self.fail_secret_upserts_remaining > 0:
            self.fail_secret_upserts_remaining -= 1
            raise K8sApiError("Transient 503 on K8s Secret upsert")
        self.events.append(("upsert_secret", (namespace, name)))
        stored = {"namespace": namespace, "name": name, "data": dict(data_b64), "labels": dict(labels)}
        self.secrets[(namespace, name)] = stored
        return stored

    def get_secret(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        return self.secrets.get((namespace, name))

    def run_sandbox_job(
        self, namespace: str, job_spec: dict[str, Any], timeout_seconds: int
    ) -> dict[str, Any]:
        return {"namespace": namespace, "status": "passed"}


# ---------------------------------------------------------------------------
# 1. Per-Request Projected ServiceAccount Token Reload & K8s Client Methods
# ---------------------------------------------------------------------------

def test_in_cluster_k8s_client_reloads_sa_token_per_request_and_supports_cm_and_patch(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "token"
    token_file.write_text("sa-token-v1\n", encoding="utf-8")

    seen_auth: list[str] = []
    seen_calls: list[tuple[str, str, Any]] = []

    def k8s_handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers["Authorization"])
        body = json.loads(request.content) if request.content else None
        seen_calls.append((request.method, request.url.path, body))
        if request.method == "GET" and request.url.path.endswith("/configmaps/app-cfg"):
            return httpx.Response(404)
        return httpx.Response(200, json={"ok": True})

    client = InClusterK8sClient(
        api_server_url="https://kubernetes.default.svc",
        token_path=token_file,
        transport=httpx.MockTransport(k8s_handler),
    )
    try:
        client.upsert_configmap(
            "acme-dev", "app-cfg", {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "app-cfg"}}
        )
        # Rotate the mounted projected ServiceAccount token on disk
        token_file.write_text("sa-token-v2\n", encoding="utf-8")
        client.patch_deployment_annotations(
            "acme-dev", "factory-sim", {"automatos.ai/secret-rotated": "2026-12-30T17:00:00Z"}
        )
    finally:
        client.close()

    assert seen_auth[:2] == ["Bearer sa-token-v1", "Bearer sa-token-v1"]
    assert seen_auth[2] == "Bearer sa-token-v2"
    assert seen_calls[1][0] == "POST"
    assert seen_calls[1][1] == "/api/v1/namespaces/acme-dev/configmaps"
    assert seen_calls[2][0] == "PATCH"
    assert seen_calls[2][2]["spec"]["template"]["metadata"]["annotations"] == {
        "automatos.ai/secret-rotated": "2026-12-30T17:00:00Z"
    }

    # Explicit static token injection still works for unit tests without touching disk
    static_auth: list[str] = []
    static_client = InClusterK8sClient(
        api_server_url="https://kubernetes.default.svc",
        token="injected-test-token",
        transport=httpx.MockTransport(lambda req: (static_auth.append(req.headers["Authorization"]), httpx.Response(404))[1]),
    )
    try:
        assert static_client.get_secret("acme-dev", "missing") is None
    finally:
        static_client.close()
    assert static_auth == ["Bearer injected-test-token"]


# ---------------------------------------------------------------------------
# 2. ConfigMap Upsert Before Deployment + Rollout-Restart Annotation on Secret Sync
# ---------------------------------------------------------------------------

def test_deploy_upserts_configmap_before_deployment_and_rejects_cross_namespace_cm() -> None:
    bundle = generate_key_bundle("k1-cm")
    k8s = RecordingK8sStub()
    applier = K8sJobApplier(_make_config(), k8s, {"k1-cm": bundle.x25519_private})

    cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "factory-env", "namespace": "acme-dev"},
        "data": {"EMAIL_MODE": "sandbox"},
    }
    res = applier.apply_job(_envelope(
        job_type="deploy",
        target_namespace="acme-dev",
        payload={
            "deployment_name": "factory-sim",
            "image_ref": VALID_IMAGE,
            "image_digest": VALID_DIGEST,
            "manifest": _hardened_deployment(),
            "configmap_manifest": cm,
        },
    ))
    assert res.status == "succeeded"
    assert res.summary["configmap"] == "factory-env"
    assert k8s.events == [
        ("upsert_configmap", ("acme-dev", "factory-env")),
        ("apply_deployment", ("acme-dev", "factory-sim")),
    ]

    # Cross-namespace ConfigMap MUST be rejected!
    bad_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "evil", "namespace": "kube-system"},
    }
    with pytest.raises(NamespaceNotAllowedError):
        applier.apply_job(_envelope(
            job_type="deploy",
            target_namespace="acme-dev",
            payload={
                "deployment_name": "factory-sim",
                "image_ref": VALID_IMAGE,
                "image_digest": VALID_DIGEST,
                "manifest": _hardened_deployment(),
                "configmap_manifest": bad_cm,
            },
        ))


def test_sync_secret_applies_optional_rollout_restart_annotation() -> None:
    bundle = generate_key_bundle("k1-sec")
    k8s = RecordingK8sStub()
    applier = K8sJobApplier(_make_config(), k8s, {"k1-sec": bundle.x25519_private})
    box = seal_secret_box(
        bundle.x25519_public_b64(),
        b'{"WEBHOOK_SECRET":"s3cr3t"}',
        kid="k1-sec",
        aad_context="cl-1:acme-prod:acme-webhook-secret",
    )

    res = applier.apply_job(_envelope(
        job_type="sync_secret",
        target_namespace="acme-prod",
        payload={
            "secret_name": "acme-webhook-secret",
            "sealed_secret": box,
            "deployment_name": "factory-sim",
            "rollout_restart_annotation": "2026-12-30T17:30:00Z",
        },
    ))
    assert res.status == "succeeded"
    assert res.summary["restarted_deployment"] == "factory-sim"
    assert k8s.events == [
        ("upsert_secret", ("acme-prod", "acme-webhook-secret")),
        (
            "patch_deployment_annotations",
            ("acme-prod", "factory-sim", {"kubectl.kubernetes.io/restartedAt": "2026-12-30T17:30:00Z"}),
        ),
    ]


# ---------------------------------------------------------------------------
# 3. Identity Persistence Retry & Retained X25519 Keys Across Restart
# ---------------------------------------------------------------------------

def test_save_persisted_identity_retries_transient_k8s_errors() -> None:
    k8s = RecordingK8sStub()
    k8s.fail_secret_upserts_remaining = 2
    sleeps: list[float] = []
    ident = PersistedIdentity(
        cluster_id="cl-1",
        key_id="k1-1",
        poll_credential="amca_poll_1",
        ed25519_private_key_b64="ZWRrZXk=",
        x25519_private_key_b64="eGtleQ==",
    )
    save_persisted_identity(
        k8s,
        namespace="automatos-agent",
        secret_name="automatos-agent-identity",
        identity=ident,
        max_attempts=3,
        sleep_fn=sleeps.append,
    )
    assert len(sleeps) == 2
    assert ("automatos-agent", "automatos-agent-identity") in k8s.secrets

    # Pruning removes keys older than 600s
    pruned = prune_retained_x25519_keys(
        {
            "k-old": {"private_key_b64": "aaa", "retained_at": 100.0},
            "k-fresh": {"private_key_b64": "bbb", "retained_at": 900.0},
        },
        now=1000.0,
    )
    assert list(pruned.keys()) == ["k-fresh"]


def test_poller_max_jobs_1_retained_x25519_across_restart_http_timeout_and_pending_reports() -> None:
    cp_priv = Ed25519PrivateKey.generate()
    cp_pub_b64 = base64.b64encode(
        cp_priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    ).decode("ascii")
    cp_kid = derive_control_plane_kid(cp_pub_b64)

    now_box = [time.time()]
    state: dict[str, Any] = {
        "agent_ed_pub": None,
        "agent_x_pub_v1": None,
        "poll_cred": "amca_poll_v1",
        "poll_bodies": [],
        "report_attempts": [],
        "fail_first_terminal_503": True,
        "next_jobs": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = request.content
        if path == "/api/v1/pdlc/clusters/register":
            req_json = json.loads(body)
            state["agent_ed_pub"] = req_json["agent_public_key_ed25519"]
            state["agent_x_pub_v1"] = req_json["secret_encryption_public_key_x25519"]
            return httpx.Response(200, json={
                "cluster_id": "cl-rel",
                "key_id": "k1-old",
                "poll_credential": state["poll_cred"],
                "poll_credential_expires_at": "2027-01-01T00:00:00Z",
                "control_plane_public_key_ed25519": cp_pub_b64,
            })

        assert request.headers["Authorization"] == f"Bearer {state['poll_cred']}"
        assert verify_pop_signature(
            state["agent_ed_pub"], "POST", path, body,
            timestamp=int(request.headers["X-Automatos-Timestamp"]),
            signature_b64=request.headers["X-Automatos-Pop-Signature"],
        )

        if path == "/api/v1/pdlc/clusters/cl-rel/poll":
            state["poll_bodies"].append(json.loads(body))
            jobs = list(state["next_jobs"])
            state["next_jobs"].clear()
            return httpx.Response(200, json={"jobs": jobs})

        if path == "/api/v1/pdlc/clusters/cl-rel/rotate-keys":
            req_json = json.loads(body)
            state["agent_ed_pub"] = req_json["agent_public_key_ed25519"]
            state["poll_cred"] = "amca_poll_v2"
            return httpx.Response(200, json={
                "key_id": "k2-new",
                "poll_credential": "amca_poll_v2",
                "poll_credential_expires_at": "2027-02-01T00:00:00Z",
            })

        if path.endswith("/report"):
            req_json = json.loads(body)
            state["report_attempts"].append((path, req_json["status"]))
            if req_json["status"] == "failed" and state["fail_first_terminal_503"]:
                state["fail_first_terminal_503"] = False
                return httpx.Response(503, json={"detail": "Temporary overload"})
            return httpx.Response(200, json={"ok": True})

        return httpx.Response(404)

    cfg = _make_config()
    k8s = RecordingK8sStub()
    cp = ControlPlaneClient(cfg, transport=httpx.MockTransport(handler))
    runner = ClusterAgentRunner(
        cfg, cp, k8s, clock_epoch=lambda: now_box[0], persist_sleep_fn=lambda _s: None
    )
    assert runner.bootstrap_or_load_identity() == "cl-rel"

    # Rotate keys (retains k1-old X25519 key in automatos-agent-identity!)
    assert runner.rotate_keys() == "k2-new"

    # Simulate pod restart immediately after key rotation!
    restarted = ClusterAgentRunner(
        cfg, cp, k8s, clock_epoch=lambda: now_box[0], persist_sleep_fn=lambda _s: None
    )
    assert restarted.bootstrap_or_load_identity() == "cl-rel"

    # Queue an old-key (k1-old) sync_secret job -> restarted pod MUST decrypt it cleanly!
    old_key_box = seal_secret_box(
        state["agent_x_pub_v1"],
        b'{"HMAC":"old-key-secret"}',
        kid="k1-old",
        aad_context="cl-rel:acme-prod:acme-webhook-secret",
    )
    old_secret_env = sign_envelope_ed25519(
        _envelope(
            kid="k1-old", nonce="nonce-old-sec", job_id="job-old-sec",
            job_type="sync_secret", target_namespace="acme-prod",
            payload={"secret_name": "acme-webhook-secret", "sealed_secret": old_key_box},
        ),
        cp_priv,
        control_plane_kid=cp_kid,
    )
    state["next_jobs"] = [{"id": "job-old-sec", "signed_envelope": old_secret_env}]
    res = restarted.poll_once()
    assert len(res) == 1 and res[0].status == "succeeded"
    # Verify default max_jobs=1 was sent on /poll!
    assert state["poll_bodies"][0] == {"max_jobs": 1}

    # Simulate K8s httpx.ReadTimeout inside process_envelope + transient 503 on terminal report!
    k8s.raise_http_timeout_on_deploy = True
    timeout_env = sign_envelope_ed25519(
        _envelope(
            kid="k2-new", nonce="nonce-timeout", job_id="job-timeout",
            job_type="deploy", target_namespace="acme-dev",
            payload={
                "deployment_name": "factory-sim",
                "image_ref": VALID_IMAGE,
                "image_digest": VALID_DIGEST,
                "manifest": _hardened_deployment(),
            },
        ),
        cp_priv,
        control_plane_kid=cp_kid,
    )
    state["next_jobs"] = [{"id": "job-timeout", "signed_envelope": timeout_env}]
    res_timeout = restarted.poll_once()
    assert len(res_timeout) == 1 and res_timeout[0].status == "failed"
    # Transient 503 terminal report MUST be queued in _pending_reports!
    assert restarted.pending_report_count == 1

    # Next poll_once flushes the queued terminal report cleanly!
    assert restarted.poll_once() == []
    assert restarted.pending_report_count == 0
    failed_reports = [p for p, st in state["report_attempts"] if p.endswith("/job-timeout/report") and st == "failed"]
    assert len(failed_reports) == 2

    # Verify bounded queue cap (MAX_PENDING_TERMINAL_REPORTS = 64)
    assert MAX_PENDING_TERMINAL_REPORTS == 64
