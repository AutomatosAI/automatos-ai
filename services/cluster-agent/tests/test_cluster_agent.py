"""Comprehensive unit tests for the outbound-only Automatos Cluster Agent (PRD-326 US-205)."""
from __future__ import annotations

import ast
import base64
import json
import sys
import threading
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

from agent.config import AgentConfig, load_config
from agent.crypto import (
    ENVELOPE_SCHEMA_VERSION,
    SEALED_SECRET_ALG,
    CryptoError,
    EnvelopeVerificationError,
    ExpiredEnvelopeError,
    UnknownKeyIdError,
    derive_control_plane_kid,
    generate_key_bundle,
    seal_secret_box,
    sign_envelope_ed25519,
    sign_envelope_hmac,
    sign_pop_request,
    verify_pop_signature,
    verify_signed_envelope,
    zero_bytearray,
)
from agent.k8s_applier import (
    ImageAttestationError,
    JobRejectedError,
    K8sJobApplier,
    NamespaceNotAllowedError,
    SecretNotAllowedError,
    SecurityContextViolationError,
)
from agent.k8s_client import K8sApiError, RolloutStatus
from agent.poller import ClusterAgentRunner, ControlPlaneClient
from agent.replay_cache import NonceReplayCache, ReplayDetectedError

VALID_DIGEST = "sha256:" + ("a" * 64)
OTHER_DIGEST = "sha256:" + ("b" * 64)
VALID_IMAGE = f"ghcr.io/acme/factory-sim@{VALID_DIGEST}"


def _make_config(**overrides: Any) -> AgentConfig:
    defaults: dict[str, Any] = {
        "control_plane_url": "https://app.automatos.ai",
        "cluster_slug": "acme-k3s-prod",
        "bootstrap_token": "bt_single_use_token",
        "allowed_namespaces": ("acme-dev", "acme-stg", "acme-prod"),
        "managed_secret_names": ("acme-webhook-secret", "acme-env-config"),
        "sandbox_namespace": "automatos-sandbox",
        "rollout_timeout_seconds": 10,
        "poll_interval_seconds": 1.0,
        "replay_cache_ttl_seconds": 360,
    }
    defaults.update(overrides)
    return AgentConfig(**defaults)


def _hardened_deployment(
    image: str = VALID_IMAGE,
    *,
    run_as_non_root: bool = True,
    allow_priv_esc: bool = False,
    privileged: bool = False,
    drop_caps: Optional[list[str]] = None,
    init_image: Optional[str] = None,
) -> dict[str, Any]:
    pod_spec: dict[str, Any] = {
        "securityContext": {"runAsNonRoot": run_as_non_root},
        "containers": [
            {
                "name": "app",
                "image": image,
                "securityContext": {
                    "privileged": privileged,
                    "runAsNonRoot": run_as_non_root,
                    "allowPrivilegeEscalation": allow_priv_esc,
                    "capabilities": {"drop": ["ALL"] if drop_caps is None else drop_caps},
                },
            }
        ],
    }
    if init_image is not None:
        pod_spec["initContainers"] = [
            {
                "name": "init",
                "image": init_image,
                "securityContext": {
                    "runAsNonRoot": True,
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                },
            }
        ]
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "factory-sim", "annotations": {"deployment.kubernetes.io/revision": "3"}},
        "spec": {"replicas": 1, "template": {"spec": pod_spec}},
    }


def _hardened_sandbox_job(
    image: str = VALID_IMAGE,
    *,
    namespace: str = "automatos-sandbox",
    kind: str = "Job",
    automount_sa: bool = False,
    read_only_root_fs: bool = True,
    init_image: Optional[str] = None,
) -> dict[str, Any]:
    pod_spec: dict[str, Any] = {
        "automountServiceAccountToken": automount_sa,
        "securityContext": {"runAsNonRoot": True},
        "containers": [{
            "name": "sandbox-check",
            "image": image,
            "securityContext": {
                "runAsNonRoot": True,
                "readOnlyRootFilesystem": read_only_root_fs,
                "allowPrivilegeEscalation": False,
                "capabilities": {"drop": ["ALL"]},
            },
        }],
    }
    if init_image is not None:
        pod_spec["initContainers"] = [{
            "name": "init",
            "image": init_image,
            "securityContext": {
                "runAsNonRoot": True,
                "readOnlyRootFilesystem": read_only_root_fs,
                "allowPrivilegeEscalation": False,
                "capabilities": {"drop": ["ALL"]},
            },
        }]
    return {
        "apiVersion": "batch/v1",
        "kind": kind,
        "metadata": {"name": "sbx-check", "namespace": namespace},
        "spec": {"template": {"spec": pod_spec}},
    }


def _make_envelope(
    *,
    kid: str = "k1-abcd",
    nonce: str = "nonce-001",
    job_id: str = "job-001",
    job_type: str = "deploy",
    target_namespace: str = "acme-dev",
    payload: Optional[dict[str, Any]] = None,
    issued_at: Optional[float] = None,
    expires_at: Optional[float] = None,
) -> dict[str, Any]:
    now = time.time() if issued_at is None else issued_at
    exp = now + 240.0 if expires_at is None else expires_at
    return {
        "schema_version": ENVELOPE_SCHEMA_VERSION,
        "kid": kid,
        "nonce": nonce,
        "issued_at": now,
        "expires_at": exp,
        "job_id": job_id,
        "job_type": job_type,
        "target_namespace": target_namespace,
        "payload": payload if payload is not None else {},
    }


class StubK8sClient:
    """In-memory Kubernetes API stub for unit testing K8sJobApplier and runner."""

    def __init__(self) -> None:
        self.deployments: dict[tuple[str, str], dict[str, Any]] = {}
        self.secrets: dict[tuple[str, str], dict[str, Any]] = {}
        self.rollbacks: list[tuple[str, str, Optional[int]]] = []
        self.sandbox_jobs: list[tuple[str, dict[str, Any]]] = []
        self.rollout_sequence: list[RolloutStatus] = [
            RolloutStatus(
                ready=True, desired_replicas=1, ready_replicas=1,
                updated_replicas=1, available_replicas=1, revision=4,
            )
        ]
        self.fail_upsert_secret: bool = False
        self._rollout_calls = 0

    def get_deployment(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        return self.deployments.get((namespace, name))

    def apply_deployment(self, namespace: str, name: str, manifest: dict[str, Any]) -> dict[str, Any]:
        self.deployments[(namespace, name)] = manifest
        return manifest

    def rollback_deployment(
        self, namespace: str, name: str, target_revision: Optional[int] = None
    ) -> dict[str, Any]:
        self.rollbacks.append((namespace, name, target_revision))
        return {"rolled_back": True, "target_revision": target_revision}

    def get_deployment_rollout_status(self, namespace: str, name: str) -> RolloutStatus:
        idx = min(self._rollout_calls, len(self.rollout_sequence) - 1)
        self._rollout_calls += 1
        return self.rollout_sequence[idx]

    def upsert_secret(
        self, namespace: str, name: str, data_b64: dict[str, str], labels: dict[str, str]
    ) -> dict[str, Any]:
        if self.fail_upsert_secret:
            raise K8sApiError("Simulated K8s Secret upsert failure")
        stored = {"namespace": namespace, "name": name, "data": dict(data_b64), "labels": dict(labels)}
        self.secrets[(namespace, name)] = stored
        return stored

    def get_secret(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        return self.secrets.get((namespace, name))

    def run_sandbox_job(
        self, namespace: str, job_spec: dict[str, Any], timeout_seconds: int
    ) -> dict[str, Any]:
        self.sandbox_jobs.append((namespace, job_spec))
        return {"namespace": namespace, "status": "passed", "timeout_seconds": timeout_seconds}


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# 1. Config & Policy Invariant Tests
# ---------------------------------------------------------------------------

def test_config_enforces_https_unless_dev_flag() -> None:
    with pytest.raises(ValueError, match="https://"):
        load_config({
            "AUTOMATOS_CONTROL_PLANE_URL": "http://insecure.local",
            "AUTOMATOS_CLUSTER_SLUG": "dev-k3s",
        })
    cfg = load_config({
        "AUTOMATOS_CONTROL_PLANE_URL": "http://localhost:8000/",
        "AUTOMATOS_CLUSTER_SLUG": "dev-k3s",
        "AUTOMATOS_ALLOW_INSECURE_HTTP": "true",
        "AUTOMATOS_ALLOWED_NAMESPACES": "acme-dev,acme-stg",
        "AUTOMATOS_MANAGED_SECRET_NAMES": "acme-webhook-secret",
    })
    assert cfg.control_plane_url == "http://localhost:8000"
    assert cfg.allowed_namespaces == ("acme-dev", "acme-stg")
    assert cfg.managed_secret_names == ("acme-webhook-secret",)


@pytest.mark.parametrize("bad_secret", [
    "automatos-agent-identity",
    "sh.helm.release.v1.automatos-agent.v1",
    "*",
    "acme-*",
    "acme-secret-?",
])
def test_config_rejects_forbidden_managed_secret_names(bad_secret: str) -> None:
    with pytest.raises(ValueError, match="Forbidden secret name"):
        _make_config(managed_secret_names=(bad_secret,))


def test_config_rejects_overlapping_sandbox_namespace() -> None:
    with pytest.raises(ValueError, match="isolated"):
        _make_config(
            allowed_namespaces=("acme-dev", "automatos-sandbox"),
            sandbox_namespace="automatos-sandbox",
        )


# ---------------------------------------------------------------------------
# 2. Ed25519 PoP Signing & Control-Plane-Aligned Envelope Verification Tests
# ---------------------------------------------------------------------------

def test_ed25519_pop_signing_and_tamper_detection() -> None:
    bundle = generate_key_bundle("k1-pop")
    path = "/api/v1/pdlc/clusters/cl-123/poll"
    body = b"{}"
    headers = sign_pop_request(bundle.ed25519_private, "POST", path, body, timestamp=1735560000)

    assert headers["X-Automatos-Timestamp"] == "1735560000"
    assert verify_pop_signature(
        bundle.ed25519_public_b64(), "POST", path, body,
        timestamp=1735560000, signature_b64=headers["X-Automatos-Pop-Signature"],
    )
    assert verify_pop_signature(
        bundle.ed25519_public_pem(), "POST", path, body,
        timestamp=1735560000, signature_b64=headers["X-Automatos-Pop-Signature"],
    )
    assert not verify_pop_signature(
        bundle.ed25519_public_b64(), "POST", path, b'{"x":1}',
        timestamp=1735560000, signature_b64=headers["X-Automatos-Pop-Signature"],
    )
    assert not verify_pop_signature(
        bundle.ed25519_public_b64(), "POST", "/api/v1/pdlc/clusters/cl-999/poll", body,
        timestamp=1735560000, signature_b64=headers["X-Automatos-Pop-Signature"],
    )


def test_envelope_verification_control_plane_kid_expiry_and_tamper() -> None:
    cp_priv = Ed25519PrivateKey.generate()
    cp_pub_b64 = base64.b64encode(
        cp_priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    ).decode("ascii")
    cp_kid = derive_control_plane_kid(cp_pub_b64)
    now = 1_750_000_000.0

    # Agent kid ("k2-rotated") differs from control_plane_kid ("cp-..."); must verify!
    valid_env = sign_envelope_ed25519(
        _make_envelope(kid="k2-rotated", issued_at=now - 10, expires_at=now + 120),
        cp_priv,
        control_plane_kid=cp_kid,
    )
    assert valid_env["control_plane_kid"] == cp_kid
    verified = verify_signed_envelope(
        valid_env, trusted_ed25519_keys={cp_kid: cp_pub_b64}, now=now
    )
    assert verified["job_id"] == "job-001"

    # Unknown control_plane_kid rejected
    bad_kid_env = sign_envelope_ed25519(
        _make_envelope(kid="k2-rotated", issued_at=now - 10, expires_at=now + 120),
        cp_priv,
        control_plane_kid="cp-unknown",
    )
    with pytest.raises(UnknownKeyIdError):
        verify_signed_envelope(bad_kid_env, trusted_ed25519_keys={cp_kid: cp_pub_b64}, now=now)

    # Expired envelope rejected
    expired_env = sign_envelope_ed25519(
        _make_envelope(kid="k1-a", issued_at=now - 200, expires_at=now - 1),
        cp_priv,
        control_plane_kid=cp_kid,
    )
    with pytest.raises(ExpiredEnvelopeError):
        verify_signed_envelope(expired_env, trusted_ed25519_keys={cp_kid: cp_pub_b64}, now=now)

    # TTL > 300s rejected
    long_ttl_env = sign_envelope_ed25519(
        _make_envelope(kid="k1-a", issued_at=now, expires_at=now + 600),
        cp_priv,
        control_plane_kid=cp_kid,
    )
    with pytest.raises(ExpiredEnvelopeError):
        verify_signed_envelope(long_ttl_env, trusted_ed25519_keys={cp_kid: cp_pub_b64}, now=now)

    # Tampered payload rejected
    tampered = dict(valid_env)
    tampered["target_namespace"] = "kube-system"
    with pytest.raises(EnvelopeVerificationError):
        verify_signed_envelope(tampered, trusted_ed25519_keys={cp_kid: cp_pub_b64}, now=now)

    # HMAC-SHA256 fallback also supported
    hmac_env = sign_envelope_hmac(
        _make_envelope(kid="hm-1", issued_at=now - 5, expires_at=now + 100),
        "test-control-plane-hmac-key",
    )
    assert verify_signed_envelope(
        hmac_env, trusted_hmac_keys={"hm-1": "test-control-plane-hmac-key"}, now=now
    )["kid"] == "hm-1"


# ---------------------------------------------------------------------------
# 3. Seen-Nonce Replay Cache Tests
# ---------------------------------------------------------------------------

def test_replay_cache_rejects_duplicate_for_full_ttl_and_is_thread_safe() -> None:
    with pytest.raises(ValueError, match=">= 300s"):
        NonceReplayCache(ttl_seconds=60)

    clock = FakeClock(start=500.0)
    cache = NonceReplayCache(ttl_seconds=360, clock=clock)
    cache.require_fresh("nonce-abc")
    with pytest.raises(ReplayDetectedError):
        cache.require_fresh("nonce-abc")

    clock.advance(359.0)
    with pytest.raises(ReplayDetectedError):
        cache.require_fresh("nonce-abc")

    clock.advance(2.0)
    cache.require_fresh("nonce-abc")

    wins: list[bool] = []
    lock = threading.Lock()

    def worker() -> None:
        ok = cache.check_and_record("race-nonce")
        with lock:
            wins.append(ok)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert wins.count(True) == 1
    assert wins.count(False) == 15


# ---------------------------------------------------------------------------
# 4. K8sJobApplier Local Defense-in-Depth, initContainers, X25519 Zeroing & Rollback
# ---------------------------------------------------------------------------

def test_applier_rejects_unallowed_namespace_and_enforces_sandbox_isolation() -> None:
    bundle = generate_key_bundle("k1-1")
    k8s = StubK8sClient()
    applier = K8sJobApplier(_make_config(), k8s, {"k1-1": bundle.x25519_private})

    deploy_env = _make_envelope(
        job_type="deploy",
        target_namespace="kube-system",
        payload={
            "deployment_name": "factory-sim",
            "image": VALID_IMAGE,
            "expected_digest": VALID_DIGEST,
            "manifest": _hardened_deployment(),
        },
    )
    with pytest.raises(NamespaceNotAllowedError):
        applier.apply_job(deploy_env)

    bad_sandbox = _make_envelope(
        job_type="ephemeral_sandbox_check",
        target_namespace="acme-dev",
        payload={"job_spec": _hardened_deployment()},
    )
    with pytest.raises(NamespaceNotAllowedError):
        applier.apply_job(bad_sandbox)

    # Sandbox check rejects mutable container or initContainer image!
    mutable_sandbox = _make_envelope(
        job_type="ephemeral_sandbox_check",
        target_namespace="automatos-sandbox",
        payload={"job_spec": _hardened_sandbox_job(init_image="busybox:latest")},
    )
    with pytest.raises(ImageAttestationError):
        applier.apply_job(mutable_sandbox)

    # Sandbox check rejects non-Job kind, mismatched metadata.namespace, automountSA, writable rootfs, sidecars/pullSecrets, non-mappings
    for bad_spec, exc_cls in (
        (_hardened_sandbox_job(kind="Deployment"), JobRejectedError),
        (_hardened_sandbox_job(namespace="acme-prod"), NamespaceNotAllowedError),
        (_hardened_sandbox_job(automount_sa=True), JobRejectedError),
        (_hardened_sandbox_job(read_only_root_fs=False), SecurityContextViolationError),
    ):
        with pytest.raises(exc_cls):
            applier.apply_job(_make_envelope(
                job_type="ephemeral_sandbox_check",
                target_namespace="automatos-sandbox",
                payload={"job_spec": bad_spec},
            ))

    for field, bad_val in (
        ("ephemeralContainers", [{"name": "dbg", "image": VALID_IMAGE}]),
        ("imagePullSecrets", [{"name": "regcred"}]),
        ("volumes", ["not-a-mapping"]),
    ):
        mutated = _hardened_sandbox_job()
        mutated["spec"]["template"]["spec"][field] = bad_val
        with pytest.raises(JobRejectedError):
            applier.apply_job(_make_envelope(
                job_type="ephemeral_sandbox_check",
                target_namespace="automatos-sandbox",
                payload={"job_spec": mutated},
            ))

    ok_sandbox = _make_envelope(
        job_type="ephemeral_sandbox_check",
        target_namespace="automatos-sandbox",
        payload={"job_spec": _hardened_sandbox_job(init_image=VALID_IMAGE)},
    )
    res = applier.apply_job(ok_sandbox)
    assert res.status == "succeeded"
    assert len(k8s.sandbox_jobs) == 1


@pytest.mark.parametrize("secret_name", [
    "automatos-agent-identity",
    "sh.helm.release.v1.foo",
    "sh.helm.release.v1.automatos-agent.v2",
    "unlisted-db-secret",
    "acme-*",
    "acme-?",
])
def test_applier_rejects_non_managed_and_forbidden_secrets(secret_name: str) -> None:
    bundle = generate_key_bundle("k1-1")
    k8s = StubK8sClient()
    applier = K8sJobApplier(_make_config(), k8s, {"k1-1": bundle.x25519_private})
    box = seal_secret_box(
        bundle.x25519_public_b64(),
        b'{"TOKEN":"abc"}',
        kid="k1-1",
        aad_context=f"cl-1:acme-prod:{secret_name}",
    )

    env = _make_envelope(
        job_type="sync_secret",
        target_namespace="acme-prod",
        payload={"secret_name": secret_name, "sealed_secret": box},
    )
    with pytest.raises(SecretNotAllowedError):
        applier.apply_job(env)
    assert k8s.secrets == {}


def test_applier_rejects_mutable_tags_init_containers_and_privileged_containers() -> None:
    bundle = generate_key_bundle("k1-1")
    k8s = StubK8sClient()
    applier = K8sJobApplier(_make_config(), k8s, {"k1-1": bundle.x25519_private})

    # Mutable main container tag rejected
    with pytest.raises(ImageAttestationError):
        applier.apply_job(_make_envelope(
            job_type="deploy",
            target_namespace="acme-dev",
            payload={
                "deployment_name": "factory-sim",
                "image": "ghcr.io/acme/factory-sim:latest",
                "expected_digest": VALID_DIGEST,
                "manifest": _hardened_deployment("ghcr.io/acme/factory-sim:latest"),
            },
        ))

    # Mutable initContainer tag rejected even when main container is attested!
    with pytest.raises(ImageAttestationError):
        applier.apply_job(_make_envelope(
            job_type="deploy",
            target_namespace="acme-dev",
            payload={
                "deployment_name": "factory-sim",
                "image": VALID_IMAGE,
                "expected_digest": VALID_DIGEST,
                "manifest": _hardened_deployment(VALID_IMAGE, init_image="alpine:3.20"),
            },
        ))

    # Digest mismatch rejected
    with pytest.raises(ImageAttestationError):
        applier.apply_job(_make_envelope(
            job_type="deploy",
            target_namespace="acme-dev",
            payload={
                "deployment_name": "factory-sim",
                "image": f"ghcr.io/acme/factory-sim@{OTHER_DIGEST}",
                "expected_digest": VALID_DIGEST,
                "manifest": _hardened_deployment(f"ghcr.io/acme/factory-sim@{OTHER_DIGEST}"),
            },
        ))

    # Privileged, non-root=false, allowPrivilegeEscalation=true, missing drop ALL rejected
    for bad_manifest in [
        _hardened_deployment(privileged=True),
        _hardened_deployment(run_as_non_root=False),
        _hardened_deployment(allow_priv_esc=True),
        _hardened_deployment(drop_caps=["NET_RAW"]),
    ]:
        with pytest.raises(SecurityContextViolationError):
            applier.apply_job(_make_envelope(
                job_type="deploy",
                target_namespace="acme-dev",
                payload={
                    "deployment_name": "factory-sim",
                    "image": VALID_IMAGE,
                    "expected_digest": VALID_DIGEST,
                    "manifest": bad_manifest,
                },
            ))


def test_x25519_sealed_secret_aad_binding_upsert_and_bytearray_zeroing() -> None:
    bundle = generate_key_bundle("k1-sec")
    k8s = StubK8sClient()
    captured_buffers: list[bytearray] = []

    applier = K8sJobApplier(
        _make_config(),
        k8s,
        {"k1-sec": bundle.x25519_private},
        buffer_observer=captured_buffers.append,
    )
    secret_payload = json.dumps({"NOTIFICATION_WEBHOOK_SECRET": "super-secret-hmac-value"}).encode("utf-8")
    box = seal_secret_box(
        bundle.x25519_public_b64(),
        secret_payload,
        kid="k1-sec",
        aad_context="cl-001:acme-prod:acme-webhook-secret",
    )
    assert box["alg"] == SEALED_SECRET_ALG
    assert set(box.keys()) == {"alg", "kid", "ephemeral_public_key", "salt", "iv", "aad", "ciphertext"}

    # Mismatched namespace/secret AAD must be rejected!
    wrong_aad_box = seal_secret_box(
        bundle.x25519_public_b64(),
        secret_payload,
        kid="k1-sec",
        aad_context="cl-001:acme-dev:acme-webhook-secret",
    )
    with pytest.raises(CryptoError, match="aad"):
        applier.apply_job(_make_envelope(
            job_type="sync_secret",
            target_namespace="acme-prod",
            payload={"secret_name": "acme-webhook-secret", "sealed_secret": wrong_aad_box},
        ))

    env = _make_envelope(
        job_type="sync_secret",
        target_namespace="acme-prod",
        payload={"secret_name": "acme-webhook-secret", "sealed_secret": box},
    )
    result = applier.apply_job(env)
    assert result.status == "succeeded"
    assert "super-secret-hmac-value" not in json.dumps(result.summary)

    stored = k8s.secrets[("acme-prod", "acme-webhook-secret")]
    decoded = base64.b64decode(stored["data"]["NOTIFICATION_WEBHOOK_SECRET"]).decode("utf-8")
    assert decoded == "super-secret-hmac-value"

    # CRITICAL INVARIANT: Decrypted bytearray MUST be overwritten with all zeros!
    assert len(captured_buffers) == 1
    assert len(captured_buffers[0]) == len(secret_payload)
    assert all(byte == 0 for byte in captured_buffers[0])

    # Even on K8s error, finally MUST still zero the buffer!
    k8s.fail_upsert_secret = True
    with pytest.raises(K8sApiError):
        applier.apply_job(env)
    assert len(captured_buffers) == 2
    assert all(byte == 0 for byte in captured_buffers[1])

    buf = bytearray(b"sensitive-key-material")
    zero_bytearray(buf)
    assert buf == bytearray(len(buf))


def test_deploy_automatic_rollback_on_unhealthy_rollout() -> None:
    bundle = generate_key_bundle("k1-1")
    k8s = StubK8sClient()
    k8s.deployments[("acme-prod", "factory-sim")] = _hardened_deployment()
    k8s.rollout_sequence = [
        RolloutStatus(
            ready=False, desired_replicas=2, ready_replicas=0,
            updated_replicas=1, available_replicas=0, revision=4,
            reason="CrashLoopBackOff", failed=False,
        ),
        RolloutStatus(
            ready=False, desired_replicas=2, ready_replicas=0,
            updated_replicas=1, available_replicas=0, revision=4,
            reason="ProgressDeadlineExceeded", failed=True,
        ),
    ]
    clock = FakeClock(start=100.0)
    applier = K8sJobApplier(
        _make_config(rollout_timeout_seconds=10),
        k8s,
        {"k1-1": bundle.x25519_private},
        clock=clock,
        sleep_fn=clock.advance,
    )
    progress_events: list[tuple[str, dict[str, Any]]] = []
    res = applier.apply_job(
        _make_envelope(
            job_type="deploy",
            target_namespace="acme-prod",
            payload={
                "deployment_name": "factory-sim",
                "image_ref": VALID_IMAGE,
                "image_digest": VALID_DIGEST,
                "manifest": _hardened_deployment(),
            },
        ),
        on_progress=lambda st, info: progress_events.append((st, info)),
    )
    assert res.status == "rolled_back"
    assert res.summary["rolled_back_to_revision"] == 3
    assert k8s.rollbacks == [("acme-prod", "factory-sim", 3)]
    assert len(progress_events) >= 1


# ---------------------------------------------------------------------------
# 5. Wire-Aligned Runner: Unwrapping, Report Isolation, Rotation & Restart Persistence
# ---------------------------------------------------------------------------

def test_runner_wire_protocol_rotation_report_isolation_and_restart_persistence() -> None:
    cp_priv = Ed25519PrivateKey.generate()
    cp_pub_b64 = base64.b64encode(
        cp_priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    ).decode("ascii")
    cp_kid = derive_control_plane_kid(cp_pub_b64)

    state: dict[str, Any] = {
        "register_calls": 0,
        "agent_ed25519_pub": None,
        "poll_cred": "amca_poll_v1",
        "reports": [],
        "poll_count": 0,
    }
    job1_env = sign_envelope_ed25519(
        _make_envelope(
            kid="k1-1111", nonce="nonce-job-1", job_id="job-1", job_type="deploy",
            target_namespace="acme-dev",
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
    job2_env = sign_envelope_ed25519(
        _make_envelope(
            kid="k1-1111", nonce="nonce-job-2", job_id="job-2", job_type="deploy",
            target_namespace="acme-stg",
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

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = request.content
        if path == "/api/v1/pdlc/clusters/register":
            state["register_calls"] += 1
            req_json = json.loads(body)
            state["agent_ed25519_pub"] = req_json["agent_public_key_ed25519"]
            return httpx.Response(200, json={
                "cluster": {
                    "allowed_namespaces": ["acme-dev", "acme-stg", "acme-prod"],
                    "managed_secret_names": ["acme-webhook-secret"],
                },
                "cluster_id": "cl-001",
                "key_id": "k1-1111",
                "poll_credential": state["poll_cred"],
                "poll_credential_expires_at": "2027-01-01T00:00:00Z",
                "control_plane_public_key_ed25519": cp_pub_b64,
            })

        assert request.headers["Authorization"] == f"Bearer {state['poll_cred']}"
        assert verify_pop_signature(
            state["agent_ed25519_pub"], "POST", path, body,
            timestamp=int(request.headers["X-Automatos-Timestamp"]),
            signature_b64=request.headers["X-Automatos-Pop-Signature"],
        )

        if path == "/api/v1/pdlc/clusters/cl-001/poll":
            state["poll_count"] += 1
            if state["poll_count"] == 1:
                state["poll_cred"] = "amca_poll_v2"
                return httpx.Response(200, json={
                    "jobs": [
                        {"id": "job-1", "signed_envelope": job1_env},
                        {"id": "job-2", "signed_envelope": job2_env},
                    ],
                    "rotated_poll_credential": "amca_poll_v2",
                    "poll_credential_expires_at": "2027-02-01T00:00:00Z",
                })
            if state["poll_count"] == 2:
                return httpx.Response(200, json={
                    "jobs": [{"id": "job-1", "signed_envelope": job1_env}],
                    "rotate_keys_requested": True,
                })
            return httpx.Response(200, json={"jobs": []})

        if path.endswith("/report"):
            req_json = json.loads(body)
            # Strict match to ReportClusterJobRequest (extra="forbid")!
            assert set(req_json.keys()) == {"status", "result_summary"}
            state["reports"].append((path, req_json))
            # Simulate 409 on job-1 final report -> MUST NOT abort job-2!
            if path.endswith("/job-1/report") and req_json["status"] == "succeeded":
                return httpx.Response(409, json={"detail": "Already terminal"})
            return httpx.Response(200, json={"job": {"status": req_json["status"]}})

        if path == "/api/v1/pdlc/clusters/cl-001/rotate-keys":
            req_json = json.loads(body)
            state["agent_ed25519_pub"] = req_json["agent_public_key_ed25519"]
            state["poll_cred"] = "amca_poll_v3_after_rotate"
            return httpx.Response(200, json={
                "key_id": "k2-2222",
                "poll_credential": "amca_poll_v3_after_rotate",
                "poll_credential_expires_at": "2027-03-01T00:00:00Z",
            })

        return httpx.Response(404)

    cfg = _make_config()
    k8s = StubK8sClient()
    cp_client = ControlPlaneClient(cfg, transport=httpx.MockTransport(handler))
    runner = ClusterAgentRunner(cfg, cp_client, k8s)

    # First boot registers and persists automatos-agent-identity Secret
    assert runner.bootstrap_or_load_identity() == "cl-001"
    assert state["register_calls"] == 1
    assert ("automatos-agent", "automatos-agent-identity") in k8s.secrets

    # Poll 1: unwraps signed_envelope, survives 409 on job-1 report, completes job-2!
    r1 = runner.poll_once()
    assert [r.status for r in r1] == ["succeeded", "succeeded"]

    # Poll 2: triggers rotate_keys_requested (adopts amca_poll_v3_after_rotate!) and rejects replay of job-1!
    r2 = runner.poll_once()
    assert len(r2) == 1 and r2[0].status == "failed" and "Replayed" in r2[0].summary["error"]
    assert runner.key_bundle.key_id == "k2-2222"

    # Simulated Pod Restart: new runner instance loads persisted identity -> ZERO extra /register calls!
    restarted_runner = ClusterAgentRunner(cfg, cp_client, k8s)
    assert restarted_runner.bootstrap_or_load_identity() == "cl-001"
    assert state["register_calls"] == 1
    assert restarted_runner.key_bundle.key_id == "k2-2222"
    # Restarted runner polls successfully with rotated key & poll credential!
    assert restarted_runner.poll_once() == []


# ---------------------------------------------------------------------------
# 6. Zero Listening Sockets & Hardened Dockerfile Invariants
# ---------------------------------------------------------------------------

def test_agent_source_has_zero_inbound_listening_sockets_and_hardened_dockerfile() -> None:
    forbidden_modules = {"http.server", "socketserver", "uvicorn", "fastapi", "flask", "aiohttp"}
    forbidden_attrs = {"bind", "listen", "serve_forever", "start_server"}

    agent_dir = AGENT_ROOT / "agent"
    py_files = sorted(agent_dir.glob("*.py"))
    assert py_files

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden_modules, f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in forbidden_modules, f"{py_file} imports {node.module}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"{py_file} calls .{node.attr}"

    dockerfile_text = (AGENT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER 10001:10001" in dockerfile_text
    for line in dockerfile_text.splitlines():
        assert not line.strip().upper().startswith("EXPOSE"), f"Forbidden EXPOSE in Dockerfile: {line}"
