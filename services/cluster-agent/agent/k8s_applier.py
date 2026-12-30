"""Defense-in-depth Kubernetes job applier with local safety invariants."""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from agent.config import AgentConfig, is_forbidden_secret_name
from agent.crypto import unseal_secret_box, zero_bytearray
from agent.k8s_client import K8sApiError, K8sClientProtocol, RolloutStatus

DIGEST_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
IMAGE_DIGEST_PATTERN = re.compile(r"@(sha256:[0-9a-f]{64})$")

MANAGED_SECRET_LABELS = {
    "app.kubernetes.io/managed-by": "automatos-cluster-agent",
    "automatos.ai/managed-secret": "true",
}
VALID_JOB_TYPES = frozenset({"deploy", "sync_secret", "rollback", "ephemeral_sandbox_check"})
ROLLOUT_POLL_STEP_SECONDS = 2.0


class JobRejectedError(ValueError):
    """Base error raised when local defense-in-depth checks reject a job."""


class NamespaceNotAllowedError(JobRejectedError):
    """Raised when target_namespace is outside local allowed/sandbox namespaces."""


class SecretNotAllowedError(JobRejectedError):
    """Raised when a secret name is not in local managed_secret_names or is forbidden."""


class ImageAttestationError(JobRejectedError):
    """Raised when an image lacks an immutable @sha256: digest or mismatches attestation."""


class SecurityContextViolationError(JobRejectedError):
    """Raised when a pod/container template violates the non-root security baseline."""


@dataclass(frozen=True)
class JobApplyResult:
    """Structured outcome of applying a signed Cluster Agent job."""

    status: str  # "succeeded" | "failed" | "rolled_back"
    summary: dict[str, Any]


ProgressCallback = Callable[[str, dict[str, Any]], None]
BufferObserver = Callable[[bytearray], None]


def validate_attested_image(image: str, expected_digest: str) -> str:
    """Verify image uses an immutable @sha256: digest matching expected_digest."""
    expected = expected_digest.strip().lower()
    if not DIGEST_PATTERN.match(expected):
        raise ImageAttestationError(f"Invalid attested digest format: {expected_digest!r}")
    match = IMAGE_DIGEST_PATTERN.search(image.strip())
    if not match:
        raise ImageAttestationError(
            f"Image must be pinned to an immutable @sha256: digest, got: {image!r}"
        )
    actual = match.group(1).lower()
    if actual != expected:
        raise ImageAttestationError(
            f"Image digest {actual} does not match attested digest {expected}"
        )
    return actual


def _extract_pod_spec(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    spec = manifest.get("spec")
    if not isinstance(spec, Mapping):
        raise SecurityContextViolationError("Manifest missing spec")
    template = spec.get("template")
    if not isinstance(template, Mapping):
        raise SecurityContextViolationError("Manifest missing spec.template")
    pod_spec = template.get("spec")
    if not isinstance(pod_spec, Mapping):
        raise SecurityContextViolationError("Manifest missing spec.template.spec")
    return pod_spec


def _all_template_containers(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    pod_spec = _extract_pod_spec(manifest)
    raw_containers = pod_spec.get("containers")
    raw_inits = pod_spec.get("initContainers")
    if raw_containers is not None and not isinstance(raw_containers, list):
        raise JobRejectedError("spec.template.spec.containers must be a list")
    if raw_inits is not None and not isinstance(raw_inits, list):
        raise JobRejectedError("spec.template.spec.initContainers must be a list")
    combined = list(raw_containers or []) + list(raw_inits or [])
    for entry in combined:
        if not isinstance(entry, Mapping):
            raise JobRejectedError("Every container entry must be a mapping")
    return combined


def validate_pod_security_baseline(manifest: Mapping[str, Any]) -> None:
    """Enforce non-privileged, runAsNonRoot, allowPrivilegeEscalation=false, and drop ALL."""
    pod_spec = _extract_pod_spec(manifest)
    pod_sc = pod_spec.get("securityContext") or {}
    if pod_sc.get("runAsNonRoot") is False:
        raise SecurityContextViolationError("Pod securityContext.runAsNonRoot cannot be false")
    pod_non_root = pod_sc.get("runAsNonRoot") is True

    containers = _all_template_containers(manifest)
    if not containers:
        raise SecurityContextViolationError("Pod template must declare at least one container")

    for container in containers:
        name = str(container.get("name") or "<unnamed>")
        sc = container.get("securityContext") or {}
        if sc.get("privileged") is True:
            raise SecurityContextViolationError(f"Container {name!r} must not run privileged")
        if sc.get("runAsNonRoot") is False or (not pod_non_root and sc.get("runAsNonRoot") is not True):
            raise SecurityContextViolationError(f"Container {name!r} must set runAsNonRoot: true")
        if sc.get("allowPrivilegeEscalation") is not False:
            raise SecurityContextViolationError(
                f"Container {name!r} must set allowPrivilegeEscalation: false"
            )
        drops = (sc.get("capabilities") or {}).get("drop") or []
        if "ALL" not in [str(item).upper() for item in drops]:
            raise SecurityContextViolationError(
                f"Container {name!r} must drop ALL capabilities"
            )


def _validate_manifest_images(
    manifest: Mapping[str, Any],
    expected_digest: Optional[str] = None,
) -> None:
    """Enforce immutable @sha256: digests on BOTH containers and initContainers."""
    containers = _all_template_containers(manifest)
    if not containers:
        raise ImageAttestationError("Manifest contains no containers")
    matched_expected = expected_digest is None
    for container in containers:
        img = str(container.get("image") or "").strip()
        match = IMAGE_DIGEST_PATTERN.search(img)
        if not match:
            raise ImageAttestationError(f"Container image must use @sha256: digest: {img!r}")
        if expected_digest is not None and match.group(1).lower() == expected_digest.lower():
            matched_expected = True
    if not matched_expected:
        raise ImageAttestationError("No container in manifest matches attested expected_digest")


def _assert_no_secret_refs(manifest: Mapping[str, Any]) -> None:
    """Reject any Kubernetes Secret envFrom, secretKeyRef, or volume mount inside a sandbox Job."""
    pod_spec = _extract_pod_spec(manifest)
    volumes = pod_spec.get("volumes")
    if volumes is not None and not isinstance(volumes, list):
        raise JobRejectedError("ephemeral_sandbox_check spec.template.spec.volumes must be a list")
    for vol in volumes or ():
        if not isinstance(vol, Mapping):
            raise JobRejectedError("ephemeral_sandbox_check volume entries must be mappings")
        if vol.get("secret"):
            raise SecretNotAllowedError("ephemeral_sandbox_check forbids Secret volume mounts")
        _assert_no_projected_secrets(vol.get("projected"))
    for container in _all_template_containers(manifest):
        _assert_container_no_secret_refs(container)


def _assert_no_projected_secrets(proj: Any) -> None:
    if proj is None:
        return
    if not isinstance(proj, Mapping):
        raise JobRejectedError("ephemeral_sandbox_check projected volume must be a mapping")
    sources = proj.get("sources")
    if sources is not None and not isinstance(sources, list):
        raise JobRejectedError("ephemeral_sandbox_check projected.sources must be a list")
    for src in sources or ():
        if not isinstance(src, Mapping):
            raise JobRejectedError("ephemeral_sandbox_check projected.sources entries must be mappings")
        if src.get("secret"):
            raise SecretNotAllowedError("ephemeral_sandbox_check forbids projected Secret volume mounts")


def _assert_container_no_secret_refs(container: Mapping[str, Any]) -> None:
    env_from = container.get("envFrom")
    if env_from is not None and not isinstance(env_from, list):
        raise JobRejectedError("ephemeral_sandbox_check container envFrom must be a list")
    for entry in env_from or ():
        if not isinstance(entry, Mapping):
            raise JobRejectedError("ephemeral_sandbox_check envFrom entries must be mappings")
        if entry.get("secretRef"):
            raise SecretNotAllowedError("ephemeral_sandbox_check forbids envFrom.secretRef")
    env_list = container.get("env")
    if env_list is not None and not isinstance(env_list, list):
        raise JobRejectedError("ephemeral_sandbox_check container env must be a list")
    for env_item in env_list or ():
        if not isinstance(env_item, Mapping):
            raise JobRejectedError("ephemeral_sandbox_check env entries must be mappings")
        value_from = env_item.get("valueFrom")
        if isinstance(value_from, Mapping) and value_from.get("secretKeyRef"):
            raise SecretNotAllowedError("ephemeral_sandbox_check forbids env.valueFrom.secretKeyRef")


def _validate_sandbox_job_spec(namespace: str, job_spec: Mapping[str, Any]) -> None:
    """Enforce strict Job kind, namespace isolation, non-automounted SA, read-only rootfs, and no sidecars/pullSecrets."""
    if job_spec.get("kind") != "Job":
        raise JobRejectedError(f"ephemeral_sandbox_check requires kind='Job', got {job_spec.get('kind')!r}")
    meta = job_spec.get("metadata")
    if meta is not None and not isinstance(meta, Mapping):
        raise JobRejectedError("ephemeral_sandbox_check metadata must be a mapping")
    meta_ns = meta.get("namespace") if isinstance(meta, Mapping) else None
    if meta_ns not in (None, namespace):
        raise NamespaceNotAllowedError(
            f"ephemeral_sandbox_check metadata.namespace {meta_ns!r} must match {namespace!r}"
        )
    pod_spec = _extract_pod_spec(job_spec)
    if pod_spec.get("automountServiceAccountToken") is not False:
        raise JobRejectedError("ephemeral_sandbox_check must set automountServiceAccountToken: false")
    if pod_spec.get("ephemeralContainers"):
        raise JobRejectedError("ephemeral_sandbox_check forbids ephemeralContainers")
    if pod_spec.get("imagePullSecrets"):
        raise JobRejectedError("ephemeral_sandbox_check forbids imagePullSecrets")
    for container in _all_template_containers(job_spec):
        sc = container.get("securityContext")
        if not isinstance(sc, Mapping) or sc.get("readOnlyRootFilesystem") is not True:
            raise SecurityContextViolationError(
                f"Sandbox container {container.get('name')!r} must set readOnlyRootFilesystem: true"
            )


def _encode_secret_entries(plaintext_buf: bytearray, default_key: str) -> dict[str, str]:
    text = plaintext_buf.decode("utf-8")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return {
            str(k): base64.b64encode(str(v).encode("utf-8")).decode("ascii")
            for k, v in parsed.items()
        }
    return {default_key: base64.b64encode(bytes(plaintext_buf)).decode("ascii")}


class K8sJobApplier:
    """Applies verified signed jobs against Kubernetes with local defense-in-depth."""

    def __init__(
        self,
        config: AgentConfig,
        k8s_client: K8sClientProtocol,
        x25519_private_keys: Mapping[str, X25519PrivateKey],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        buffer_observer: Optional[BufferObserver] = None,
    ) -> None:
        self._config = config
        self._k8s = k8s_client
        self._x25519_keys: dict[str, X25519PrivateKey] = dict(x25519_private_keys)
        self._clock = clock
        self._sleep = sleep_fn
        self._buffer_observer = buffer_observer

    def register_x25519_key(self, kid: str, private_key: X25519PrivateKey) -> None:
        """Register an additional X25519 decryption key (used during key rotation)."""
        self._x25519_keys[kid] = private_key

    def _validate_namespace(self, job_type: str, target_namespace: str) -> None:
        ns = target_namespace.strip()
        if not ns:
            raise NamespaceNotAllowedError("target_namespace must not be empty")
        if job_type == "ephemeral_sandbox_check":
            sandbox_ns = self._config.sandbox_namespace
            if not sandbox_ns or ns != sandbox_ns:
                raise NamespaceNotAllowedError(
                    f"ephemeral_sandbox_check only allowed in sandbox namespace {sandbox_ns!r}"
                )
            if ns in self._config.allowed_namespaces:
                raise NamespaceNotAllowedError("sandbox_namespace must not overlap allowed_namespaces")
            return
        if ns not in self._config.allowed_namespaces:
            raise NamespaceNotAllowedError(
                f"Namespace {ns!r} is not in local allowed_namespaces"
            )

    def apply_job(
        self,
        envelope: Mapping[str, Any],
        *,
        on_progress: Optional[ProgressCallback] = None,
    ) -> JobApplyResult:
        """Validate local safety invariants and execute a verified job envelope."""
        job_type = str(envelope.get("job_type") or "").strip()
        if job_type not in VALID_JOB_TYPES:
            raise JobRejectedError(f"Unsupported job_type: {job_type!r}")
        target_ns = str(envelope.get("target_namespace") or "").strip()
        self._validate_namespace(job_type, target_ns)
        payload = envelope.get("payload")
        if not isinstance(payload, Mapping):
            raise JobRejectedError("Job payload must be an object")

        if job_type == "deploy":
            return self._apply_deploy(target_ns, payload, on_progress)
        if job_type == "sync_secret":
            return self._apply_sync_secret(target_ns, payload)
        if job_type == "rollback":
            return self._apply_rollback(target_ns, payload)
        return self._apply_sandbox_check(target_ns, payload)

    def _wait_for_rollout(
        self,
        namespace: str,
        name: str,
        on_progress: Optional[ProgressCallback],
    ) -> RolloutStatus:
        deadline = self._clock() + float(self._config.rollout_timeout_seconds)
        latest = self._k8s.get_deployment_rollout_status(namespace, name)
        while not latest.ready and not latest.failed and self._clock() < deadline:
            if on_progress is not None:
                on_progress("running", {
                    "deployment": name,
                    "namespace": namespace,
                    "ready_replicas": latest.ready_replicas,
                    "desired_replicas": latest.desired_replicas,
                })
            self._sleep(min(ROLLOUT_POLL_STEP_SECONDS, max(0.0, deadline - self._clock())))
            latest = self._k8s.get_deployment_rollout_status(namespace, name)
        return latest

    def _existing_revision(self, namespace: str, deployment_name: str) -> Optional[int]:
        existing = self._k8s.get_deployment(namespace, deployment_name)
        if not existing:
            return None
        annotations = (existing.get("metadata") or {}).get("annotations") or {}
        raw_rev = annotations.get("deployment.kubernetes.io/revision")
        return int(raw_rev) if raw_rev is not None else None

    def _apply_optional_configmap(self, namespace: str, payload: Mapping[str, Any]) -> Optional[str]:
        cm_manifest = payload.get("configmap_manifest")
        if cm_manifest is None:
            return None
        if not isinstance(cm_manifest, Mapping):
            raise JobRejectedError("configmap_manifest must be an object")
        if str(cm_manifest.get("kind") or "").strip() != "ConfigMap":
            raise JobRejectedError("configmap_manifest must have kind: ConfigMap")
        meta = cm_manifest.get("metadata")
        if not isinstance(meta, Mapping) or not str(meta.get("name") or "").strip():
            raise JobRejectedError("configmap_manifest requires metadata.name")
        cm_ns = str(meta.get("namespace") or "").strip()
        if cm_ns and cm_ns != namespace:
            raise NamespaceNotAllowedError(
                f"ConfigMap namespace {cm_ns!r} does not match target_namespace {namespace!r}"
            )
        cm_name = str(meta["name"]).strip()
        self._k8s.upsert_configmap(namespace, cm_name, dict(cm_manifest))
        return cm_name

    def _apply_deploy(
        self,
        namespace: str,
        payload: Mapping[str, Any],
        on_progress: Optional[ProgressCallback],
    ) -> JobApplyResult:
        deployment_name = str(payload.get("deployment_name") or payload.get("app_name") or "").strip()
        image = str(payload.get("image") or payload.get("image_ref") or "").strip()
        expected_digest = str(payload.get("expected_digest") or payload.get("image_digest") or "").strip()
        manifest = payload.get("manifest")
        if not deployment_name or not isinstance(manifest, Mapping):
            raise JobRejectedError("deploy payload requires deployment_name and manifest")

        digest = validate_attested_image(image, expected_digest)
        _validate_manifest_images(manifest, digest)
        validate_pod_security_baseline(manifest)

        cm_name = self._apply_optional_configmap(namespace, payload)
        prev_rev = self._existing_revision(namespace, deployment_name)
        self._k8s.apply_deployment(namespace, deployment_name, dict(manifest))
        status = self._wait_for_rollout(namespace, deployment_name, on_progress)
        summary: dict[str, Any] = {
            "deployment": deployment_name,
            "namespace": namespace,
            "digest": digest,
            "ready_replicas": status.ready_replicas,
            "desired_replicas": status.desired_replicas,
        }
        if cm_name:
            summary["configmap"] = cm_name
        if status.ready:
            summary["revision"] = status.revision
            return JobApplyResult(status="succeeded", summary=summary)

        self._k8s.rollback_deployment(namespace, deployment_name, target_revision=prev_rev)
        summary["reason"] = status.reason or "rollout_timeout"
        summary["rolled_back_to_revision"] = prev_rev
        return JobApplyResult(status="rolled_back", summary=summary)

    def _apply_optional_rollout_restart(
        self, namespace: str, payload: Mapping[str, Any]
    ) -> Optional[str]:
        restart_ann = payload.get("rollout_restart_annotation")
        deployment_name = str(payload.get("deployment_name") or "").strip()
        if not restart_ann or not deployment_name:
            return None
        if isinstance(restart_ann, Mapping):
            annotations = {str(k): str(v) for k, v in restart_ann.items()}
        else:
            annotations = {"kubectl.kubernetes.io/restartedAt": str(restart_ann)}
        self._k8s.patch_deployment_annotations(namespace, deployment_name, annotations)
        return deployment_name

    def _apply_sync_secret(self, namespace: str, payload: Mapping[str, Any]) -> JobApplyResult:
        secret_name = str(payload.get("secret_name") or "").strip()
        if is_forbidden_secret_name(secret_name):
            raise SecretNotAllowedError(f"Secret {secret_name!r} is strictly forbidden")
        if secret_name not in self._config.managed_secret_names:
            raise SecretNotAllowedError(
                f"Secret {secret_name!r} is not in local managed_secret_names"
            )
        sealed_secret = payload.get("sealed_secret")
        if not isinstance(sealed_secret, Mapping):
            raise JobRejectedError("sync_secret payload requires sealed_secret object")

        plaintext_buf = unseal_secret_box(
            self._x25519_keys,
            sealed_secret,
            expected_namespace=namespace,
            expected_secret_name=secret_name,
        )
        if self._buffer_observer is not None:
            self._buffer_observer(plaintext_buf)
        try:
            default_key = str(payload.get("secret_key") or "value")
            encoded = _encode_secret_entries(plaintext_buf, default_key)
            keys = sorted(encoded.keys())
            self._k8s.upsert_secret(namespace, secret_name, encoded, dict(MANAGED_SECRET_LABELS))
            restarted = self._apply_optional_rollout_restart(namespace, payload)
            summary: dict[str, Any] = {
                "secret_name": secret_name,
                "namespace": namespace,
                "keys": keys,
                "kid": str(sealed_secret.get("kid", "")),
            }
            if restarted:
                summary["restarted_deployment"] = restarted
            return JobApplyResult(status="succeeded", summary=summary)
        finally:
            zero_bytearray(plaintext_buf)

    def _apply_rollback(self, namespace: str, payload: Mapping[str, Any]) -> JobApplyResult:
        deployment_name = str(payload.get("deployment_name") or "").strip()
        if not deployment_name:
            raise JobRejectedError("rollback payload requires deployment_name")
        target_rev = payload.get("target_revision")
        parsed_rev = int(target_rev) if target_rev is not None else None
        try:
            self._k8s.rollback_deployment(namespace, deployment_name, target_revision=parsed_rev)
        except K8sApiError as exc:
            return JobApplyResult(
                status="failed",
                summary={"deployment": deployment_name, "namespace": namespace, "error": str(exc)},
            )
        return JobApplyResult(
            status="rolled_back",
            summary={
                "deployment": deployment_name,
                "namespace": namespace,
                "target_revision": parsed_rev,
            },
        )

    def _apply_sandbox_check(self, namespace: str, payload: Mapping[str, Any]) -> JobApplyResult:
        job_spec = payload.get("job_spec")
        if not isinstance(job_spec, Mapping):
            raise JobRejectedError("ephemeral_sandbox_check payload requires job_spec")
        _validate_sandbox_job_spec(namespace, job_spec)
        _validate_manifest_images(job_spec, expected_digest=None)
        validate_pod_security_baseline(job_spec)
        _assert_no_secret_refs(job_spec)
        timeout = int(payload.get("timeout_seconds") or self._config.rollout_timeout_seconds)
        result = self._k8s.run_sandbox_job(namespace, dict(job_spec), timeout_seconds=timeout)
        return JobApplyResult(status="succeeded", summary=result)
