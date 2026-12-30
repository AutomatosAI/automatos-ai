"""Pluggable Kubernetes REST API client using in-cluster ServiceAccount auth."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import httpx

SA_TOKEN_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
SA_CA_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
REVISION_ANNOTATION = "deployment.kubernetes.io/revision"


class K8sApiError(RuntimeError):
    """Raised when an outbound Kubernetes API request fails."""


@dataclass(frozen=True)
class RolloutStatus:
    """Snapshot of a Deployment's rollout readiness."""

    ready: bool
    desired_replicas: int
    ready_replicas: int
    updated_replicas: int
    available_replicas: int
    revision: Optional[int] = None
    reason: str = ""
    failed: bool = False


class K8sClientProtocol(Protocol):
    """Minimal namespace-scoped Kubernetes API surface used by K8sJobApplier."""

    def get_deployment(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        ...

    def apply_deployment(
        self, namespace: str, name: str, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        ...

    def patch_deployment_annotations(
        self, namespace: str, name: str, annotations: dict[str, str]
    ) -> dict[str, Any]:
        ...

    def rollback_deployment(
        self, namespace: str, name: str, target_revision: Optional[int] = None
    ) -> dict[str, Any]:
        ...

    def get_deployment_rollout_status(self, namespace: str, name: str) -> RolloutStatus:
        ...

    def upsert_configmap(
        self, namespace: str, name: str, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        ...

    def upsert_secret(
        self,
        namespace: str,
        name: str,
        data_b64: dict[str, str],
        labels: dict[str, str],
    ) -> dict[str, Any]:
        ...

    def get_secret(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        ...

    def run_sandbox_job(
        self, namespace: str, job_spec: dict[str, Any], timeout_seconds: int
    ) -> dict[str, Any]:
        ...


def _parse_revision(obj: dict[str, Any]) -> Optional[int]:
    annotations = obj.get("metadata", {}).get("annotations") or {}
    raw = annotations.get(REVISION_ANNOTATION)
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _extract_rollout_status(dep: dict[str, Any]) -> RolloutStatus:
    spec = dep.get("spec") or {}
    status = dep.get("status") or {}
    desired = int(spec.get("replicas", 1))
    ready = int(status.get("readyReplicas", 0))
    updated = int(status.get("updatedReplicas", 0))
    available = int(status.get("availableReplicas", 0))
    observed_gen = status.get("observedGeneration")
    gen = (dep.get("metadata") or {}).get("generation")

    reason = ""
    failed = False
    for cond in status.get("conditions") or []:
        if cond.get("type") == "Progressing" and cond.get("status") == "False":
            reason = str(cond.get("reason") or "ProgressDeadlineExceeded")
            failed = True

    gen_ok = gen is None or observed_gen == gen
    is_ready = gen_ok and updated >= desired and ready >= desired and available >= desired
    return RolloutStatus(
        ready=is_ready,
        desired_replicas=desired,
        ready_replicas=ready,
        updated_replicas=updated,
        available_replicas=available,
        revision=_parse_revision(dep),
        reason=reason,
        failed=failed,
    )


class InClusterK8sClient:
    """Outbound HTTPS REST client for the local kube-apiserver via ServiceAccount.

    Reloads the mounted projected ServiceAccount token per request when ``token``
    is not explicitly injected so Kubernetes 1-hour token rotations never cause 401.
    """

    def __init__(
        self,
        *,
        api_server_url: Optional[str] = None,
        token: Optional[str] = None,
        token_path: Optional[Path] = None,
        ca_cert_path: Optional[str] = None,
        timeout_seconds: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        host = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        self._base_url = (api_server_url or f"https://{host}:{port}").rstrip("/")
        self._token = token
        self._token_path: Optional[Path] = (
            token_path if token_path is not None else (None if token is not None else SA_TOKEN_PATH)
        )
        verify: str | bool = ca_cert_path or (str(SA_CA_PATH) if SA_CA_PATH.exists() else True)
        self._client = httpx.Client(
            base_url=self._base_url,
            verify=verify,
            timeout=timeout_seconds,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def _resolve_bearer_token(self) -> str:
        if self._token is not None:
            return self._token
        if self._token_path is None:
            raise K8sApiError("No ServiceAccount token or token_path configured")
        return self._token_path.read_text(encoding="utf-8").strip()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[dict[str, Any]] = None,
        content_type: str = "application/json",
        allow_404: bool = False,
    ) -> Optional[dict[str, Any]]:
        headers = {"Authorization": f"Bearer {self._resolve_bearer_token()}"}
        if json_body is not None:
            headers["Content-Type"] = content_type
        resp = self._client.request(method, path, json=json_body, headers=headers)
        if allow_404 and resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise K8sApiError(f"K8s API {method} {path} failed with HTTP {resp.status_code}")
        return resp.json() if resp.content else {}

    def get_deployment(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        path = f"/apis/apps/v1/namespaces/{namespace}/deployments/{name}"
        return self._request("GET", path, allow_404=True)

    def apply_deployment(
        self, namespace: str, name: str, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        existing = self.get_deployment(namespace, name)
        base = f"/apis/apps/v1/namespaces/{namespace}/deployments"
        if existing is None:
            return self._request("POST", base, json_body=manifest) or {}
        return (
            self._request(
                "PATCH",
                f"{base}/{name}",
                json_body=manifest,
                content_type="application/strategic-merge-patch+json",
            )
            or {}
        )

    def patch_deployment_annotations(
        self, namespace: str, name: str, annotations: dict[str, str]
    ) -> dict[str, Any]:
        """Patch Deployment pod template annotations (e.g. rollout-restart after secret sync)."""
        path = f"/apis/apps/v1/namespaces/{namespace}/deployments/{name}"
        patch = {"spec": {"template": {"metadata": {"annotations": dict(annotations)}}}}
        return (
            self._request(
                "PATCH",
                path,
                json_body=patch,
                content_type="application/strategic-merge-patch+json",
            )
            or {}
        )

    def _find_target_replicaset(
        self, namespace: str, name: str, target_revision: Optional[int]
    ) -> Optional[dict[str, Any]]:
        path = f"/apis/apps/v1/namespaces/{namespace}/replicasets"
        rs_list = (self._request("GET", path) or {}).get("items") or []
        owned = [
            rs for rs in rs_list
            if any(
                ref.get("kind") == "Deployment" and ref.get("name") == name
                for ref in (rs.get("metadata") or {}).get("ownerReferences") or []
            )
        ]
        numbered = [(rev, rs) for rs in owned if (rev := _parse_revision(rs)) is not None]
        if not numbered:
            return None
        if target_revision is not None:
            for rev, rs in numbered:
                if rev == target_revision:
                    return rs
        numbered.sort(key=lambda pair: pair[0], reverse=True)
        return numbered[1][1] if len(numbered) >= 2 else numbered[0][1]

    def rollback_deployment(
        self, namespace: str, name: str, target_revision: Optional[int] = None
    ) -> dict[str, Any]:
        target_rs = self._find_target_replicaset(namespace, name, target_revision)
        if target_rs is None:
            raise K8sApiError(f"No previous ReplicaSet found for {namespace}/{name}")
        template = (target_rs.get("spec") or {}).get("template")
        if not template:
            raise K8sApiError(f"Previous ReplicaSet for {namespace}/{name} lacks pod template")
        patch = {"spec": {"template": template}}
        path = f"/apis/apps/v1/namespaces/{namespace}/deployments/{name}"
        return (
            self._request(
                "PATCH", path, json_body=patch, content_type="application/strategic-merge-patch+json"
            )
            or {}
        )

    def get_deployment_rollout_status(self, namespace: str, name: str) -> RolloutStatus:
        dep = self.get_deployment(namespace, name)
        if dep is None:
            raise K8sApiError(f"Deployment {namespace}/{name} not found")
        return _extract_rollout_status(dep)

    def upsert_configmap(
        self, namespace: str, name: str, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        """Create or patch a namespace-scoped ConfigMap."""
        base = f"/api/v1/namespaces/{namespace}/configmaps"
        existing = self._request("GET", f"{base}/{name}", allow_404=True)
        if existing is None:
            return self._request("POST", base, json_body=manifest) or {}
        return (
            self._request(
                "PATCH",
                f"{base}/{name}",
                json_body=manifest,
                content_type="application/strategic-merge-patch+json",
            )
            or {}
        )

    def get_secret(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        path = f"/api/v1/namespaces/{namespace}/secrets/{name}"
        return self._request("GET", path, allow_404=True)

    def upsert_secret(
        self,
        namespace: str,
        name: str,
        data_b64: dict[str, str],
        labels: dict[str, str],
    ) -> dict[str, Any]:
        existing = self.get_secret(namespace, name)
        body = {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
            "type": "Opaque",
            "data": data_b64,
        }
        base = f"/api/v1/namespaces/{namespace}/secrets"
        if existing is None:
            return self._request("POST", base, json_body=body) or {}
        return (
            self._request(
                "PATCH",
                f"{base}/{name}",
                json_body={"metadata": {"labels": labels}, "data": data_b64},
                content_type="application/strategic-merge-patch+json",
            )
            or {}
        )

    def run_sandbox_job(
        self, namespace: str, job_spec: dict[str, Any], timeout_seconds: int
    ) -> dict[str, Any]:
        path = f"/apis/batch/v1/namespaces/{namespace}/jobs"
        created = self._request("POST", path, json_body=job_spec) or {}
        return {
            "job_name": (created.get("metadata") or {}).get("name", ""),
            "namespace": namespace,
            "timeout_seconds": timeout_seconds,
            "status": "submitted",
        }
