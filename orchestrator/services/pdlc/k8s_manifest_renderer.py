"""PRD-326 Wave 1 (US-102, US-103): Deterministic hardened Kubernetes/Kustomize manifest renderer.

Renders namespace-scoped manifests for ``Deployment``, ``Service``, ``ConfigMap``,
``NetworkPolicy``, ``ResourceQuota``, optional ``PodDisruptionBudget`` (when
``replicas >= 2``), and zero-plaintext secret references (``ExternalSecret`` or
client-side public-key ``SealedSecret``).

Security invariants:
- Never emits plaintext ``kind: Secret`` with ``data`` or ``stringData``.
- Never accepts arbitrary user-supplied egress hosts; egress is derived strictly
  from ``config.AUTOMATOS_PUBLIC_WEBHOOK_HOST`` (DNS-only for ``sandbox``).
- Every Pod enforces ``runAsNonRoot: true``, ``readOnlyRootFilesystem: true``,
  ``allowPrivilegeEscalation: false``, ``capabilities.drop: ["ALL"]``, and
  ``automountServiceAccountToken: false``.
"""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence
from urllib.parse import urlparse

import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from config import config
from core.models.pdlc_environments import GUARDRAIL_SANDBOX

SECRET_SYNC_EXTERNAL_SECRETS = "external_secrets"
SECRET_SYNC_SEALED_SECRETS = "sealed_secrets"
SECRET_SYNC_CLUSTER_AGENT = "cluster_agent"
ALLOWED_SECRET_SYNC_MODES = frozenset({
    SECRET_SYNC_EXTERNAL_SECRETS,
    SECRET_SYNC_SEALED_SECRETS,
    SECRET_SYNC_CLUSTER_AGENT,
})

_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_SECRET_VALUE_PATTERNS = (
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
_DEFAULT_QUOTA: Dict[str, str] = {
    "requests.cpu": "500m",
    "requests.memory": "512Mi",
    "limits.cpu": "1",
    "limits.memory": "1Gi",
    "pods": "4",
}


class ManifestSecurityError(ValueError):
    """Raised when manifest inputs violate zero-plaintext-secret or hardening invariants."""


def sanitize_dns_slug(raw: str, *, fallback: str = "app", max_len: int = 48) -> str:
    """Convert an arbitrary name into a safe RFC-1123 lowercase DNS label."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", str(raw or "").strip().lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)[:max_len].strip("-")
    if not cleaned or not _DNS_LABEL_RE.match(cleaned):
        return fallback
    return cleaned


def derive_server_egress_hosts(guardrail_mode: str) -> List[str]:
    """Derive allowed HTTPS egress hosts strictly from server config (empty for sandbox)."""
    if guardrail_mode == GUARDRAIL_SANDBOX:
        return []
    raw = str(getattr(config, "AUTOMATOS_PUBLIC_WEBHOOK_HOST", "") or "").strip()
    if not raw:
        return []
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").strip().lower()
    if not host or any(ch.isspace() for ch in host):
        return []
    return [host]


def _dump_yaml(doc: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(doc), sort_keys=False, default_flow_style=False)


def _assert_no_plaintext_secret(rendered_files: Mapping[str, str]) -> None:
    for filename, content in rendered_files.items():
        for pattern in _SECRET_VALUE_PATTERNS:
            if pattern.search(content):
                raise ManifestSecurityError(f"Secret-like token detected in rendered manifest '{filename}'.")
        for doc in yaml.safe_load_all(content):
            if not isinstance(doc, Mapping):
                continue
            if str(doc.get("kind") or "") == "Secret" and (doc.get("data") or doc.get("stringData")):
                raise ManifestSecurityError(
                    f"Plaintext Kubernetes Secret with data/stringData is forbidden ('{filename}')."
                )


def _deployment_doc(
    app_slug: str, namespace: str, env_name: str, image_ref: str, replicas: int,
) -> Dict[str, Any]:
    labels = {"app.kubernetes.io/name": app_slug, "automatos.ai/env": env_name}
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": app_slug, "namespace": namespace, "labels": labels},
        "spec": {
            "replicas": max(1, int(replicas)),
            "selector": {"matchLabels": labels},
            "template": {
                "metadata": {"labels": labels},
                "spec": {
                    "automountServiceAccountToken": False,
                    "securityContext": {
                        "runAsNonRoot": True,
                        "runAsUser": 10001,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "containers": [{
                        "name": app_slug,
                        "image": image_ref,
                        "imagePullPolicy": "IfNotPresent",
                        "ports": [{"name": "http", "containerPort": 8080}],
                        "envFrom": [{"configMapRef": {"name": f"{app_slug}-config"}}],
                        "securityContext": {
                            "runAsNonRoot": True,
                            "readOnlyRootFilesystem": True,
                            "allowPrivilegeEscalation": False,
                            "capabilities": {"drop": ["ALL"]},
                        },
                        "resources": {
                            "requests": {"cpu": "100m", "memory": "128Mi"},
                            "limits": {"cpu": "500m", "memory": "512Mi"},
                        },
                    }],
                },
            },
        },
    }


def _service_doc(app_slug: str, namespace: str, env_name: str) -> Dict[str, Any]:
    labels = {"app.kubernetes.io/name": app_slug, "automatos.ai/env": env_name}
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": app_slug, "namespace": namespace, "labels": labels},
        "spec": {
            "type": "ClusterIP",
            "selector": labels,
            "ports": [{"name": "http", "port": 80, "targetPort": "http"}],
        },
    }


def _configmap_doc(app_slug: str, namespace: str, env_name: str, guardrail_mode: str) -> Dict[str, Any]:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": f"{app_slug}-config", "namespace": namespace},
        "data": {
            "APP_ENV": env_name,
            "EMAIL_MODE": guardrail_mode,
        },
    }


def _network_policy_doc(
    app_slug: str, namespace: str, env_name: str, guardrail_mode: str, egress_hosts: Sequence[str],
) -> Dict[str, Any]:
    dns_rule: Dict[str, Any] = {
        "ports": [{"protocol": "UDP", "port": 53}, {"protocol": "TCP", "port": 53}],
    }
    egress: List[Dict[str, Any]] = [dns_rule]
    annotations: Dict[str, str] = {"automatos.ai/guardrail-mode": guardrail_mode}
    if guardrail_mode != GUARDRAIL_SANDBOX and egress_hosts:
        annotations["automatos.ai/allowed-egress-hosts"] = ",".join(egress_hosts)
        egress.append({"ports": [{"protocol": "TCP", "port": 443}]})
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": f"{app_slug}-egress", "namespace": namespace, "annotations": annotations},
        "spec": {
            "podSelector": {"matchLabels": {"app.kubernetes.io/name": app_slug, "automatos.ai/env": env_name}},
            "policyTypes": ["Egress"],
            "egress": egress,
        },
    }


def _resource_quota_doc(app_slug: str, namespace: str, quota: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    hard = {str(k): str(v) for k, v in (quota or _DEFAULT_QUOTA).items()}
    return {
        "apiVersion": "v1",
        "kind": "ResourceQuota",
        "metadata": {"name": f"{app_slug}-quota", "namespace": namespace},
        "spec": {"hard": hard},
    }


def _pdb_doc(app_slug: str, namespace: str, env_name: str) -> Dict[str, Any]:
    labels = {"app.kubernetes.io/name": app_slug, "automatos.ai/env": env_name}
    return {
        "apiVersion": "policy/v1",
        "kind": "PodDisruptionBudget",
        "metadata": {"name": f"{app_slug}-pdb", "namespace": namespace},
        "spec": {"minAvailable": 1, "selector": {"matchLabels": labels}},
    }


def _external_secret_doc(
    app_slug: str, namespace: str, env_name: str, workspace_slug: str,
    *, store_name: str, store_kind: str,
) -> Dict[str, Any]:
    remote_key = f"automatos/{workspace_slug}/{app_slug}/{env_name}/webhook"
    return {
        "apiVersion": "external-secrets.io/v1beta1",
        "kind": "ExternalSecret",
        "metadata": {"name": f"{app_slug}-webhook-secret", "namespace": namespace},
        "spec": {
            "refreshInterval": "1h",
            "secretStoreRef": {"name": store_name, "kind": store_kind},
            "target": {"name": f"{app_slug}-webhook-secret", "creationPolicy": "Owner"},
            "dataFrom": [{"extract": {"key": remote_key}}],
        },
    }


def _load_public_rsa_key(cert_or_key_pem: str) -> rsa.RSAPublicKey:
    raw = cert_or_key_pem.strip()
    if "PRIVATE KEY" in raw.upper():
        raise ManifestSecurityError("SealedSecret configuration must use a public certificate/key, never a private key.")
    data = raw.encode("utf-8")
    try:
        if "BEGIN CERTIFICATE" in raw:
            pub = x509.load_pem_x509_certificate(data).public_key()
        else:
            pub = serialization.load_pem_public_key(data)
    except (ValueError, TypeError) as exc:
        raise ManifestSecurityError(f"Invalid SealedSecret public PEM: {exc}") from None
    if not isinstance(pub, rsa.RSAPublicKey) or pub.key_size < 2048:
        raise ManifestSecurityError("SealedSecret public key must be RSA >= 2048 bits.")
    return pub


def _sealed_secret_doc(
    app_slug: str, namespace: str, *, cert_pem: Optional[str], encrypted_data: Optional[Mapping[str, str]],
) -> Dict[str, Any]:
    sealed: Dict[str, str] = {}
    if encrypted_data:
        sealed = {str(k): str(v) for k, v in encrypted_data.items()}
    elif cert_pem:
        pub = _load_public_rsa_key(cert_pem)
        placeholder = hashlib.sha256(f"{namespace}:{app_slug}:managed".encode("utf-8")).digest()
        cipher = pub.encrypt(
            placeholder,
            padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
        )
        sealed["NOTIFICATION_WEBHOOK_SECRET"] = base64.b64encode(cipher).decode("ascii")
    else:
        raise ManifestSecurityError("sealed_secrets mode requires sealed_secret_cert_pem or pre-sealed encrypted_data.")
    return {
        "apiVersion": "bitnami.com/v1alpha1",
        "kind": "SealedSecret",
        "metadata": {"name": f"{app_slug}-webhook-secret", "namespace": namespace},
        "spec": {
            "encryptedData": sealed,
            "template": {"metadata": {"name": f"{app_slug}-webhook-secret", "namespace": namespace}},
        },
    }


def _render_secret_manifest(
    secret_sync_mode: str, app_slug: str, namespace: str, env_name: str, workspace_slug: str,
    bridge_config: Mapping[str, Any], encrypted_data: Optional[Mapping[str, str]],
) -> tuple[str, str]:
    if secret_sync_mode not in ALLOWED_SECRET_SYNC_MODES:
        raise ManifestSecurityError(
            f"Unsupported secret_sync mode '{secret_sync_mode}'. Plaintext secrets are forbidden."
        )
    if secret_sync_mode == SECRET_SYNC_SEALED_SECRETS:
        doc = _sealed_secret_doc(
            app_slug, namespace,
            cert_pem=bridge_config.get("sealed_secret_cert_pem"),
            encrypted_data=encrypted_data,
        )
        return "sealedsecret.yaml", _dump_yaml(doc)
    store_name = str(bridge_config.get("secret_store_name") or "automatos-secrets").strip()
    store_kind = str(bridge_config.get("secret_store_kind") or "ClusterSecretStore").strip()
    doc = _external_secret_doc(
        app_slug, namespace, env_name, workspace_slug, store_name=store_name, store_kind=store_kind,
    )
    return "externalsecret.yaml", _dump_yaml(doc)


def render_environment_manifests(
    *,
    app_slug: str,
    workspace_slug: str,
    env_name: str,
    namespace: str,
    guardrail_mode: str,
    replicas: int,
    image_ref: str,
    resource_quota: Optional[Mapping[str, Any]] = None,
    secret_sync_mode: str = SECRET_SYNC_EXTERNAL_SECRETS,
    bridge_config: Optional[Mapping[str, Any]] = None,
    encrypted_data: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Render deterministic Kustomize/K8s YAML manifests for one environment stage."""
    clean_app = sanitize_dns_slug(app_slug)
    clean_ws = sanitize_dns_slug(workspace_slug, fallback="workspace")
    clean_ns = sanitize_dns_slug(namespace, fallback=f"{clean_app}-{sanitize_dns_slug(env_name, fallback='dev')}")
    egress_hosts = derive_server_egress_hosts(guardrail_mode)

    files: Dict[str, str] = {
        "deployment.yaml": _dump_yaml(_deployment_doc(clean_app, clean_ns, env_name, image_ref, replicas)),
        "service.yaml": _dump_yaml(_service_doc(clean_app, clean_ns, env_name)),
        "configmap.yaml": _dump_yaml(_configmap_doc(clean_app, clean_ns, env_name, guardrail_mode)),
        "networkpolicy.yaml": _dump_yaml(
            _network_policy_doc(clean_app, clean_ns, env_name, guardrail_mode, egress_hosts)
        ),
        "resourcequota.yaml": _dump_yaml(_resource_quota_doc(clean_app, clean_ns, resource_quota)),
    }
    if int(replicas) >= 2:
        files["pdb.yaml"] = _dump_yaml(_pdb_doc(clean_app, clean_ns, env_name))

    secret_file, secret_yaml = _render_secret_manifest(
        secret_sync_mode, clean_app, clean_ns, env_name, clean_ws, bridge_config or {}, encrypted_data,
    )
    files[secret_file] = secret_yaml

    resources = sorted(files.keys())
    kustomization = {
        "apiVersion": "kustomize.config.k8s.io/v1beta1",
        "kind": "Kustomization",
        "namespace": clean_ns,
        "resources": resources,
    }
    files["kustomization.yaml"] = _dump_yaml(kustomization)
    _assert_no_plaintext_secret(files)
    return files
