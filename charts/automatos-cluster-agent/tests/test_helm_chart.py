"""Helm chart security & RBAC unit tests for automatos-cluster-agent (PRD-326 US-205)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

CHART_DIR = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = CHART_DIR / "templates"
HELM_BIN = shutil.which("helm")


def _helm_template(set_args: list[str], *, namespace: str = "automatos-agent") -> subprocess.CompletedProcess[str]:
    assert HELM_BIN is not None
    cmd = [
        HELM_BIN,
        "template",
        "automatos-agent",
        str(CHART_DIR),
        "--namespace",
        namespace,
    ]
    for item in set_args:
        cmd.extend(["--set", item])
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _render_docs(set_args: list[str], *, namespace: str = "automatos-agent") -> list[dict[str, Any]]:
    proc = _helm_template(set_args, namespace=namespace)
    assert proc.returncode == 0, f"helm template failed:\n{proc.stderr}"
    return [doc for doc in yaml.safe_load_all(proc.stdout) if isinstance(doc, dict)]


# ---------------------------------------------------------------------------
# 1. Static YAML & Template Security Assertions (Always Run, Even Without Helm)
# ---------------------------------------------------------------------------

def test_chart_metadata_and_hardened_default_values() -> None:
    chart = yaml.safe_load((CHART_DIR / "Chart.yaml").read_text(encoding="utf-8"))
    assert chart["apiVersion"] == "v2"
    assert chart["name"] == "automatos-cluster-agent"
    assert chart["version"] == "0.1.0"
    assert chart["appVersion"] == "0.1.0"

    values = yaml.safe_load((CHART_DIR / "values.yaml").read_text(encoding="utf-8"))
    assert values["allowedNamespaces"] == []
    assert values["managedSecretNames"] == []
    assert values["createNamespaces"] is True
    assert values["createManagedSecretPlaceholders"] is True
    assert values["podSecurityContext"]["runAsNonRoot"] is True
    assert values["podSecurityContext"]["runAsUser"] == 10001
    assert values["podSecurityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    assert values["securityContext"]["readOnlyRootFilesystem"] is True
    assert values["securityContext"]["allowPrivilegeEscalation"] is False
    assert values["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert values["networkPolicy"]["enabled"] is True


def test_templates_contain_zero_cluster_roles_services_ingresses_or_ports() -> None:
    template_files = sorted(TEMPLATES_DIR.glob("*"))
    names = {p.name for p in template_files}
    assert "service.yaml" not in names
    assert "ingress.yaml" not in names
    assert "clusterrole.yaml" not in names

    combined = "\n".join(p.read_text(encoding="utf-8") for p in template_files)
    assert "ClusterRole" not in combined
    assert "ClusterRoleBinding" not in combined
    assert "cluster-admin" not in combined
    assert "kind: Service\n" not in combined
    assert "kind: Ingress\n" not in combined

    deployment_tpl = (TEMPLATES_DIR / "deployment.yaml").read_text(encoding="utf-8")
    assert "containerPort" not in deployment_tpl
    assert "ports:" not in deployment_tpl

    helpers_tpl = (TEMPLATES_DIR / "_helpers.tpl").read_text(encoding="utf-8")
    assert "automatos-agent-identity" in helpers_tpl
    assert "sh.helm.release." in helpers_tpl
    assert ".Release.Namespace" in helpers_tpl
    assert "fail" in helpers_tpl


# ---------------------------------------------------------------------------
# 2. Helm Lint & Rendered Manifest Assertions (Run Whenever `helm` Is Installed)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(HELM_BIN is None, reason="helm binary not installed")
def test_helm_lint_passes() -> None:
    proc = subprocess.run(
        [
            HELM_BIN,
            "lint",
            str(CHART_DIR),
            "--set", "controlPlaneUrl=https://app.automatos.ai",
            "--set", "clusterSlug=acme-k3s",
            "--set", "allowedNamespaces={acme-dev,acme-stg,acme-prod}",
            "--set", "managedSecretNames={acme-webhook-secret}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"helm lint failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.skipif(HELM_BIN is None, reason="helm binary not installed")
def test_rendered_manifests_enforce_least_privilege_placeholders_and_zero_ports() -> None:
    docs = _render_docs([
        "controlPlaneUrl=https://app.automatos.ai",
        "clusterSlug=acme-k3s",
        "auth.bootstrapToken=bt_test_once",
        "allowedNamespaces={acme-dev,acme-stg,acme-prod}",
        "managedSecretNames={acme-webhook-secret,acme-env-config}",
        "sandboxNamespace=automatos-sandbox",
    ])
    raw_yaml = yaml.safe_dump_all(docs)

    kinds = {doc.get("kind") for doc in docs}
    assert "ClusterRole" not in kinds
    assert "ClusterRoleBinding" not in kinds
    assert "Service" not in kinds
    assert "Ingress" not in kinds
    assert "cluster-admin" not in raw_yaml

    # Deployment hardening and zero exposed ports
    deployments = [d for d in docs if d.get("kind") == "Deployment"]
    assert len(deployments) == 1
    pod_spec = deployments[0]["spec"]["template"]["spec"]
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["runAsUser"] == 10001
    assert pod_spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"

    container = pod_spec["containers"][0]
    assert "ports" not in container
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert any(m["mountPath"] == "/tmp" for m in container["volumeMounts"])
    assert any(e["name"] == "AUTOMATOS_BOOTSTRAP_TOKEN" for e in container["env"])

    # Every Role strictly constrains secrets via explicit resourceNames (ZERO wildcard *)
    roles = [d for d in docs if d.get("kind") == "Role"]
    role_namespaces = {r["metadata"]["namespace"] for r in roles}
    assert {"automatos-agent", "acme-dev", "acme-stg", "acme-prod", "automatos-sandbox"} == role_namespaces

    for role in roles:
        ns = role["metadata"]["namespace"]
        for rule in role.get("rules", []):
            if "secrets" not in rule.get("resources", []):
                continue
            assert ns != "automatos-sandbox", "Sandbox namespace must have ZERO secret permissions"
            resource_names = rule.get("resourceNames") or []
            assert resource_names, f"Role in {ns} has wildcard secrets access without resourceNames!"
            assert "*" not in resource_names
            assert "create" not in rule.get("verbs", [])
            assert "delete" not in rule.get("verbs", [])
            if ns == "automatos-agent":
                assert resource_names == ["automatos-agent-identity"]
            else:
                assert resource_names == ["acme-webhook-secret", "acme-env-config"]

    # Managed secret placeholders pre-created in every allowed namespace
    secrets = {(d["metadata"]["namespace"], d["metadata"]["name"]): d for d in docs if d.get("kind") == "Secret"}
    for ns in ("acme-dev", "acme-stg", "acme-prod"):
        for sec in ("acme-webhook-secret", "acme-env-config"):
            obj = secrets[(ns, sec)]
            assert obj["type"] == "Opaque"
            assert obj["data"] == {}
            assert obj["metadata"]["labels"]["app.kubernetes.io/managed-by"] == "automatos-cluster-agent"

    # Opt-out disables managed secret placeholders
    no_placeholders = _render_docs([
        "controlPlaneUrl=https://app.automatos.ai",
        "clusterSlug=acme-k3s",
        "allowedNamespaces={acme-dev}",
        "managedSecretNames={acme-webhook-secret}",
        "createManagedSecretPlaceholders=false",
    ])
    placeholder_keys = {
        (d["metadata"]["namespace"], d["metadata"]["name"])
        for d in no_placeholders if d.get("kind") == "Secret"
    }
    assert ("acme-dev", "acme-webhook-secret") not in placeholder_keys

    # NetworkPolicies enforce default-deny ingress (and default-deny egress for sandbox)
    netpols = {d["metadata"]["namespace"]: d for d in docs if d.get("kind") == "NetworkPolicy"}
    assert netpols["automatos-agent"]["spec"]["ingress"] == []
    assert netpols["automatos-sandbox"]["spec"]["ingress"] == []
    assert netpols["automatos-sandbox"]["spec"]["egress"] == []

    # createNamespaces=true creates Namespace manifests for allowedNamespaces + sandboxNamespace (skipping Release.Namespace)
    created_ns = {d["metadata"]["name"] for d in docs if d.get("kind") == "Namespace"}
    assert created_ns == {"acme-dev", "acme-stg", "acme-prod", "automatos-sandbox"}
    assert "automatos-agent" not in created_ns

    # Verify configmaps RBAC is granted strictly in namespace-scoped deployer Roles
    for role in roles:
        ns = role["metadata"]["namespace"]
        if ns in {"acme-dev", "acme-stg", "acme-prod"}:
            cm_rules = [r for r in role["rules"] if "configmaps" in r.get("resources", [])]
            assert len(cm_rules) == 1
            assert {"get", "create", "update", "patch"}.issubset(set(cm_rules[0]["verbs"]))

    # createNamespaces=false omits Namespace manifests, and Release.Namespace is always skipped
    no_ns_docs = _render_docs([
        "controlPlaneUrl=https://app.automatos.ai",
        "clusterSlug=acme-k3s",
        "allowedNamespaces={acme-dev}",
        "createNamespaces=false",
    ])
    assert [d for d in no_ns_docs if d.get("kind") == "Namespace"] == []

    release_ns_in_allowed = _render_docs(
        [
            "controlPlaneUrl=https://app.automatos.ai",
            "clusterSlug=acme-k3s",
            "allowedNamespaces={automatos-agent,acme-dev}",
            "createNamespaces=true",
        ],
        namespace="automatos-agent",
    )
    assert {d["metadata"]["name"] for d in release_ns_in_allowed if d.get("kind") == "Namespace"} == {"acme-dev"}


@pytest.mark.skipif(HELM_BIN is None, reason="helm binary not installed")
@pytest.mark.parametrize("bad_secret", [
    "automatos-agent-identity",
    "sh.helm.release.v1.automatos-agent.v1",
    "*",
    "acme-*",
    "acme-?",
])
def test_helm_template_rejects_forbidden_secret_names(bad_secret: str) -> None:
    proc = _helm_template([
        "controlPlaneUrl=https://app.automatos.ai",
        "clusterSlug=acme-k3s",
        "allowedNamespaces={acme-dev}",
        f"managedSecretNames={{{bad_secret}}}",
    ])
    assert proc.returncode != 0, f"Expected helm template to fail for forbidden secret {bad_secret!r}"


@pytest.mark.skipif(HELM_BIN is None, reason="helm binary not installed")
def test_helm_template_rejects_sandbox_collisions_and_plain_http() -> None:
    # sandboxNamespace == Release.Namespace must fail (prevents isolating agent itself!)
    same_as_release = _helm_template(
        [
            "controlPlaneUrl=https://app.automatos.ai",
            "clusterSlug=acme-k3s",
            "allowedNamespaces={acme-dev}",
            "sandboxNamespace=automatos-agent",
        ],
        namespace="automatos-agent",
    )
    assert same_as_release.returncode != 0

    overlap = _helm_template([
        "controlPlaneUrl=https://app.automatos.ai",
        "clusterSlug=acme-k3s",
        "allowedNamespaces={acme-dev,automatos-sandbox}",
        "sandboxNamespace=automatos-sandbox",
    ])
    assert overlap.returncode != 0

    plain_http = _helm_template([
        "controlPlaneUrl=http://insecure.example.com",
        "clusterSlug=acme-k3s",
        "allowedNamespaces={acme-dev}",
    ])
    assert plain_http.returncode != 0
