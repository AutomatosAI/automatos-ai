"""PRD-296 Wave 3 · S3.2 tests: Enterprise k8s_sandbox_runner backend, manifests, mTLS client, and IP binding."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

import httpx
import pytest
import yaml
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config import config
from core.models.sandbox_git_grants import SandboxGitGrant
from core.models.sandbox_sessions import STATUS_ACTIVE, STATUS_DESTROYED, SandboxSession
from services.sandbox.drivers.k8s_runner_client import K8sSandboxRunnerClient
from services.sandbox.manager import _DRIVERS, _SESSION_GRANTS, SandboxManager
from services.sandbox.protocol import SandboxPolicyError

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNNER_DIR = _REPO_ROOT / "services" / "sandbox-runner"


def _load_runner_module(name: str):
    path = _RUNNER_DIR / f"{name}.py"
    mod_name = f"sandbox_runner_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeK8sExecBridge:
    def __init__(self) -> None:
        self.calls: List[str] = []

    async def sync_repo(self, namespace: str, pod_name: str, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(f"sync:{namespace}/{pod_name}")
        return {
            "repo": kwargs["repo"],
            "branch": kwargs["branch_name"],
            "base_ref": kwargs["base_ref"],
            "head_sha": "c" * 40,
            "workdir": "/workspace/repo",
        }

    async def exec(self, namespace: str, pod_name: str, *, argv: List[str], cwd: Optional[str], timeout_s: int) -> Dict[str, Any]:
        self.calls.append(f"exec:{namespace}/{pod_name}:{' '.join(argv)}")
        return {"exit_code": 0, "stdout": "all green\n", "stderr": "", "duration_ms": 55}

    async def copy_files(self, namespace: str, pod_name: str, files_b64: Dict[str, str]) -> None:
        self.calls.append(f"copy:{namespace}/{pod_name}:{len(files_b64)}")

    async def read_artifacts(self, namespace: str, pod_name: str, paths: List[str]) -> Dict[str, str]:
        self.calls.append(f"read:{namespace}/{pod_name}")
        return {}


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    SandboxGitGrant.__table__.create(bind=engine)
    SandboxSession.__table__.create(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture(autouse=True)
def _clean_registries():
    orig_drivers = dict(_DRIVERS)
    orig_grants = dict(_SESSION_GRANTS)
    yield
    _DRIVERS.clear()
    _DRIVERS.update(orig_drivers)
    _SESSION_GRANTS.clear()
    _SESSION_GRANTS.update(orig_grants)


def test_k8s_pod_manifest_enforces_restricted_pod_security_and_image_allowlist():
    k8s_mod = _load_runner_module("k8s_backend")
    cfg = k8s_mod.K8sRunnerConfig(
        namespace="automatos-sandboxes",
        allowed_images=("ghcr.io/automatosai/sandbox-python@sha256:" + "a" * 64,),
        require_pinned_digest=True,
    )
    img = cfg.allowed_images[0]
    manifest = k8s_mod.build_k8s_pod_manifest(
        {"session_id": "sess-99", "image_ref": img, "cpu_limit": 2.0, "memory_mb": 1024, "ttl_seconds": 1200},
        cfg,
    )
    spec = manifest["spec"]
    ctr = spec["containers"][0]
    assert manifest["metadata"]["namespace"] == "automatos-sandboxes"
    assert spec["automountServiceAccountToken"] is False
    assert spec["hostNetwork"] is False and spec["hostPID"] is False and spec["hostIPC"] is False
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    assert ctr["securityContext"]["allowPrivilegeEscalation"] is False
    assert ctr["securityContext"]["readOnlyRootFilesystem"] is True
    assert ctr["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert ctr["resources"]["limits"]["ephemeral-storage"] == "2048Mi"

    # Unallowlisted image refused
    with pytest.raises(k8s_mod.K8sRunnerConfigError, match="SANDBOX_ALLOWED_IMAGES"):
        k8s_mod.build_k8s_pod_manifest({"session_id": "sess-1", "image_ref": "docker.io/evil/img:latest"}, cfg)

    # Unpinned image refused when require_pinned_digest=True
    cfg_unpinned = k8s_mod.K8sRunnerConfig(
        namespace="automatos-sandboxes",
        allowed_images=("ghcr.io/automatosai/sandbox-python:latest",),
        require_pinned_digest=True,
    )
    with pytest.raises(k8s_mod.K8sRunnerConfigError, match="@sha256"):
        k8s_mod.build_k8s_pod_manifest({"session_id": "sess-1", "image_ref": "ghcr.io/automatosai/sandbox-python:latest"}, cfg_unpinned)

    # Forbidden namespace refused
    bad_ns = k8s_mod.K8sRunnerConfig(namespace="kube-system", allowed_images=(img,))
    with pytest.raises(k8s_mod.K8sRunnerConfigError, match="forbidden"):
        k8s_mod.build_k8s_pod_manifest({"session_id": "sess-1", "image_ref": img}, bad_ns)


def test_k8s_manifests_enforce_least_privilege_rbac_and_pod_label_network_policies():
    rbac_docs = list(yaml.safe_load_all((_RUNNER_DIR / "manifests" / "rbac.yaml").read_text()))
    kinds = {d["kind"]: d for d in rbac_docs if d}
    assert "ClusterRole" not in kinds and "ClusterRoleBinding" not in kinds
    assert kinds["Namespace"]["metadata"]["labels"]["pod-security.kubernetes.io/enforce"] == "restricted"
    role_resources = {r for rule in kinds["Role"]["rules"] for r in rule["resources"]}
    assert "secrets" not in role_resources
    assert "pods" in role_resources and "pods/exec" in role_resources

    netpol_docs = list(yaml.safe_load_all((_RUNNER_DIR / "manifests" / "networkpolicy.yaml").read_text()))
    by_name = {d["metadata"]["name"]: d for d in netpol_docs if d}
    sbx_np = by_name["sandbox-default-deny-and-proxy-egress"]["spec"]
    assert sbx_np["ingress"] == []
    egress_components = [
        peer.get("podSelector", {}).get("matchLabels", {}).get("app.kubernetes.io/component")
        for rule in sbx_np["egress"]
        for peer in rule.get("to", [])
    ]
    assert "git-proxy" in egress_components

    gp_np = by_name["git-proxy-ingress-restricted"]["spec"]
    ingress_sources = gp_np["ingress"][0]["from"]
    assert any(
        p.get("namespaceSelector", {}).get("matchLabels", {}).get("kubernetes.io/metadata.name") == "automatos-sandboxes"
        for p in ingress_sources
    )
    assert any(
        p.get("podSelector", {}).get("matchLabels", {}).get("app.kubernetes.io/component") == "api"
        for p in ingress_sources
    )


def test_core_k8s_runner_client_has_zero_k8s_privileges_and_enforces_enterprise_edition(monkeypatch):
    client_src = (_REPO_ROOT / "orchestrator" / "services" / "sandbox" / "drivers" / "k8s_runner_client.py").read_text()
    assert "import kubernetes" not in client_src
    assert "/var/run/secrets/kubernetes.io" not in client_src

    client = K8sSandboxRunnerClient(runner_url="https://sandbox-runner.internal:8443", runner_token="tok")

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    with pytest.raises(SandboxPolicyError, match="enterprise edition"):
        client._assert_permitted()

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    with pytest.raises(SandboxPolicyError, match="enterprise edition"):
        client._assert_permitted()

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", False)
    with pytest.raises(SandboxPolicyError, match="enterprise edition"):
        client._assert_permitted()

    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", True)
    plain_http = K8sSandboxRunnerClient(runner_url="http://sandbox-runner.internal:8090", runner_token="tok")
    with pytest.raises(SandboxPolicyError, match="https://"):
        plain_http._assert_permitted()


@pytest.mark.asyncio
async def test_k8s_runner_client_end_to_end_binds_pod_source_ip_and_revokes_on_destroy(db_session, monkeypatch):
    k8s_mod = _load_runner_module("k8s_backend")
    app_mod = _load_runner_module("app")

    created_pods: List[Dict[str, Any]] = []
    deleted_pods: List[str] = []

    def k8s_api_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/v1/namespaces/automatos-sandboxes/pods":
            payload = json.loads(request.content.decode("utf-8"))
            created_pods.append(payload)
            return httpx.Response(201, json={"metadata": payload["metadata"], "status": {"podIP": "10.244.3.19"}})
        if request.method == "DELETE" and "/pods/" in request.url.path:
            deleted_pods.append(request.url.path)
            return httpx.Response(200, json={"status": "Success"})
        return httpx.Response(404, json={"message": "not found"})

    cfg = k8s_mod.K8sRunnerConfig(
        namespace="automatos-sandboxes",
        allowed_images=("ghcr.io/automatosai/sandbox-python:latest",),
    )
    exec_bridge = _FakeK8sExecBridge()
    k8s_backend = k8s_mod.K8sRunnerBackend(
        cfg=cfg,
        sa_token="narrow-ns-sa-token",
        transport=httpx.MockTransport(k8s_api_handler),
        exec_executor=exec_bridge,
    )
    runner_app = app_mod.create_runner_app(k8s_backend, auth_token="k8s-runner-secret")

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", True)
    monkeypatch.setattr(config, "GIT_PROXY_BASE_URL", "https://git-proxy.automatos.svc:8443")

    client = K8sSandboxRunnerClient(
        runner_url="https://sandbox-runner.automatos.svc:8443",
        runner_token="k8s-runner-secret",
        transport=httpx.ASGITransport(app=runner_app),
    )
    mgr = SandboxManager(driver=client)
    ws_id = uuid4()

    row, grant = await mgr.create_session(
        db_session,
        workspace_id=ws_id,
        task_id="TASK-500",
        image_ref="ghcr.io/automatosai/sandbox-python:latest",
        repo="acme/core-service",
        credential_id=21,
    )
    assert row.status == STATUS_ACTIVE
    assert row.source_ip == "10.244.3.19"
    assert len(created_pods) == 1
    assert grant is not None
    grant_row = db_session.query(SandboxGitGrant).filter(SandboxGitGrant.id == UUID(grant.grant_id)).first()
    assert grant_row is not None and grant_row.bound_source_ip == "10.244.3.19"

    sync_res = await mgr.sync_repo(db_session, workspace_id=ws_id, session_id=str(row.id))
    assert sync_res.branch == "automatos/task-TASK-500-work"
    exec_res = await mgr.exec(db_session, workspace_id=ws_id, session_id=str(row.id), argv=["pytest", "-q"])
    assert exec_res.exit_code == 0 and "all green" in exec_res.stdout

    assert await mgr.destroy_session(db_session, workspace_id=ws_id, session_id=str(row.id)) is True
    assert len(deleted_pods) == 1
    db_session.refresh(row)
    db_session.refresh(grant_row)
    assert row.status == STATUS_DESTROYED
    assert grant_row.revoked_at is not None
