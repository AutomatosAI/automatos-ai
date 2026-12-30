"""PRD-326 Wave 2B (US-206) CLI tests: ``automatos pdlc cluster {bootstrap-token, list, jobs, rotate-keys, revoke, helm-values}``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
from click.testing import CliRunner

from automatos_cli.context import AppContext
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.session import HumanSession, save_sessions

WS_ID = "88888888-8888-4888-8888-888888888888"
CLUSTER_ID = "11111111-1111-4111-8111-111111111111"
JOB_ID = "22222222-2222-4222-8222-222222222222"
TOKEN = "ams_prd326_w2b_secret_session_token"


def _save_human(config_path: Path, token: str = TOKEN) -> Path:
    sess_path = config_path.parent / "session.json"
    save_sessions(
        {
            "default": HumanSession(
                profile="default",
                url="https://auto.example.com",
                mode="oidc_broker",
                session_token=token,
                email="alex@example.com",
                workspace_id=WS_ID,
            )
        },
        sess_path,
        env={},
    )
    return sess_path


def _invoke(
    args: List[str],
    *,
    transport: httpx.BaseTransport,
    config_path: Path,
    mode: OutputMode = OutputMode.JSON,
):
    runner = CliRunner()
    ctx = AppContext(config_path=config_path, env={}, transport=transport, output_mode=mode)
    return runner.invoke(cli, args, obj=ctx, catch_exceptions=False)


_CLUSTER: Dict[str, Any] = {
    "id": CLUSTER_ID,
    "name": "Prod k3s East",
    "cluster_slug": "prod-k3s-east",
    "allowed_namespaces": ["acme-dev", "acme-prod"],
    "managed_secret_names": ["automatos-managed-webhook"],
    "sandbox_namespace": "automatos-sandbox",
    "key_id": "kid-v1",
    "status": "online",
    "agent_version": "0.2.1",
    "last_heartbeat_at": "2026-12-30T15:00:00Z",
}

_JOB: Dict[str, Any] = {
    "id": JOB_ID,
    "cluster_agent_id": CLUSTER_ID,
    "job_type": "deploy",
    "target_namespace": "acme-prod",
    "key_id": "kid-v1",
    "status": "succeeded",
    "completed_at": "2026-12-30T14:59:00Z",
    "envelope_purged": True,
}


def _make_transport(seen: List[Tuple[str, str, Any]], *, revoke_403: bool = False) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        body: Any = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/api/v1/pdlc/clusters/bootstrap-token":
            return httpx.Response(
                200,
                json={
                    "cluster": {**_CLUSTER, "status": "pending_registration"},
                    "bootstrap_token": "ab_once_tok_123",
                    "expires_at": "2026-12-30T15:15:00Z",
                    "helm_install_command": "helm install automatos-agent ...",
                },
            )
        if request.method == "GET" and request.url.path == "/api/v1/pdlc/clusters":
            return httpx.Response(200, json={"clusters": [_CLUSTER]})
        if request.method == "GET" and request.url.path == f"/api/v1/pdlc/clusters/{CLUSTER_ID}/jobs":
            return httpx.Response(200, json={"jobs": [_JOB]})
        if request.method == "POST" and request.url.path == f"/api/v1/pdlc/clusters/{CLUSTER_ID}/rotate-keys":
            return httpx.Response(
                200,
                json={"cluster": {**_CLUSTER, "key_id": "kid-v2"}, "key_id": "kid-v2"},
            )
        if request.method == "POST" and request.url.path == f"/api/v1/pdlc/clusters/{CLUSTER_ID}/revoke":
            if revoke_403:
                return httpx.Response(403, json={"detail": "Workspace admin role required to revoke cluster."})
            return httpx.Response(
                200,
                json={"cluster": {**_CLUSTER, "status": "revoked", "revoked_at": "2026-12-30T15:05:00Z"}},
            )
        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {request.url.path}"})

    return httpx.MockTransport(_handler)


def test_cluster_bootstrap_token_list_and_jobs(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    res = _invoke(
        [
            "pdlc",
            "cluster",
            "bootstrap-token",
            "--name",
            "Prod k3s East",
            "--cluster-slug",
            "prod-k3s-east",
            "--namespace",
            "acme-dev",
            "--namespace",
            "acme-prod",
            "--managed-secret",
            "automatos-managed-webhook",
            "--sandbox-namespace",
            "automatos-sandbox",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert res.exit_code == 0
    payload = json.loads(res.output)
    assert payload["bootstrap_token"] == "ab_once_tok_123"
    assert seen[0] == (
        "POST",
        "/api/v1/pdlc/clusters/bootstrap-token",
        {
            "name": "Prod k3s East",
            "cluster_slug": "prod-k3s-east",
            "allowed_namespaces": ["acme-dev", "acme-prod"],
            "managed_secret_names": ["automatos-managed-webhook"],
            "sandbox_namespace": "automatos-sandbox",
        },
    )

    res_list = _invoke(["pdlc", "cluster", "list"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_list.exit_code == 0
    assert "prod-k3s-east" in res_list.output
    assert "kid-v1" in res_list.output
    assert seen[-1] == ("GET", "/api/v1/pdlc/clusters", None)

    res_table_boot = _invoke(
        [
            "pdlc",
            "cluster",
            "bootstrap-token",
            "--name",
            "Prod k3s East",
            "--cluster-slug",
            "prod-k3s-east",
            "--namespace",
            "acme-dev",
            "--managed-secret",
            "automatos-managed-webhook",
        ],
        transport=tr,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_table_boot.exit_code == 0
    assert "ab_once_tok_123" not in res_table_boot.output
    assert "One-time Helm install command" in res_table_boot.output
    assert "helm install automatos-agent ..." in res_table_boot.output

    res_jobs = _invoke(["pdlc", "cluster", "jobs", CLUSTER_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_jobs.exit_code == 0
    assert "deploy" in res_jobs.output
    assert "acme-prod" in res_jobs.output
    assert seen[-1] == ("GET", f"/api/v1/pdlc/clusters/{CLUSTER_ID}/jobs", None)


def test_cluster_rotate_keys_revoke_and_validation_guards(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    rot = _invoke(["pdlc", "cluster", "rotate-keys", CLUSTER_ID], transport=tr, config_path=cfg)
    assert rot.exit_code == 0
    assert json.loads(rot.output)["key_id"] == "kid-v2"
    assert seen[-1] == ("POST", f"/api/v1/pdlc/clusters/{CLUSTER_ID}/rotate-keys", {})

    rev = _invoke(["pdlc", "cluster", "revoke", CLUSTER_ID], transport=tr, config_path=cfg)
    assert rev.exit_code == 0
    assert json.loads(rev.output)["cluster"]["status"] == "revoked"
    assert seen[-1] == ("POST", f"/api/v1/pdlc/clusters/{CLUSTER_ID}/revoke", {})

    for bad_args in (
        ["pdlc", "cluster", "jobs", "not-a-uuid"],
        ["pdlc", "cluster", "rotate-keys", "not-a-uuid"],
        ["pdlc", "cluster", "revoke", "not-a-uuid"],
        [
            "pdlc",
            "cluster",
            "bootstrap-token",
            "--name",
            "Bad",
            "--cluster-slug",
            "INVALID_SLUG!",
            "--namespace",
            "acme-dev",
            "--managed-secret",
            "automatos-managed-x",
        ],
    ):
        bad = _invoke(bad_args, transport=tr, config_path=cfg)
        assert bad.exit_code == int(ExitCode.AUTH_OR_USAGE)

    denied = _invoke(
        ["pdlc", "cluster", "revoke", CLUSTER_ID],
        transport=_make_transport(seen, revoke_403=True),
        config_path=cfg,
    )
    assert denied.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert TOKEN not in denied.output


def test_cluster_helm_values_generates_zero_secret_yaml_offline(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    res = _invoke(
        [
            "pdlc",
            "cluster",
            "helm-values",
            "--cluster-slug",
            "prod-k3s-east",
            "--namespace",
            "acme-dev",
            "--namespace",
            "acme-prod",
            "--managed-secret",
            "automatos-managed-webhook",
            "--control-plane-url",
            "https://api.automatos.app",
            "--sandbox-namespace",
            "automatos-sandbox",
        ],
        transport=tr,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res.exit_code == 0
    assert len(seen) == 0  # purely local, no network call
    assert "controlPlaneUrl: https://api.automatos.app" in res.output
    assert "clusterSlug: prod-k3s-east" in res.output
    assert 'bootstrapToken: ""' in res.output
    assert 'existingBootstrapSecret: ""' in res.output
    assert "allowedNamespaces:\n  - acme-dev\n  - acme-prod" in res.output
    assert "managedSecretNames:\n  - automatos-managed-webhook" in res.output
    assert "sandboxNamespace: automatos-sandbox" in res.output
    assert "podSecurityContext:\n  runAsNonRoot: true" in res.output
    assert "securityContext:\n  readOnlyRootFilesystem: true" in res.output

    res_json = _invoke(
        [
            "pdlc",
            "cluster",
            "helm-values",
            "--cluster-slug",
            "prod-k3s-east",
            "--namespace",
            "acme-dev",
            "--managed-secret",
            "automatos-managed-webhook",
        ],
        transport=tr,
        config_path=cfg,
        mode=OutputMode.JSON,
    )
    assert res_json.exit_code == 0
    parsed = json.loads(res_json.output)
    assert parsed["values"]["managedSecretNames"] == ["automatos-managed-webhook"]
    assert parsed["values"]["bootstrapToken"] == ""

    bad_url = _invoke(
        [
            "pdlc",
            "cluster",
            "helm-values",
            "--cluster-slug",
            "prod-k3s-east",
            "--namespace",
            "acme-dev",
            "--managed-secret",
            "automatos-managed-webhook",
            "--control-plane-url",
            "http://insecure.example.com",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert bad_url.exit_code == int(ExitCode.AUTH_OR_USAGE)
