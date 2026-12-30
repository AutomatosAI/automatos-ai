"""PRD-327 Wave 1 (US-105) CLI tests: ``automatos pdlc targets {list, probe}``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qs

import httpx
from click.testing import CliRunner

from automatos_cli.context import AppContext
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.session import HumanSession, save_sessions

WS_ID = "88888888-8888-4888-8888-888888888888"
FIREBASE_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
CLUSTER_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
TOKEN = "ams_prd327_w1_secret_session_token"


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
    mode: OutputMode = OutputMode.TABLE,
):
    runner = CliRunner()
    ctx = AppContext(config_path=config_path, env={}, transport=transport, output_mode=mode)
    return runner.invoke(cli, args, obj=ctx, catch_exceptions=False)


_TARGETS_PAYLOAD: Dict[str, Any] = {
    "targets": [
        {
            "id": FIREBASE_ID,
            "provider": "google_firebase_hosting",
            "kind": "cloud_hosting",
            "name": "DDEF Firebase Prod",
            "status": "active",
            "region_or_location": "us-central1",
            "url_or_endpoint": "https://ddef-prod.web.app",
            "capabilities": ["deploy_target"],
            "metadata": {"project_id": "ddef-prod"},
            "created_at": "2026-12-30T10:00:00Z",
            "updated_at": "2026-12-30T12:00:00Z",
        },
        {
            "id": CLUSTER_ID,
            "provider": "k8s_cluster_agent",
            "kind": "cluster_agent",
            "name": "Prod k3s East",
            "status": "online",
            "region_or_location": "prod-k3s-east",
            "url_or_endpoint": None,
            "capabilities": ["deploy_target"],
            "metadata": {"allowed_namespaces": ["acme-prod"]},
            "created_at": "2026-12-30T11:00:00Z",
            "updated_at": "2026-12-30T15:00:00Z",
        },
    ],
    "providers": [
        {
            "provider_id": "google_firebase_hosting",
            "display_name": "Google Firebase Hosting",
            "kind": "cloud_hosting",
            "supports_static_bundle": True,
            "connect_href": "/tools?category=deploy_target&connect=google_firebase_hosting",
        }
    ],
}


def _make_transport(
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]],
    *,
    probe_ok: bool = True,
    probe_403: bool = False,
) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        qs = parse_qs(request.url.query.decode("utf-8"))
        body: Any = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, qs, body))

        if request.method == "GET" and request.url.path == "/api/v1/pdlc/deploy-targets":
            targets = list(_TARGETS_PAYLOAD["targets"])
            if "provider" in qs:
                targets = [t for t in targets if t["provider"] == qs["provider"][0]]
            if "kind" in qs:
                targets = [t for t in targets if t["kind"] == qs["kind"][0]]
            return httpx.Response(200, json={"targets": targets, "providers": _TARGETS_PAYLOAD["providers"]})

        if request.method == "POST" and request.url.path == f"/api/v1/pdlc/deploy-targets/{FIREBASE_ID}/probe":
            if probe_403:
                return httpx.Response(403, json={"detail": "Workspace permission required to probe target."})
            return httpx.Response(
                200,
                json={
                    "target_id": FIREBASE_ID,
                    "provider": "google_firebase_hosting",
                    "kind": "cloud_hosting",
                    "ok": probe_ok,
                    "status": "active" if probe_ok else "error",
                    "message": "Firebase Hosting reachable." if probe_ok else "Invalid service account credentials.",
                    "details": {"site": "ddef-prod"},
                },
            )

        if request.method == "GET" and request.url.path == "/api/v1/pdlc/clusters":
            return httpx.Response(200, json={"clusters": []})

        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {request.url.path}"})

    return httpx.MockTransport(_handler)


def test_pdlc_targets_list_table_json_quiet_and_filters(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    tr = _make_transport(seen)

    res_table = _invoke(["pdlc", "targets", "list"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_table.exit_code == 0
    assert "DDEF Firebase Prod" in res_table.output
    assert "Prod k3s East" in res_table.output
    assert "google_firebase_hosting" in res_table.output
    assert "k8s_cluster_agent" in res_table.output
    assert seen[-1] == ("GET", "/api/v1/pdlc/deploy-targets", {}, None)

    res_json = _invoke(
        ["pdlc", "targets", "list", "--provider", "google_firebase_hosting", "--kind", "cloud_hosting", "--json"],
        transport=tr,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_json.exit_code == 0
    payload = json.loads(res_json.output)
    assert len(payload["targets"]) == 1
    assert payload["targets"][0]["id"] == FIREBASE_ID
    assert seen[-1] == (
        "GET",
        "/api/v1/pdlc/deploy-targets",
        {"provider": ["google_firebase_hosting"], "kind": ["cloud_hosting"]},
        None,
    )

    res_quiet = _invoke(["pdlc", "targets", "list", "-q"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_quiet.exit_code == 0
    assert res_quiet.output.splitlines() == [FIREBASE_ID, CLUSTER_ID]


def test_pdlc_targets_probe_table_json_and_error_redaction(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []

    res_ok = _invoke(
        ["pdlc", "targets", "probe", FIREBASE_ID],
        transport=_make_transport(seen, probe_ok=True),
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_ok.exit_code == 0
    assert "Firebase Hosting reachable." in res_ok.output
    assert "active" in res_ok.output
    assert seen[-1] == ("POST", f"/api/v1/pdlc/deploy-targets/{FIREBASE_ID}/probe", {}, {})

    res_fail_json = _invoke(
        ["pdlc", "targets", "probe", FIREBASE_ID, "--json"],
        transport=_make_transport(seen, probe_ok=False),
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_fail_json.exit_code == 0
    parsed = json.loads(res_fail_json.output)
    assert parsed["ok"] is False
    assert parsed["status"] == "error"

    res_denied = _invoke(
        ["pdlc", "targets", "probe", FIREBASE_ID],
        transport=_make_transport(seen, probe_403=True),
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_denied.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert TOKEN not in res_denied.output


def test_pdlc_targets_validation_guards_and_cluster_backwards_compat(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Dict[str, List[str]], Any]] = []
    tr = _make_transport(seen)

    for bad_args in (
        ["pdlc", "targets", "list", "--provider", "../etc/passwd"],
        ["pdlc", "targets", "list", "--provider", "bad\x1b[31m"],
        ["pdlc", "targets", "probe", "../clusters"],
        ["pdlc", "targets", "probe", "bad/id"],
    ):
        res = _invoke(bad_args, transport=tr, config_path=cfg, mode=OutputMode.JSON)
        assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert seen == []

    # Invalid --kind rejected by Click Choice
    bad_kind = _invoke(["pdlc", "targets", "list", "--kind", "unknown_kind"], transport=tr, config_path=cfg)
    assert bad_kind.exit_code != 0
    assert seen == []

    # Existing `automatos pdlc cluster list` stays intact
    res_cluster = _invoke(["pdlc", "cluster", "list"], transport=tr, config_path=cfg, mode=OutputMode.JSON)
    assert res_cluster.exit_code == 0
    assert seen[-1] == ("GET", "/api/v1/pdlc/clusters", {}, None)
