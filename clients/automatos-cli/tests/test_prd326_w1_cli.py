"""PRD-326 Wave 1 (US-105) CLI tests: ``pdlc envs``, ``pdlc timeline``, and ``connections sync-composio``."""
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
APP_ID = "11111111-1111-4111-8111-111111111111"
RUN_ID = "22222222-2222-4222-8222-222222222222"
BLUEPRINT_ID = "33333333-3333-4333-8333-333333333333"
DIGEST = "sha256:" + "a" * 64
COMMIT_SHA = "b" * 40
TOKEN = "ams_prd326_w1_secret_session_token"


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


_ENVS_PAYLOAD: Dict[str, Any] = {
    "app_id": APP_ID,
    "env_preset": "three_stage_k8s",
    "deploy_bridge_mode": "gitops_pr",
    "environments": [
        {
            "env_name": "dev",
            "stage_order": 1,
            "namespace": "acme-dev",
            "guardrail_mode": "sandbox",
            "require_human_approval": False,
            "replicas": 1,
            "deploy_bridge_mode": "gitops_pr",
            "last_deployed_digest": DIGEST,
        },
        {
            "env_name": "stg",
            "stage_order": 2,
            "namespace": "acme-stg",
            "guardrail_mode": "allowlist",
            "require_human_approval": False,
            "replicas": 1,
            "deploy_bridge_mode": "gitops_pr",
            "last_deployed_digest": None,
        },
        {
            "env_name": "prod",
            "stage_order": 3,
            "namespace": "acme-prod",
            "guardrail_mode": "live",
            "require_human_approval": True,
            "replicas": 2,
            "deploy_bridge_mode": "gitops_pr",
            "last_deployed_digest": None,
        },
    ],
}

_TIMELINE_PAYLOAD: Dict[str, Any] = {
    "schema_version": "change_timeline@1",
    "run_id": RUN_ID,
    "app_id": APP_ID,
    "app_name": "acme-factory-sim",
    "title": "Notify ops on shipment receipt",
    "overall_status": "awaiting_prod_approval",
    "plain_english_summary": "Ready for production approval.",
    "stages": [
        {"key": "spec", "label": "Spec Locked (L2)", "status": "completed", "ref": "spec_1"},
        {"key": "dev", "label": "Dev (Sandbox)", "status": "completed", "environment": "dev", "ref": "1/1 ready"},
        {"key": "prod_approval", "label": "Approve for Production", "status": "action_required", "approval_grant_id": 914},
    ],
    "deploy_bridge": {"mode": "gitops_pr", "gitops_pr_url": "https://github.com/acme/gitops/pull/42"},
    "updated_at": "2026-12-30T14:00:00+00:00",
}


def _make_transport(seen: List[Tuple[str, str, Any]], *, promote_403: bool = False) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        body: Any = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "GET" and request.url.path == f"/api/v1/pdlc/apps/{APP_ID}/environments":
            return httpx.Response(200, json=_ENVS_PAYLOAD)
        if request.method == "POST" and request.url.path == f"/api/v1/pdlc/apps/{APP_ID}/environments/apply-preset":
            return httpx.Response(200, json={**_ENVS_PAYLOAD, "env_preset": body["preset"]})
        if request.method == "POST" and request.url.path == f"/api/v1/pdlc/apps/{APP_ID}/environments/prod/promote":
            if promote_403:
                return httpx.Response(403, json={"detail": "Independent human approval required for prod."})
            return httpx.Response(
                200,
                json={
                    "id": "44444444-4444-4444-8444-444444444444",
                    "app_id": APP_ID,
                    "env_name": "prod",
                    "status": "pr_opened",
                    "gitops_pr_url": "https://github.com/acme/gitops/pull/42",
                    "approval_grant_id": body.get("approval_grant_id"),
                },
            )
        if request.method == "GET" and request.url.path == f"/api/v1/pdlc/changes/{RUN_ID}/timeline":
            return httpx.Response(200, json=_TIMELINE_PAYLOAD)
        if request.method == "POST" and request.url.path == "/api/composio/connections/sync":
            return httpx.Response(
                200,
                json={
                    "synced": [{"app_name": "GMAIL", "alias": "default", "scope_tier": "read_only"}],
                    "skipped": 2,
                    "total_active": 3,
                },
            )
        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {request.url.path}"})

    return httpx.MockTransport(_handler)


def test_pdlc_envs_list_and_apply_preset(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    res_json = _invoke(["pdlc", "envs", "list", APP_ID], transport=tr, config_path=cfg)
    assert res_json.exit_code == 0
    payload = json.loads(res_json.output)
    assert payload["env_preset"] == "three_stage_k8s"
    assert len(payload["environments"]) == 3
    assert seen[0] == ("GET", f"/api/v1/pdlc/apps/{APP_ID}/environments", None)

    res_tbl = _invoke(["pdlc", "envs", "list", APP_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_tbl.exit_code == 0
    assert "acme-dev" in res_tbl.output and "allowlist" in res_tbl.output and "live" in res_tbl.output

    res_preset = _invoke(
        ["pdlc", "envs", "apply-preset", APP_ID, "--preset", "single_stage"],
        transport=tr,
        config_path=cfg,
    )
    assert res_preset.exit_code == 0
    assert json.loads(res_preset.output)["env_preset"] == "single_stage"
    assert seen[-1] == ("POST", f"/api/v1/pdlc/apps/{APP_ID}/environments/apply-preset", {"preset": "single_stage"})


def test_pdlc_envs_promote_and_validation(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    res = _invoke(
        [
            "pdlc",
            "envs",
            "promote",
            APP_ID,
            "prod",
            "--image-digest",
            DIGEST,
            "--commit-sha",
            COMMIT_SHA,
            "--source-run-id",
            RUN_ID,
            "--blueprint-id",
            BLUEPRINT_ID,
            "--approval-grant-id",
            "914",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["status"] == "pr_opened"
    assert seen[-1] == (
        "POST",
        f"/api/v1/pdlc/apps/{APP_ID}/environments/prod/promote",
        {
            "image_digest": DIGEST,
            "commit_sha": COMMIT_SHA,
            "source_run_id": RUN_ID,
            "blueprint_id": BLUEPRINT_ID,
            "approval_grant_id": 914,
        },
    )

    for bad_args in (
        ["pdlc", "envs", "promote", "not-a-uuid", "prod", "--image-digest", DIGEST, "--commit-sha", COMMIT_SHA],
        ["pdlc", "envs", "promote", APP_ID, "../prod", "--image-digest", DIGEST, "--commit-sha", COMMIT_SHA],
        ["pdlc", "envs", "promote", APP_ID, "prod", "--image-digest", "bad-digest", "--commit-sha", COMMIT_SHA],
        ["pdlc", "envs", "promote", APP_ID, "prod", "--image-digest", DIGEST, "--commit-sha", "short"],
    ):
        bad = _invoke(bad_args, transport=tr, config_path=cfg)
        assert bad.exit_code == int(ExitCode.AUTH_OR_USAGE)

    denied = _invoke(
        ["pdlc", "envs", "promote", APP_ID, "prod", "--image-digest", DIGEST, "--commit-sha", COMMIT_SHA],
        transport=_make_transport(seen, promote_403=True),
        config_path=cfg,
    )
    assert denied.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert TOKEN not in denied.output


def test_pdlc_timeline_and_connections_sync_composio(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    res_tl = _invoke(["pdlc", "timeline", RUN_ID], transport=tr, config_path=cfg)
    assert res_tl.exit_code == 0
    tl = json.loads(res_tl.output)
    assert tl["schema_version"] == "change_timeline@1"
    assert tl["overall_status"] == "awaiting_prod_approval"

    res_tl_tbl = _invoke(["pdlc", "timeline", RUN_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_tl_tbl.exit_code == 0
    assert "Approve for Production" in res_tl_tbl.output and "action_required" in res_tl_tbl.output

    bad_tl = _invoke(["pdlc", "timeline", "not-a-uuid"], transport=tr, config_path=cfg)
    assert bad_tl.exit_code == int(ExitCode.AUTH_OR_USAGE)

    res_sync = _invoke(["connections", "sync-composio"], transport=tr, config_path=cfg)
    assert res_sync.exit_code == 0
    sync_data = json.loads(res_sync.output)
    assert sync_data["total_active"] == 3
    assert sync_data["synced"][0]["app_name"] == "GMAIL"
    assert seen[-1] == ("POST", "/api/composio/connections/sync", None)

    res_sync_tbl = _invoke(["connections", "sync-composio"], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_sync_tbl.exit_code == 0
    assert "GMAIL" in res_sync_tbl.output and "synced_count" in res_sync_tbl.output
