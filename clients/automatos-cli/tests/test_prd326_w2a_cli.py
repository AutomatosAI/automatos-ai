"""PRD-326 Wave 2A (US-203) CLI tests: ``automatos pdlc blueprint {compose, show, stage, approve-prod}``."""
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
SPEC_ID = "44444444-4444-4444-8444-444444444444"
DIGEST = "sha256:" + "a" * 64
COMMIT_SHA = "b" * 40
TOKEN = "ams_prd326_w2a_secret_session_token"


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


_APPROVAL_CARD: Dict[str, Any] = {
    "schema_version": "blueprint_approval@1",
    "blueprint_id": BLUEPRINT_ID,
    "app_id": APP_ID,
    "app_name": "acme-factory-sim",
    "trigger_event": "shipment.received",
    "webhook_profile": "ddef_hmac",
    "connector_action": "composio.gmail.gmail_send_email",
    "required_scope_tier": "write_approved",
    "connection_ready": True,
    "llm_tokens_at_runtime": 0,
    "redact_fields": ["recipient_email", "shipping_address"],
    "stg_verified": True,
    "prod_namespace": "acme-prod",
    "prod_replicas": 2,
    "image_digest": DIGEST,
    "scorecard_verified": True,
    "status": "awaiting_prod_approval",
    "approval_grant_id": 914,
    "connect_app_needed": False,
}

_BLUEPRINT_RECORD: Dict[str, Any] = {
    "id": BLUEPRINT_ID,
    "app_id": APP_ID,
    "spec_deliverable_id": SPEC_ID,
    "source_run_id": RUN_ID,
    "trigger_event": "shipment.received",
    "webhook_profile": "ddef_hmac",
    "connector_action": "composio.gmail.gmail_send_email",
    "status": "draft",
}


def _make_transport(seen: List[Tuple[str, str, Any]], *, approve_403: bool = False) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        body: Any = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/api/v1/pdlc/blueprints/compose":
            return httpx.Response(200, json={"blueprint": _BLUEPRINT_RECORD, "approval_card": _APPROVAL_CARD})
        if request.method == "GET" and request.url.path == f"/api/v1/pdlc/blueprints/{BLUEPRINT_ID}":
            return httpx.Response(200, json={"blueprint": _BLUEPRINT_RECORD, "approval_card": _APPROVAL_CARD})
        if request.method == "POST" and request.url.path == f"/api/v1/pdlc/blueprints/{BLUEPRINT_ID}/stage":
            return httpx.Response(
                200,
                json={
                    "blueprint": {**_BLUEPRINT_RECORD, "status": "staged"},
                    "stg_workflow_id": "wf-stg-123",
                    "approval_card": _APPROVAL_CARD,
                },
            )
        if request.method == "POST" and request.url.path == f"/api/v1/pdlc/blueprints/{BLUEPRINT_ID}/approve-prod":
            if approve_403:
                return httpx.Response(403, json={"detail": "Self-approval blocked by independent approval lock."})
            return httpx.Response(
                200,
                json={
                    "blueprint": {**_BLUEPRINT_RECORD, "status": "active"},
                    "prod_workflow_id": "wf-prod-456",
                    "approval_grant_id": body.get("approval_grant_id") or 914,
                    "promotion": {"status": "pr_opened"},
                    "secret_fingerprint_sha256": "f" * 64,
                },
            )
        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {request.url.path}"})

    return httpx.MockTransport(_handler)


def test_blueprint_compose_and_show(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    res = _invoke(
        [
            "pdlc",
            "blueprint",
            "compose",
            "--app-id",
            APP_ID,
            "--spec-id",
            SPEC_ID,
            "--trigger-event",
            "shipment.received",
            "--connector-action",
            "composio.gmail.gmail_send_email",
            "--webhook-profile",
            "ddef_hmac",
            "--allowlist",
            "ops-stg@acme.example",
            "--allowlist",
            "qa@acme.example",
            "--redact-field",
            "recipient_email",
            "--redact-field",
            "shipping_address",
            "--secret-delivery",
            "external_secrets",
            "--source-run-id",
            RUN_ID,
        ],
        transport=tr,
        config_path=cfg,
    )
    assert res.exit_code == 0
    payload = json.loads(res.output)
    assert payload["blueprint"]["id"] == BLUEPRINT_ID
    assert seen[0] == (
        "POST",
        "/api/v1/pdlc/blueprints/compose",
        {
            "app_id": APP_ID,
            "spec_deliverable_id": SPEC_ID,
            "trigger_event": "shipment.received",
            "webhook_profile": "ddef_hmac",
            "connector_action": "composio.gmail.gmail_send_email",
            "secret_delivery_mode": "external_secrets",
            "allowlist": ["ops-stg@acme.example", "qa@acme.example"],
            "redact_fields": ["recipient_email", "shipping_address"],
            "source_run_id": RUN_ID,
        },
    )

    res_show = _invoke(["pdlc", "blueprint", "show", BLUEPRINT_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert res_show.exit_code == 0
    assert "shipment.received" in res_show.output
    assert "composio.gmail.gmail_send_email" in res_show.output
    assert "acme-prod" in res_show.output
    assert seen[-1] == ("GET", f"/api/v1/pdlc/blueprints/{BLUEPRINT_ID}", None)


def test_blueprint_stage_requires_confirm_and_sends_confirmed_payload(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    missing_confirm = _invoke(
        [
            "pdlc",
            "blueprint",
            "stage",
            BLUEPRINT_ID,
            "--connector-action",
            "composio.gmail.gmail_send_email",
            "--webhook-profile",
            "ddef_hmac",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert missing_confirm.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert len(seen) == 0

    staged = _invoke(
        [
            "pdlc",
            "blueprint",
            "stage",
            BLUEPRINT_ID,
            "--confirm",
            "--connector-action",
            "composio.gmail.gmail_send_email",
            "--webhook-profile",
            "ddef_hmac",
            "--allowlist",
            "ops-stg@acme.example",
            "--redact-field",
            "recipient_email",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert staged.exit_code == 0
    data = json.loads(staged.output)
    assert data["stg_workflow_id"] == "wf-stg-123"
    assert seen[-1] == (
        "POST",
        f"/api/v1/pdlc/blueprints/{BLUEPRINT_ID}/stage",
        {
            "confirmed": True,
            "confirmed_connector_action": "composio.gmail.gmail_send_email",
            "confirmed_allowlist": ["ops-stg@acme.example"],
            "confirmed_redact_fields": ["recipient_email"],
            "confirmed_webhook_profile": "ddef_hmac",
        },
    )


def test_blueprint_approve_prod_and_error_guards(tmp_path: Path):
    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    seen: List[Tuple[str, str, Any]] = []
    tr = _make_transport(seen)

    approved = _invoke(
        [
            "pdlc",
            "blueprint",
            "approve-prod",
            BLUEPRINT_ID,
            "--image-digest",
            DIGEST,
            "--commit-sha",
            COMMIT_SHA,
            "--source-run-id",
            RUN_ID,
            "--approval-grant-id",
            "914",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert approved.exit_code == 0
    data = json.loads(approved.output)
    assert data["prod_workflow_id"] == "wf-prod-456"
    assert data["approval_grant_id"] == 914
    assert seen[-1] == (
        "POST",
        f"/api/v1/pdlc/blueprints/{BLUEPRINT_ID}/approve-prod",
        {
            "image_digest": DIGEST,
            "commit_sha": COMMIT_SHA,
            "source_run_id": RUN_ID,
            "confirm_approve": True,
            "approval_grant_id": 914,
        },
    )

    for bad_args in (
        ["pdlc", "blueprint", "show", "not-a-uuid"],
        [
            "pdlc",
            "blueprint",
            "approve-prod",
            BLUEPRINT_ID,
            "--image-digest",
            "bad-digest",
            "--commit-sha",
            COMMIT_SHA,
            "--source-run-id",
            RUN_ID,
        ],
        [
            "pdlc",
            "blueprint",
            "approve-prod",
            BLUEPRINT_ID,
            "--image-digest",
            DIGEST,
            "--commit-sha",
            "short",
            "--source-run-id",
            RUN_ID,
        ],
    ):
        bad = _invoke(bad_args, transport=tr, config_path=cfg)
        assert bad.exit_code == int(ExitCode.AUTH_OR_USAGE)

    denied = _invoke(
        [
            "pdlc",
            "blueprint",
            "approve-prod",
            BLUEPRINT_ID,
            "--image-digest",
            DIGEST,
            "--commit-sha",
            COMMIT_SHA,
            "--source-run-id",
            RUN_ID,
        ],
        transport=_make_transport(seen, approve_403=True),
        config_path=cfg,
    )
    assert denied.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert TOKEN not in denied.output
