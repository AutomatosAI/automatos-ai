"""PRD-325 Wave 1 CLI tests: ``automatos pdlc spec`` & ``automatos pdlc context-packet``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pytest
from click.testing import CliRunner

from automatos_cli.context import AppContext
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.session import HumanSession, save_sessions

WS_ID = "88888888-8888-4888-8888-888888888888"
MSG_ID = "11111111-1111-4111-8111-111111111111"
APP_ID = "22222222-2222-4222-8222-222222222222"
DELIVERABLE_ID = "33333333-3333-4333-8333-333333333333"
DIGEST = "a" * 64
PACKET_SHA = "b" * 64


def _save_human(config_path: Path, token: str = "ams_spec_test_secret_token") -> None:
    save_sessions(
        {
            "default": HumanSession(
                profile="default",
                url="https://auto.example.com",
                mode="oidc_broker",
                session_token=token,
                email="dev@example.com",
                workspace_id=WS_ID,
            )
        },
        config_path.parent / "session.json",
        env={},
    )


def _invoke(
    args: List[str],
    *,
    transport: httpx.BaseTransport,
    config_path: Path,
    mode: OutputMode = OutputMode.JSON,
    env: Optional[Dict[str, str]] = None,
):
    ctx = AppContext(
        config_path=config_path,
        env=env if env is not None else {},
        transport=transport,
        output_mode=mode,
    )
    return CliRunner().invoke(cli, args, obj=ctx, catch_exceptions=False)


def _sample_spec(version: int = 1, l0_bypass: bool = False) -> Dict[str, Any]:
    return {
        "spec_id": "spec_t42_l0" if l0_bypass else "spec_t42_gm_a1b2c3d4",
        "deliverable_id": DELIVERABLE_ID,
        "version": version,
        "ceremony_tier": "L0" if l0_bypass else "L1",
        "risk_tier": "routine" if l0_bypass else "standard",
        "digest_sha256": DIGEST,
        "l0_bypass": l0_bypass,
        "requirements": [{"id": "REQ-01", "statement": "Scope replay checks", "status": "active"}],
        "acceptance_criteria": [{"id": "AC-01", "req_ids": ["REQ-01"], "statement": "Return 404", "status": "active"}],
        "traceability": {"ok": True},
    }


def _sample_packet() -> Dict[str, Any]:
    return {
        "schema_version": "context_packet@1",
        "packet_sha256": PACKET_SHA,
        "total_tokens": 8222,
        "token_budget": 12000,
        "tokenizer": "cl100k_base",
        "included_count": 6,
        "truncated_count": 1,
        "excluded_count": 3,
        "budget_by_tier": {
            "spec_slice": 900,
            "touched_files": 4200,
            "neighbors_1hop": 2100,
            "path_matched_standards": 1022,
            "compound_learnings": 0,
        },
        "included": [{"id": "src/a.py", "tier": "touched_files", "tokens": 4200}],
        "truncated": [{"id": "src/b.py", "tier": "neighbors_1hop", "tokens": 350}],
        "excluded": [{"id": "src/c.py", "tier": "neighbors_1hop", "tokens": 900}],
    }


def test_spec_compile_show_amend_and_l0_bypass(tmp_path: Path) -> None:
    seen: List[Tuple[str, str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == "Bearer ams_spec_test_secret_token"
        body = json.loads(req.content) if req.content else None
        seen.append((req.method, req.url.path, body))
        if req.method == "POST" and req.url.path == "/api/v1/pdlc/specs/compile":
            return httpx.Response(201, json=_sample_spec(version=1))
        if req.method == "GET" and req.url.path == f"/api/v1/pdlc/specs/{DELIVERABLE_ID}":
            return httpx.Response(200, json=_sample_spec(version=1))
        if req.method == "POST" and req.url.path == f"/api/v1/pdlc/specs/{DELIVERABLE_ID}/amend":
            return httpx.Response(200, json=_sample_spec(version=2))
        if req.method == "POST" and req.url.path == "/api/v1/pdlc/specs/l0-bypass":
            return httpx.Response(201, json=_sample_spec(version=1, l0_bypass=True))
        return httpx.Response(404)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = httpx.MockTransport(handler)

    compiled = _invoke(
        [
            "pdlc", "spec", "compile",
            "--message-id", MSG_ID,
            "--card-id", "gm_a1b2c3d4",
            "--app-id", APP_ID,
            "--ticket-id", "42",
            "--commit-to-repo",
            "--json",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert compiled.exit_code == 0, compiled.output
    assert json.loads(compiled.stdout)["spec_id"] == "spec_t42_gm_a1b2c3d4"
    assert seen[-1] == (
        "POST",
        "/api/v1/pdlc/specs/compile",
        {
            "message_id": MSG_ID,
            "card_id": "gm_a1b2c3d4",
            "app_id": APP_ID,
            "ticket_id": 42,
            "commit_to_repo": True,
        },
    )

    shown = _invoke(["pdlc", "spec", "show", DELIVERABLE_ID], transport=tr, config_path=cfg, mode=OutputMode.TABLE)
    assert shown.exit_code == 0, shown.output
    assert "spec_t42_gm_a1b2c3d4" in shown.stdout
    assert DIGEST[:12] in shown.stdout
    assert seen[-1] == ("GET", f"/api/v1/pdlc/specs/{DELIVERABLE_ID}", None)

    amended = _invoke(
        [
            "pdlc", "spec", "amend", DELIVERABLE_ID,
            "--reason", "Tighten webhook auth",
            "--risk-tier", "sensitive",
            "--add-req", "Reject unsigned webhooks",
            "--add-ac", '{"req_ids":["REQ-02"],"statement":"Return 401 on missing sig"}',
            "--json",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert amended.exit_code == 0, amended.output
    assert json.loads(amended.stdout)["version"] == 2
    assert seen[-1] == (
        "POST",
        f"/api/v1/pdlc/specs/{DELIVERABLE_ID}/amend",
        {
            "reason": "Tighten webhook auth",
            "risk_tier": "sensitive",
            "add_requirements": ["Reject unsigned webhooks"],
            "add_acceptance_criteria": [{"req_ids": ["REQ-02"], "statement": "Return 401 on missing sig"}],
        },
    )

    bypass = _invoke(
        [
            "pdlc", "spec", "l0-bypass",
            "--ticket-id", "42",
            "--summary", "Fix typo in error message",
            "--files-count", "1",
            "--lines-count", "4",
            "--json",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert bypass.exit_code == 0, bypass.output
    assert json.loads(bypass.stdout)["l0_bypass"] is True
    assert seen[-1] == (
        "POST",
        "/api/v1/pdlc/specs/l0-bypass",
        {
            "ticket_id": 42,
            "summary": "Fix typo in error message",
            "files_count": 1,
            "lines_count": 4,
            "risk_tier": "routine",
        },
    )

    bypass_std = _invoke(
        [
            "pdlc", "spec", "l0-bypass",
            "--ticket-id", "42",
            "--summary", "Attempt standard tier",
            "--files-count", "1",
            "--lines-count", "4",
            "--risk-tier", "standard",
            "--json",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert bypass_std.exit_code == 0, bypass_std.output
    assert seen[-1][2]["risk_tier"] == "standard"


def test_context_packet_preview_json_and_table(tmp_path: Path) -> None:
    seen: List[Tuple[str, str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        seen.append((req.method, req.url.path, body))
        if req.method == "POST" and req.url.path == "/api/v1/pdlc/context-packets/preview":
            return httpx.Response(200, json=_sample_packet())
        return httpx.Response(404)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    tr = httpx.MockTransport(handler)

    res_json = _invoke(
        [
            "pdlc", "context-packet", "preview",
            "--app-id", APP_ID,
            "--touched-files", "src/a.py, src/b.py",
            "--spec-id", "spec_t42_gm_a1b2c3d4",
            "--budget-tokens", "10000",
            "--json",
        ],
        transport=tr,
        config_path=cfg,
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    assert data["packet_sha256"] == PACKET_SHA
    assert data["total_tokens"] == 8222
    assert seen[-1] == (
        "POST",
        "/api/v1/pdlc/context-packets/preview",
        {
            "app_id": APP_ID,
            "touched_files": ["src/a.py", "src/b.py"],
            "spec_id": "spec_t42_gm_a1b2c3d4",
            "budget_tokens": 10000,
        },
    )

    res_tbl = _invoke(
        [
            "pdlc", "context-packet", "preview",
            "--app-id", APP_ID,
            "--touched-files", "src/a.py",
        ],
        transport=tr,
        config_path=cfg,
        mode=OutputMode.TABLE,
    )
    assert res_tbl.exit_code == 0, res_tbl.output
    assert PACKET_SHA[:12] in res_tbl.stdout
    assert "path_matched_standards" in res_tbl.stdout
    assert seen[-1][2]["budget_tokens"] == 12000


@pytest.mark.parametrize(
    "bad_args",
    [
        ["pdlc", "spec", "compile", "--message-id", "not-a-uuid", "--card-id", "gm_1"],
        ["pdlc", "spec", "compile", "--message-id", MSG_ID, "--card-id", "   "],
        ["pdlc", "spec", "show", "not-a-uuid"],
        ["pdlc", "spec", "amend", DELIVERABLE_ID, "--reason", "   "],
        ["pdlc", "spec", "amend", DELIVERABLE_ID, "--reason", "ok", "--risk-tier", "low"],
        ["pdlc", "spec", "amend", DELIVERABLE_ID, "--reason", "ok", "--add-req", "{bad json"],
        ["pdlc", "spec", "amend", DELIVERABLE_ID, "--reason", "ok", "--add-ac", "[]"],
        ["pdlc", "spec", "l0-bypass", "--ticket-id", "../bad", "--summary", "ok", "--files-count", "1", "--lines-count", "2"],
        ["pdlc", "spec", "l0-bypass", "--ticket-id", "0", "--summary", "ok", "--files-count", "1", "--lines-count", "2"],
        ["pdlc", "context-packet", "preview", "--app-id", "bad", "--touched-files", "a.py"],
        ["pdlc", "context-packet", "preview", "--app-id", APP_ID, "--touched-files", " , "],
        ["pdlc", "context-packet", "preview", "--app-id", APP_ID, "--touched-files", "../secret.py"],
        ["pdlc", "context-packet", "preview", "--app-id", APP_ID, "--touched-files", "/etc/passwd"],
        ["pdlc", "context-packet", "preview", "--app-id", APP_ID, "--touched-files", "a.py", "--budget-tokens", "500"],
        ["pdlc", "context-packet", "preview", "--app-id", APP_ID, "--touched-files", "a.py", "--budget-tokens", "99999"],
    ],
)
def test_spec_and_context_cli_rejects_bad_inputs_before_network(tmp_path: Path, bad_args: List[str]) -> None:
    calls: List[str] = []

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(500)

    cfg = tmp_path / "config.toml"
    _save_human(cfg)
    res = _invoke(bad_args, transport=httpx.MockTransport(fail_if_called), config_path=cfg)
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE), f"{bad_args} -> {res.exit_code}: {res.output}"
    assert calls == []


def test_spec_cli_refuses_server_key(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    res = _invoke(
        ["pdlc", "spec", "show", DELIVERABLE_ID, "--url", "https://auto.example.com"],
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
        config_path=cfg,
        env={"AUTOMATOS_SESSION_TOKEN": "ak_srv_never_on_specs"},
    )
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "ak_srv_" in res.output
