"""PRD-309 Wave 4 (D9): Human-auth brokered PKCE login, credentials, datasources & alerts CLI tests."""
from __future__ import annotations

import json
import os
import stat
import threading
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from click.testing import CliRunner

from automatos_cli.context import AppContext
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.session import HumanSession, save_sessions


def _run(args, *, transport, config_path: Path, env=None, input_text=None):
    runner = CliRunner()
    ctx = AppContext(
        config_path=config_path,
        env=env if env is not None else {},
        transport=transport,
        output_mode=OutputMode.JSON,
    )
    return runner.invoke(cli, args, obj=ctx, input=input_text, catch_exceptions=False)


def _save_human(config_path: Path, url: str = "https://auto.example.com", token: str = "ams_test_tok_1234567890"):
    sess_path = config_path.parent / "session.json"
    save_sessions(
        {
            "default": HumanSession(
                profile="default",
                url=url,
                mode="oidc_broker",
                session_token=token,
                email="dave@example.com",
                workspace_id="11111111-1111-1111-1111-111111111111",
            )
        },
        sess_path,
        env={},
    )
    return sess_path


def test_brokered_pkce_user_login_loopback_and_0600_session(tmp_path: Path, monkeypatch):
    exchanged = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/cli/config":
            return httpx.Response(
                200,
                json={
                    "edition": "enterprise",
                    "mode": "oidc_broker",
                    "supported": True,
                    "authorize_page": "/sign-in/cli",
                    "exchange_path": "/api/v1/auth/cli/exchange",
                },
            )
        if request.url.path == "/api/v1/auth/cli/exchange":
            body = json.loads(request.content)
            exchanged.append(body)
            return httpx.Response(
                200,
                json={
                    "session_token": "ams_live_human_session_token_9999",
                    "token_type": "Bearer",
                    "email": "dave@acme.example",
                    "workspace_id": "11111111-1111-1111-1111-111111111111",
                    "idle_expires_at": "2026-12-16T00:00:00Z",
                    "absolute_expires_at": "2026-12-16T06:00:00Z",
                },
            )
        return httpx.Response(404)

    def fake_browser_open(auth_url: str) -> bool:
        parsed = urlparse(auth_url)
        qs = parse_qs(parsed.query)
        redirect_uri = qs["redirect_uri"][0]
        state = qs["state"][0]
        assert qs["code_challenge_method"][0] == "S256"
        assert redirect_uri.startswith("http://127.0.0.1:") and redirect_uri.endswith("/callback")

        def _hit():
            cb = f"{redirect_uri}?{urlencode({'code': 'cli_one_time_code_abc', 'state': state})}"
            urllib.request.urlopen(cb, timeout=5).read()

        threading.Thread(target=_hit, daemon=True).start()
        return True

    monkeypatch.setattr("automatos_cli.pkce_login.webbrowser.open", fake_browser_open)
    cfg_path = tmp_path / "config.toml"
    res = _run(
        ["auth", "login", "--user", "--url", "https://auto.example.com", "--json"],
        transport=httpx.MockTransport(handler),
        config_path=cfg_path,
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["email"] == "dave@acme.example"
    assert "ams_live_human_session_token_9999" not in res.output  # token never echoed!
    assert exchanged[0]["code"] == "cli_one_time_code_abc"
    assert len(exchanged[0]["code_verifier"]) >= 43

    sess_path = tmp_path / "session.json"
    assert sess_path.exists()
    if os.name != "nt":
        assert stat.S_IMODE(sess_path.stat().st_mode) == 0o600


def test_saas_unsupported_edition_and_server_key_refusal(tmp_path: Path):
    def saas_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"edition": "saas", "mode": "unsupported_edition", "supported": False, "message": "Clerk CLI login deferred."},
        )

    cfg_path = tmp_path / "config.toml"
    res = _run(
        ["auth", "login", "--user", "--url", "https://app.automatos.ai", "--no-browser"],
        transport=httpx.MockTransport(saas_handler),
        config_path=cfg_path,
    )
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "Clerk CLI login deferred" in res.output

    # Server key ak_srv_ is strictly refused on human endpoints
    res_srv = _run(
        ["credentials", "list", "--url", "https://auto.example.com"],
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[])),
        config_path=cfg_path,
        env={"AUTOMATOS_SESSION_TOKEN": "ak_srv_should_never_be_accepted"},
    )
    assert res_srv.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "ak_srv_" in res_srv.output


def test_credentials_datasources_alerts_and_step_up_handling(tmp_path: Path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, str(request.url.query), request.headers.get("Authorization")))
        if request.url.path == "/api/v1/auth/cli/whoami":
            return httpx.Response(200, json={"user_id": 1, "email": "dave@example.com", "role": "owner", "edition": "enterprise"})
        if request.url.path == "/api/credentials/types":
            return httpx.Response(200, json=[{"id": 9, "name": "telemetry_bearer_token"}])
        if request.url.path == "/api/credentials/" and request.method == "POST":
            payload = json.loads(request.content)
            return httpx.Response(201, json={"id": 44, "name": payload["name"], "source_kind": payload["source_kind"]})
        if request.url.path == "/api/credentials/44/used-by":
            return httpx.Response(200, json={"credential_id": 44, "references": [{"kind": "telemetry_datasource", "id": "ds-1", "name": "Prod Prom"}]})
        if request.url.path == "/api/dashboards/datasources" and request.method == "POST":
            return httpx.Response(201, json={"id": "ds-1", "name": "Prod Prom", "engine": "prometheus", "auth_mode": "bearer", "credential_id": 44})
        if request.url.path == "/api/dashboards/datasources/ds-1/test":
            return httpx.Response(403, json={"code": "step_up_required", "message": "Sign in again"})
        if request.url.path == "/api/workspaces/current/alerts":
            return httpx.Response(200, json={"alerts": [{"id": 1, "alertname": "High5xx", "status": "firing", "severity": "critical"}], "count": 1})
        return httpx.Response(200, json=[])

    cfg_path = tmp_path / "config.toml"
    _save_human(cfg_path)
    transport = httpx.MockTransport(handler)

    who = _run(["auth", "whoami", "--json"], transport=transport, config_path=cfg_path)
    assert who.exit_code == 0
    assert json.loads(who.output)["email"] == "dave@example.com"

    # Secret passed via --secret-stdin (never CLI flag)
    created = _run(
        ["credentials", "create", "--name", "Prom Token", "--type", "telemetry_bearer_token", "--secret-stdin", "--json"],
        transport=transport,
        config_path=cfg_path,
        input_text="my-stdin-secret-value\n",
    )
    assert created.exit_code == 0
    assert json.loads(created.output)["id"] == 44

    # Unknown --secret flag refused by Click
    bad_flag = _run(
        ["credentials", "create", "--name", "X", "--type", "telemetry_bearer_token", "--secret", "oops"],
        transport=transport,
        config_path=cfg_path,
    )
    assert bad_flag.exit_code == int(ExitCode.AUTH_OR_USAGE)

    # Cloud vault reference (zero secret copy)
    vault_ref = _run(
        [
            "credentials", "add-vault-ref", "--name", "AWS Prom", "--type", "telemetry_bearer_token",
            "--source-kind", "aws_secrets_manager",
            "--secret-arn", "arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom",
            "--role-arn", "arn:aws:iam::123456789012:role/prom-reader", "--json",
        ],
        transport=transport,
        config_path=cfg_path,
    )
    assert vault_ref.exit_code == 0
    assert json.loads(vault_ref.output)["source_kind"] == "aws_secrets_manager"

    # Datasource bound to credential_id
    ds = _run(
        [
            "datasources", "create", "--name", "Prod Prom", "--engine", "prometheus",
            "--base-url", "https://prom.example.com", "--auth-mode", "bearer",
            "--credential-id", "44", "--tenant-label", "namespace", "--tenant-value", "prod", "--json",
        ],
        transport=transport,
        config_path=cfg_path,
    )
    assert ds.exit_code == 0
    assert json.loads(ds.output)["credential_id"] == 44

    # step_up_required surfaces clean actionable re-auth guidance
    step_up = _run(["datasources", "test", "ds-1"], transport=transport, config_path=cfg_path)
    assert step_up.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "automatos auth login --user" in step_up.output

    # Alerts list
    alerts = _run(["alerts", "list", "--status", "firing", "--severity", "critical", "--json"], transport=transport, config_path=cfg_path)
    assert alerts.exit_code == 0
    assert json.loads(alerts.output)["count"] == 1
    assert any(auth == "Bearer ams_test_tok_1234567890" for _, _, _, auth in seen)
