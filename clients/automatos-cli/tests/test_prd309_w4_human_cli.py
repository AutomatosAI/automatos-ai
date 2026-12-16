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


def _save_human(
    config_path: Path,
    url: str = "https://auto.example.com",
    token: str = "ams_test_tok_1234567890",
    *,
    allow_insecure_http: bool = False,
):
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
                allow_insecure_http=allow_insecure_http,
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


def test_saas_refusal_ssrf_path_validation_and_insecure_http_origin_isolation(tmp_path: Path):
    def saas_handler(_request: httpx.Request) -> httpx.Response:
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

    # Malicious server-supplied absolute URL in whoami_path / exchange_path refused (SSRF prevention)
    def ssrf_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "edition": "local",
                "mode": "local_operator",
                "supported": True,
                "whoami_path": "https://attacker.example/steal",
            },
        )

    res_ssrf = _run(
        ["auth", "login", "--user", "--url", "https://auto.example.com", "--no-browser"],
        transport=httpx.MockTransport(ssrf_handler),
        config_path=cfg_path,
    )
    assert res_ssrf.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "Invalid API path" in res_ssrf.output

    # Server key ak_srv_ is strictly refused on human endpoints
    res_srv = _run(
        ["credentials", "list", "--url", "https://auto.example.com"],
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[])),
        config_path=cfg_path,
        env={"AUTOMATOS_SESSION_TOKEN": "ak_srv_should_never_be_accepted"},
    )
    assert res_srv.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "ak_srv_" in res_srv.output

    # Stored allow_insecure_http=True on dev host does NOT leak to another remote HTTP origin
    _save_human(cfg_path, url="http://dev.internal:8000", allow_insecure_http=True)
    res_http_bleed = _run(
        ["credentials", "list", "--url", "http://other.remote.example"],
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[])),
        config_path=cfg_path,
        env={"AUTOMATOS_SESSION_TOKEN": "ams_env_token_xyz"},
    )
    assert res_http_bleed.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "Refusing non-HTTPS URL" in res_http_bleed.output


def _make_human_api_transport(seen, captured_bodies):
    def _post_credential(payload):
        if payload.get("name") == "Trigger422":
            return httpx.Response(
                422,
                json={"detail": [{"loc": ["body", "credential_data", "token"], "msg": "string too short", "input": payload["credential_data"]["token"]}]},
            )
        return httpx.Response(201, json={"id": 44, "name": payload["name"], "source_kind": payload["source_kind"]})

    routes = {
        ("GET", "/api/v1/auth/cli/whoami"): lambda _p: httpx.Response(200, json={"user_id": 1, "email": "dave@example.com", "role": "owner", "edition": "enterprise"}),
        ("POST", "/api/v1/auth/sign-out"): lambda _p: httpx.Response(204),
        ("GET", "/api/credentials/types"): lambda _p: httpx.Response(200, json=[{"id": 9, "name": "telemetry_bearer_token"}, {"id": 10, "name": "telemetry_basic_auth"}]),
        ("POST", "/api/credentials/"): _post_credential,
        ("GET", "/api/credentials/44"): lambda _p: httpx.Response(200, json={"id": 44, "name": "Prom Token", "used_by": [{"kind": "telemetry_datasource", "id": "ds-1", "name": "Prod Prom", "href": "/tools#telemetry-datasources"}]}),
        ("POST", "/api/credentials/44/test"): lambda _p: httpx.Response(200, json={"status": "ok"}),
        ("GET", "/api/dashboards/datasources"): lambda _p: httpx.Response(
            200,
            json={
                "datasources": [
                    {"id": "ds-1", "name": "Prod Prom", "engine": "prometheus", "auth_mode": "bearer", "allow_agent_read": False, "credential_id": 44},
                    {"id": "ds-2", "name": "Legacy Prom", "engine": "prometheus", "auth_mode": "none", "allow_agent_read": "yes"},
                ]
            },
        ),
        ("POST", "/api/dashboards/datasources"): lambda p: httpx.Response(
            201,
            json={"id": "ds-1", "name": p["name"], "engine": p["engine"], "auth_mode": p["auth_mode"], "allow_agent_read": p.get("allow_agent_read", False)},
        ),
        ("PATCH", "/api/dashboards/datasources/ds-1"): lambda p: httpx.Response(
            200,
            json={"id": "ds-1", "name": "Prod Prom", "engine": "prometheus", "auth_mode": "bearer", "allow_agent_read": p.get("allow_agent_read", False)},
        ),
        ("POST", "/api/dashboards/datasources/ds-1/test"): lambda _p: httpx.Response(403, json={"code": "step_up_required", "message": "Sign in again"}),
        ("GET", "/api/workspaces/current/alerts"): lambda _p: httpx.Response(200, json={"alerts": [{"id": 77, "alertname": "High5xx", "status": "firing", "severity": "critical"}], "count": 1}),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((
            request.method,
            request.url.path,
            str(request.url.query),
            request.headers.get("Authorization"),
            request.headers.get("X-Workspace-ID"),
        ))
        payload = json.loads(request.content) if request.content else None
        if payload is not None:
            captured_bodies.append((request.url.path, payload))
        fn = routes.get((request.method, request.url.path))
        return fn(payload) if fn else httpx.Response(200, json=[])

    return httpx.MockTransport(handler)


def test_credentials_create_redaction_used_by_and_vault_ref(tmp_path: Path):
    seen, captured_bodies = [], []
    cfg_path = tmp_path / "config.toml"
    _save_human(cfg_path)
    transport = _make_human_api_transport(seen, captured_bodies)

    created = _run(
        ["credentials", "create", "--name", "Prom Token", "--type", "telemetry_bearer_token", "--secret-stdin", "--json"],
        transport=transport,
        config_path=cfg_path,
        input_text="my-stdin-secret-value\n",
    )
    assert created.exit_code == 0 and json.loads(created.stdout)["id"] == 44

    # 422 Pydantic validation error MUST NOT echo stdin secret value
    err_422 = _run(
        ["credentials", "create", "--name", "Trigger422", "--type", "telemetry_bearer_token", "--secret-stdin"],
        transport=transport,
        config_path=cfg_path,
        input_text="ultra-secret-leaked-input-422\n",
    )
    assert err_422.exit_code == int(ExitCode.ACTION_ERROR)
    assert "ultra-secret-leaked-input-422" not in err_422.output
    assert "string too short" in err_422.output

    # used-by calls GET /api/credentials/44 and reads used_by
    used_by = _run(["credentials", "used-by", "44", "--json"], transport=transport, config_path=cfg_path)
    assert used_by.exit_code == 0
    assert json.loads(used_by.stdout)["used_by"][0]["id"] == "ds-1"

    # Cloud vault reference with --plain-field, --field-map, --version-stage, --test
    vault_ref = _run(
        [
            "credentials", "add-vault-ref", "--name", "AWS Basic", "--type", "telemetry_basic_auth",
            "--source-kind", "aws_secrets_manager",
            "--secret-arn", "arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom",
            "--role-arn", "arn:aws:iam::123456789012:role/prom-reader",
            "--version-stage", "AWSCURRENT",
            "--plain-field", "username=prom",
            "--field-map", "password=pw",
            "--test", "--json",
        ],
        transport=transport,
        config_path=cfg_path,
    )
    assert vault_ref.exit_code == 0
    vr_data = json.loads(vault_ref.stdout)
    assert vr_data["source_kind"] == "aws_secrets_manager" and vr_data["test_result"]["status"] == "ok"
    vault_payload = [b for p, b in captured_bodies if p == "/api/credentials/" and b["name"] == "AWS Basic"][0]
    assert vault_payload["external_source_config"]["plain_fields"] == {"username": "prom"}
    assert vault_payload["external_source_config"]["field_map"] == {"password": "pw"}
    assert vault_payload["external_source_config"]["version_stage"] == "AWSCURRENT"


def test_datasources_alerts_whoami_and_logout_revocation(tmp_path: Path):
    seen, captured_bodies = [], []
    cfg_path = tmp_path / "config.toml"
    _save_human(cfg_path)
    transport = _make_human_api_transport(seen, captured_bodies)

    who = _run(["auth", "whoami", "--json"], transport=transport, config_path=cfg_path)
    assert who.exit_code == 0 and json.loads(who.stdout)["email"] == "dave@example.com"

    # PRD-311 Wave 4: --agent-read / --no-agent-read on datasources create & update, and AGENT_READ table column
    ds_default = _run(
        ["datasources", "create", "--name", "Default Prom", "--engine", "prometheus", "--base-url", "https://prom.example", "--tenant-value", "payments", "--json"],
        transport=transport,
        config_path=cfg_path,
    )
    assert ds_default.exit_code == 0
    post_default = [b for p, b in captured_bodies if p == "/api/dashboards/datasources" and b["name"] == "Default Prom"][0]
    assert "allow_agent_read" not in post_default

    ds_explicit = _run(
        ["datasources", "create", "--name", "QnA Prom", "--engine", "prometheus", "--base-url", "https://prom.example", "--tenant-value", "payments", "--agent-read", "--json"],
        transport=transport,
        config_path=cfg_path,
    )
    assert ds_explicit.exit_code == 0 and json.loads(ds_explicit.stdout)["allow_agent_read"] is True
    post_explicit = [b for p, b in captured_bodies if p == "/api/dashboards/datasources" and b["name"] == "QnA Prom"][0]
    assert post_explicit["allow_agent_read"] is True

    ds_no_read = _run(
        ["datasources", "create", "--name", "Locked Prom", "--engine", "prometheus", "--base-url", "https://prom.example", "--tenant-value", "payments", "--no-agent-read", "--json"],
        transport=transport,
        config_path=cfg_path,
    )
    assert ds_no_read.exit_code == 0
    post_locked = [b for p, b in captured_bodies if p == "/api/dashboards/datasources" and b["name"] == "Locked Prom"][0]
    assert post_locked["allow_agent_read"] is False

    ds_patch = _run(
        ["datasources", "update", "ds-1", "--no-agent-read", "--json"],
        transport=transport,
        config_path=cfg_path,
    )
    assert ds_patch.exit_code == 0
    patch_body = [b for p, b in captured_bodies if p == "/api/dashboards/datasources/ds-1"][-1]
    assert patch_body == {"allow_agent_read": False}

    ds_patch_on = _run(
        ["datasources", "update", "ds-1", "--agent-read", "--json"],
        transport=transport,
        config_path=cfg_path,
    )
    assert ds_patch_on.exit_code == 0
    patch_body_on = [b for p, b in captured_bodies if p == "/api/dashboards/datasources/ds-1"][-1]
    assert patch_body_on == {"allow_agent_read": True}

    runner = CliRunner()
    tbl_ctx = AppContext(config_path=cfg_path, env={}, transport=transport, output_mode=OutputMode.TABLE)
    ds_tbl = runner.invoke(cli, ["datasources", "list"], obj=tbl_ctx, catch_exceptions=False)
    assert ds_tbl.exit_code == 0 and "AGENT_READ" in ds_tbl.stdout and ds_tbl.stdout.count("off") >= 2

    # Path traversal in datasource_id refused before HTTP request
    bad_ds = _run(["datasources", "delete", "../../credentials/1"], transport=transport, config_path=cfg_path)
    assert bad_ds.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "Invalid datasource ID" in bad_ds.output

    # step_up_required surfaces clean actionable re-auth guidance with code=step_up_required
    step_up = _run(["datasources", "test", "ds-1", "--json"], transport=transport, config_path=cfg_path)
    assert step_up.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "step_up_required" in step_up.output and "automatos auth login --user" in step_up.output

    # Alerts list --quiet emits alert IDs
    alerts_q = _run(["alerts", "list", "--status", "firing", "--quiet"], transport=transport, config_path=cfg_path)
    assert alerts_q.exit_code == 0 and alerts_q.stdout.strip() == "77"

    # Logout --user revokes server-side ams_ session via POST /api/v1/auth/sign-out and clears local session
    logout = _run(["auth", "logout", "--user", "--json"], transport=transport, config_path=cfg_path)
    assert logout.exit_code == 0 and json.loads(logout.stdout)["server_revoked"] is True
    assert any(m == "POST" and p == "/api/v1/auth/sign-out" for m, p, _, _, _ in seen)
    # X-Workspace-ID from stored human session MUST be sent on whoami, datasources, and alerts
    ws_headers = [ws for _m, p, _q, _a, ws in seen if p in ("/api/v1/auth/cli/whoami", "/api/dashboards/datasources/ds-1/test", "/api/workspaces/current/alerts")]
    assert ws_headers and all(ws == "11111111-1111-1111-1111-111111111111" for ws in ws_headers)

    # Path injection (?, #, \, ..) in server-supplied API path refused
    from automatos_cli.errors import ConfigError
    from automatos_cli.rest_client import validate_relative_api_path
    import pytest

    for bad_path in ("/sign-in/cli#frag", "/sign-in/cli?x=1", "/api/../secret", "/api\\evil", "https://evil.example/x"):
        with pytest.raises(ConfigError):
            validate_relative_api_path(bad_path)


def test_local_paired_login_whoami_and_logout_revokes_device(tmp_path: Path):
    seen = []
    pair_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get("authorization"), request.headers.get("x-workspace-id")))
        if request.url.path == "/api/v1/auth/cli/config":
            return httpx.Response(
                200,
                json={
                    "edition": "local",
                    "mode": "local_paired",
                    "supported": True,
                    "whoami_path": "/api/v1/auth/cli/whoami",
                    "message": "This local install requires a paired device token (Settings -> Phones & devices).",
                },
            )
        if request.url.path == "/api/v1/mobile/pair" and request.method == "POST":
            body = json.loads(request.content)
            pair_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "device_id": "22222222-2222-2222-2222-222222222222",
                    "workspace_id": "00000000-0000-0000-0000-0000000000c1",
                    "token": "amd_paired_secret_token_987654",
                    "rotate_after": "2027-01-15T00:00:00Z",
                },
            )
        if request.url.path == "/api/v1/auth/cli/whoami":
            assert request.headers.get("authorization") == "Bearer amd_paired_secret_token_987654"
            return httpx.Response(
                200,
                json={
                    "user_id": 1,
                    "email": "local@automatos.local",
                    "workspace_id": "00000000-0000-0000-0000-0000000000c1",
                    "role": "super_admin",
                    "edition": "local",
                    "auth_type": "device",
                },
            )
        if request.url.path == "/api/v1/mobile/devices/22222222-2222-2222-2222-222222222222" and request.method == "DELETE":
            return httpx.Response(200, json={"revoked": True})
        return httpx.Response(404)

    cfg_path = tmp_path / "config.toml"
    transport = httpx.MockTransport(handler)

    # Without --pairing-code in non-TTY, fail with actionable guidance
    missing = _run(
        ["auth", "login", "--user", "--url", "http://127.0.0.1:8000", "--json"],
        transport=transport,
        config_path=cfg_path,
    )
    assert missing.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "--pairing-code" in missing.output

    # --pairing-code (even empty) without --user refused
    no_user = _run(
        ["auth", "login", "--url", "http://127.0.0.1:8000", "--pairing-code", ""],
        transport=transport,
        config_path=cfg_path,
    )
    assert no_user.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "--pairing-code requires --user" in no_user.output

    # Pair cleanly via --pairing-code, never echo raw amd_ token
    res = _run(
        ["auth", "login", "--user", "--url", "http://127.0.0.1:8000", "--pairing-code", "ABCD-1234", "--json"],
        transport=transport,
        config_path=cfg_path,
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["mode"] == "local_paired"
    assert data["workspace_id"] == "00000000-0000-0000-0000-0000000000c1"
    assert "amd_paired_secret_token_987654" not in res.output
    assert pair_bodies[0]["code"] == "ABCD-1234"
    assert pair_bodies[0]["platform"] == "web"
    assert pair_bodies[0]["install_id"].startswith("cli-")

    sess_path = tmp_path / "session.json"
    assert sess_path.exists()
    if os.name != "nt":
        assert stat.S_IMODE(sess_path.stat().st_mode) == 0o600

    # Saved local_paired session authenticates auth whoami cleanly
    who = _run(["auth", "whoami", "--json"], transport=transport, config_path=cfg_path)
    assert who.exit_code == 0, who.output
    assert json.loads(who.stdout)["auth_type"] == "device"
    assert "amd_paired_secret_token_987654" not in who.output

    # Logout --user revokes the paired device via DELETE /api/v1/mobile/devices/{device_id}
    out = _run(["auth", "logout", "--user", "--json"], transport=transport, config_path=cfg_path)
    assert out.exit_code == 0, out.output
    assert json.loads(out.stdout)["server_revoked"] is True
    assert any(m == "DELETE" and p == "/api/v1/mobile/devices/22222222-2222-2222-2222-222222222222" for m, p, _, _ in seen)


def test_local_paired_failure_cleanup_secret_redaction_and_mode_guard(tmp_path: Path):
    revoked = []

    def fail_whoami_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/cli/config":
            return httpx.Response(200, json={"edition": "local", "mode": "local_paired", "supported": True})
        if request.url.path == "/api/v1/mobile/pair":
            return httpx.Response(
                200,
                json={
                    "device_id": "33333333-3333-3333-3333-333333333333",
                    "workspace_id": "00000000-0000-0000-0000-0000000000c1",
                    "token": "amd_orphan_secret_token_xyz999",
                },
            )
        if request.url.path == "/api/v1/auth/cli/whoami":
            return httpx.Response(500, json={"detail": "boom amd_orphan_secret_token_xyz999"})
        if request.url.path == "/api/v1/mobile/devices/33333333-3333-3333-3333-333333333333" and request.method == "DELETE":
            revoked.append(request.url.path)
            return httpx.Response(200, json={"revoked": True})
        return httpx.Response(404)

    cfg_path = tmp_path / "config.toml"
    failed = _run(
        ["auth", "login", "--user", "--url", "http://127.0.0.1:8000", "--pairing-code", "SECRET-CODE-99", "--json"],
        transport=httpx.MockTransport(fail_whoami_handler),
        config_path=cfg_path,
    )
    assert failed.exit_code != 0
    assert revoked == ["/api/v1/mobile/devices/33333333-3333-3333-3333-333333333333"]
    assert "amd_orphan_secret_token_xyz999" not in failed.output
    assert "SECRET-CODE-99" not in failed.output

    # Pairing code echoed by server error on /pair must be redacted too
    def pair_echo_err(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/cli/config":
            return httpx.Response(200, json={"edition": "local", "mode": "local_paired", "supported": True})
        return httpx.Response(401, json={"detail": "bad code SECRET-CODE-88"})

    echoed = _run(
        ["auth", "login", "--user", "--url", "http://127.0.0.1:8000", "--pairing-code", "SECRET-CODE-88", "--json"],
        transport=httpx.MockTransport(pair_echo_err),
        config_path=cfg_path,
    )
    assert echoed.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "SECRET-CODE-88" not in echoed.output

    # --pairing-code against local_operator mode must fail rather than silently ignoring flag
    def local_op(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"edition": "local", "mode": "local_operator", "supported": True})

    wrong_mode = _run(
        ["auth", "login", "--user", "--url", "http://127.0.0.1:8000", "--pairing-code", "ABCD-1234", "--json"],
        transport=httpx.MockTransport(local_op),
        config_path=cfg_path,
    )
    assert wrong_mode.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "LOCAL_REMOTE_ACCESS=paired" in wrong_mode.output
