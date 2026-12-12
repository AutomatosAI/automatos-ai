"""Unit tests for config precedence, 0600 guard, host-bound keys, and auth/profile CLI (PRD-302 US-302-02)."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from automatos_cli.config import (
    ENV_ALLOW_INSECURE_CONFIG,
    ENV_API_KEY,
    ENV_URL,
    ConfigFile,
    Profile,
    load_config,
    mask_key,
    normalize_mcp_url,
    redact_secret,
    resolve_connection,
    save_config,
)
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode


def _mock_mcp_transport(tools: list[dict[str, Any]] | None = None, status: int = 200) -> httpx.MockTransport:
    tool_list = tools if tools is not None else [{"name": "platform_board_snapshot", "description": "Read board"}]

    def handler(request: httpx.Request) -> httpx.Response:
        if status != 200:
            return httpx.Response(status, json={"detail": "error"})
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        if method == "ping":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {}})
        if method == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": tool_list}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {}})

    return httpx.MockTransport(handler)


def test_normalize_url_https_and_malformed_url_guards():
    assert normalize_mcp_url("https://api.example.com") == "https://api.example.com/api/v1/mcp"
    assert normalize_mcp_url("https://api.example.com/api/v1/mcp/") == "https://api.example.com/api/v1/mcp"
    assert normalize_mcp_url("http://localhost:8000") == "http://localhost:8000/api/v1/mcp"
    for bad in (
        "http://api.example.com",
        "https://api.example.com:abc",
        "https://api.example.com:0",
        "https://user:pass@api.example.com",
        "https://api.example.com/api/v1/mcp?tools=all",
        "https://api.example.com#frag",
        "http://[::1",
    ):
        with pytest.raises(ConfigError):
            normalize_mcp_url(bad)
    assert normalize_mcp_url("http://api.example.com", allow_insecure_http=True) == "http://api.example.com/api/v1/mcp"


def test_posix_0600_guard_dotted_profile_names_and_unicode(tmp_path: Path):
    cfg_path = tmp_path / "automatos" / "config.toml"
    cfg = ConfigFile(
        default_profile="prod.us",
        profiles={"prod.us": Profile("prod.us", "https://a.example", "fake-token-aaaaaaaaaa")},
    )
    save_config(cfg, cfg_path, env={})
    if os.name != "nt":
        assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(cfg_path.parent.stat().st_mode) == 0o700

    reloaded = load_config(cfg_path, env={})
    assert reloaded.profiles["prod.us"].api_key == "fake-token-aaaaaaaaaa"
    assert reloaded.profiles["prod.us"].url == "https://a.example"

    if os.name != "nt":
        os.chmod(cfg_path, 0o644)
        with pytest.raises(ConfigError, match="chmod 600"):
            load_config(cfg_path, env={})
        loaded = load_config(cfg_path, env={ENV_ALLOW_INSECURE_CONFIG: "1"})
        assert loaded.profiles["prod.us"].api_key == "fake-token-aaaaaaaaaa"

    # Profile names reject trailing newlines, and string "false" for allow_insecure_http stays False.
    from automatos_cli.config import validate_profile_name
    with pytest.raises(ConfigError):
        validate_profile_name("prod\n")
    raw_cfg = tmp_path / "strict_bool.toml"
    raw_cfg.write_text(
        'default_profile = "s"\n[profiles.s]\nurl = "https://a.example"\napi_key = "fake-bool-aaaaaaaaaa"\n'
        'allow_insecure_http = "false"\n',
        encoding="utf-8",
    )
    if os.name != "nt":
        os.chmod(raw_cfg, 0o600)
    assert load_config(raw_cfg, env={}).profiles["s"].allow_insecure_http is False


def test_host_bound_key_guard_empty_url_and_no_insecure_http_leak(tmp_path: Path):
    cfg_path = tmp_path / "config.toml"
    save_config(
        ConfigFile(
            default_profile="dev",
            profiles={
                "dev": Profile("dev", "http://dev.internal:8000/api/v1/mcp", "fake-dev-aaaaaaaaaa", True),
                "broken": Profile("broken", "", "fake-orphan-aaaaaaaa"),
            },
        ),
        cfg_path,
        env={},
    )
    # Matching origin works with stored key & profile's allow_insecure_http.
    conn = resolve_connection(config_path=cfg_path, env={})
    assert conn.url == "http://dev.internal:8000/api/v1/mcp"

    # Different --url or AUTOMATOS_URL refuses to send the stored profile key!
    with pytest.raises(ConfigError, match="different origin"):
        resolve_connection(url_flag="https://evil.example", config_path=cfg_path, env={})
    with pytest.raises(ConfigError, match="different origin"):
        resolve_connection(config_path=cfg_path, env={ENV_URL: "https://evil.example"})
    # Empty prof.url fails closed too!
    with pytest.raises(ConfigError, match="different origin"):
        resolve_connection(profile_flag="broken", url_flag="https://evil.example", config_path=cfg_path, env={})

    # Default profile's allow_insecure_http MUST NOT leak to an env-overridden host!
    with pytest.raises(ConfigError, match="non-HTTPS"):
        resolve_connection(
            config_path=cfg_path,
            env={ENV_URL: "http://prod.example.com", ENV_API_KEY: "fake-ci-aaaaaaaaaaaa"},
        )

    # Providing AUTOMATOS_API_KEY with HTTPS succeeds, and --url beats env.
    conn2 = resolve_connection(
        url_flag="https://override.example",
        config_path=cfg_path,
        env={ENV_URL: "https://env.example", ENV_API_KEY: "fake-ci-aaaaaaaaaaaa"},
    )
    assert conn2.url == "https://override.example/api/v1/mcp"
    assert conn2.api_key == "fake-ci-aaaaaaaaaaaa"


def test_auth_login_status_profiles_and_logout(tmp_path: Path):
    cfg_path = tmp_path / "config.toml"
    runner = CliRunner()
    transport = _mock_mcp_transport()

    obj = AppContext(output_mode=OutputMode.TABLE, config_path=cfg_path, env={}, transport=transport)
    res = runner.invoke(
        cli,
        ["auth", "login", "--url", "https://api.example.com", "--profile", "work.eu", "--api-key-stdin", "--json"],
        input="fake-login-aaaaaaaaa\n",
        obj=obj,
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["profile"] == "work.eu"
    assert data["callable_tools"] == 1
    assert "fake-login" not in res.stdout

    # Status never leaks key and confirms reachability.
    obj2 = AppContext(output_mode=OutputMode.TABLE, config_path=cfg_path, env={}, transport=transport)
    st = runner.invoke(cli, ["auth", "status", "--json"], obj=obj2)
    assert st.exit_code == 0, st.output
    assert json.loads(st.stdout)["reachable"] is True
    assert "fake-login" not in st.stdout

    # Profile list, logout (keeps URL, clears api_key), and profile remove (never silently switches default to prod).
    obj3 = AppContext(output_mode=OutputMode.TABLE, config_path=cfg_path, env={}, transport=transport)
    pl = runner.invoke(cli, ["profile", "list", "--json"], obj=obj3)
    assert pl.exit_code == 0 and json.loads(pl.stdout)[0]["name"] == "work.eu"

    obj4 = AppContext(output_mode=OutputMode.TABLE, config_path=cfg_path, env={}, transport=transport)
    lo = runner.invoke(cli, ["auth", "logout", "--profile", "work.eu"], obj=obj4)
    assert lo.exit_code == 0
    after_logout = load_config(cfg_path, env={})
    assert after_logout.profiles["work.eu"].url == "https://api.example.com/api/v1/mcp"
    assert after_logout.profiles["work.eu"].api_key == ""

    # Removing the active default profile leaves NO default (never silently switches to another workspace!).
    multi_cfg = tmp_path / "multi.toml"
    save_config(
        ConfigFile(
            default_profile="staging",
            profiles={
                "staging": Profile("staging", "https://staging.example/api/v1/mcp", "fake-stg-aaaaaaaaaaa"),
                "prod": Profile("prod", "https://prod.example/api/v1/mcp", "fake-prd-aaaaaaaaaaa"),
            },
        ),
        multi_cfg,
        env={},
    )
    rm_res = runner.invoke(
        cli,
        ["profile", "remove", "staging"],
        obj=AppContext(output_mode=OutputMode.TABLE, config_path=multi_cfg, env={}),
    )
    assert rm_res.exit_code == 0 and "No default profile is active" in rm_res.stderr
    assert load_config(multi_cfg, env={}).default_profile is None
    with pytest.raises(ConfigError, match="No default profile"):
        resolve_connection(config_path=multi_cfg, env={})

    # Non-TTY auth login without --api-key-stdin fails cleanly with exit 2 (never exit 130).
    non_tty = runner.invoke(
        cli,
        ["auth", "login", "--url", "https://api.example.com"],
        input="",
        obj=AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "nontty.toml", env={}),
    )
    assert non_tty.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "--api-key-stdin" in non_tty.stderr


def test_auth_status_reports_404_and_405_and_real_invocation_without_obj(tmp_path: Path, monkeypatch):
    runner = CliRunner()
    for code in (404, 405):
        obj = AppContext(
            output_mode=OutputMode.TABLE,
            config_path=tmp_path / "missing.toml",
            env={ENV_URL: "https://old.example", ENV_API_KEY: "fake-test-aaaaaaaaaa"},
            transport=_mock_mcp_transport(status=code),
        )
        res = runner.invoke(cli, ["auth", "status"], obj=obj)
        assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
        assert str(code) in res.stderr
        assert "fake-test-aaaaaaaaaa" not in res.stderr

    # Real CLI invocation WITHOUT pre-injected obj still emits JSON error envelope & redacts env secret!
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty-xdg"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "empty-appdata"))
    monkeypatch.setenv(ENV_API_KEY, "fake-real-aaaaaaaaaa")
    monkeypatch.delenv(ENV_URL, raising=False)
    real_res = runner.invoke(cli, ["auth", "status", "--json"])
    assert real_res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    err_env = json.loads(real_res.stdout)
    assert err_env["code"] == "config_error"
    assert "fake-real-aaaaaaaaaa" not in real_res.stdout + real_res.stderr


def test_malformed_api_key_with_control_chars_is_rejected_without_echoing_via_real_transport(tmp_path: Path):
    from automatos_cli.client import McpClient
    from automatos_cli.errors import TransientError

    runner = CliRunner()
    bad_key = "fakeAAAA\nBBBBtail"
    obj = AppContext(
        output_mode=OutputMode.TABLE,
        config_path=tmp_path / "missing.toml",
        env={ENV_URL: "http://127.0.0.1:9", ENV_API_KEY: bad_key},
        transport=httpx.HTTPTransport(),
    )
    res = runner.invoke(cli, ["auth", "status"], obj=obj)
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert "fakeAAAA" not in res.stdout + res.stderr
    assert "BBBBtail" not in res.stdout + res.stderr

    # Direct McpClient construction also rejects malformed keys; LocalProtocolError is sanitized without raw header bytes.
    with pytest.raises(ConfigError):
        McpClient("https://api.example.com", bad_key)

    def raise_local_proto(_req: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("Illegal header value b'Bearer fake-secret-aaaaaaaaaa'")

    with McpClient("https://api.example.com", "fake-secret-aaaaaaaaaa", transport=httpx.MockTransport(raise_local_proto)) as c:
        with pytest.raises(TransientError) as exc_info:
            c.run_action("platform_create_task", {"title": "x"})
        msg = str(exc_info.value)
        assert "LocalProtocolError." in msg
        assert "may already have run" in msg
        assert "fake-secret-aaaaaaaaaa" not in msg


def test_timeout_rejects_nan_inf_and_unused_corrupt_profile_does_not_break_env_auth(tmp_path: Path):
    from automatos_cli.config import ENV_TIMEOUT, resolve_timeout

    for bad in ("nan", "inf", "-inf", "0", "-5"):
        with pytest.raises(ConfigError):
            resolve_timeout(None, env={ENV_TIMEOUT: bad})
        with pytest.raises(ConfigError):
            resolve_timeout(float(bad), env={})

    # Corrupted URL in an unused default profile must not break explicit AUTOMATOS_URL + AUTOMATOS_API_KEY.
    bad_cfg = tmp_path / "corrupt.toml"
    save_config(
        ConfigFile(
            default_profile="broken",
            profiles={"broken": Profile("broken", "not a url", "fake-old-aaaaaaaaaaa", True)},
        ),
        bad_cfg,
        env={},
    )
    conn = resolve_connection(
        config_path=bad_cfg,
        env={ENV_URL: "https://ci.example.com", ENV_API_KEY: "fake-ci-aaaaaaaaaaaa"},
    )
    assert conn.url == "https://ci.example.com/api/v1/mcp"
    assert conn.api_key == "fake-ci-aaaaaaaaaaaa"


def test_pure_env_auth_skips_broken_or_0644_config_and_corrupt_unused_ipv6_profile(tmp_path: Path):
    broken_cfg = tmp_path / "broken.toml"
    broken_cfg.write_text("not = [valid toml", encoding="utf-8")
    if os.name != "nt":
        os.chmod(broken_cfg, 0o644)
    conn = resolve_connection(
        config_path=broken_cfg,
        env={ENV_URL: "https://ci.example.com", ENV_API_KEY: "fake-ci-aaaaaaaaaaaa"},
    )
    assert conn.url == "https://ci.example.com/api/v1/mcp"
    assert conn.api_key == "fake-ci-aaaaaaaaaaaa"

    ipv6_cfg = tmp_path / "ipv6.toml"
    save_config(
        ConfigFile(
            default_profile="bad",
            profiles={"bad": Profile("bad", "http://[::1", "fake-old-aaaaaaaaaaa")},
        ),
        ipv6_cfg,
        env={},
    )
    conn2 = resolve_connection(
        url_flag="https://ci.example.com",
        config_path=ipv6_cfg,
        env={ENV_API_KEY: "fake-ci-aaaaaaaaaaaa"},
    )
    assert conn2.url == "https://ci.example.com/api/v1/mcp"

    ctx = AppContext(
        output_mode=OutputMode.TABLE,
        config_path=ipv6_cfg,
        url="http://plain.internal",
        allow_insecure_http=True,
        env={ENV_API_KEY: "fake-ci-aaaaaaaaaaaa"},
    )
    with ctx.make_client() as client:
        assert client.url == "http://plain.internal/api/v1/mcp"


def test_empty_read_timeout_message_and_recursive_error_extra_redaction(capsys):
    from automatos_cli.client import McpClient
    from automatos_cli.errors import ActionError, TransientError
    from automatos_cli.output import emit_error

    def raise_empty_timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("")

    with McpClient("https://api.example.com", "fake-secret-aaaaaaaaaa", transport=httpx.MockTransport(raise_empty_timeout)) as c:
        with pytest.raises(TransientError) as exc_info:
            c.run_action("platform_create_task", {"title": "x"})
        msg = str(exc_info.value)
        assert "ReadTimeout." in msg
        assert ": ." not in msg

    class _LeakObj:
        def __str__(self) -> str:
            return "obj=fake-secret-aaaaaaaaaa"

    err = ActionError(
        "failed",
        extra={
            "error": "hijack",
            "code": "hijack",
            "exit_code": 0,
            "nested": {"k_fake-secret-aaaaaaaaaa": ["fake-secret-aaaaaaaaaa", _LeakObj()]},
        },
    )
    emit_error(err, OutputMode.JSON, secret="fake-secret-aaaaaaaaaa")
    captured = capsys.readouterr()
    assert "fake-secret-aaaaaaaaaa" not in captured.out + captured.err
    parsed = json.loads(captured.out)
    assert parsed["error"] == "failed"
    assert parsed["code"] == "action_error"
    assert parsed["exit_code"] == int(ExitCode.ACTION_ERROR)
    assert parsed["nested"] == {"k_[REDACTED]": ["[REDACTED]", "obj=[REDACTED]"]}


def test_mask_key_and_redact_secret():
    assert mask_key("short_12_ch") == "***"
    assert mask_key("prefix__" + "a" * 12 + "tail") == "prefix__...tail"
    assert redact_secret("Authorization: Bearer " + "z" * 16, "z" * 16) == "Authorization: Bearer [REDACTED]"
    assert redact_secret("Illegal header value b'Bearer fakeA\\nfakeB'", "fakeA\nfakeB") == (
        "Illegal header value b'Bearer [REDACTED]'"
    )
