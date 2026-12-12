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
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(cfg_path.parent.stat().st_mode) == 0o700

    reloaded = load_config(cfg_path, env={})
    assert reloaded.profiles["prod.us"].api_key == "fake-token-aaaaaaaaaa"
    assert reloaded.profiles["prod.us"].url == "https://a.example"

    os.chmod(cfg_path, 0o644)
    with pytest.raises(ConfigError, match="chmod 600"):
        load_config(cfg_path, env={})
    loaded = load_config(cfg_path, env={ENV_ALLOW_INSECURE_CONFIG: "1"})
    assert loaded.profiles["prod.us"].api_key == "fake-token-aaaaaaaaaa"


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

    # Profile list & logout.
    obj3 = AppContext(output_mode=OutputMode.TABLE, config_path=cfg_path, env={}, transport=transport)
    pl = runner.invoke(cli, ["profile", "list", "--json"], obj=obj3)
    assert pl.exit_code == 0 and json.loads(pl.stdout)[0]["name"] == "work.eu"

    obj4 = AppContext(output_mode=OutputMode.TABLE, config_path=cfg_path, env={}, transport=transport)
    lo = runner.invoke(cli, ["auth", "logout", "--profile", "work.eu"], obj=obj4)
    assert lo.exit_code == 0
    assert load_config(cfg_path, env={}).profiles == {}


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
    monkeypatch.setenv(ENV_API_KEY, "fake-real-aaaaaaaaaa")
    monkeypatch.delenv(ENV_URL, raising=False)
    real_res = runner.invoke(cli, ["auth", "status", "--json"])
    assert real_res.exit_code == int(ExitCode.AUTH_OR_USAGE)
    err_env = json.loads(real_res.stdout)
    assert err_env["code"] == "config_error"
    assert "fake-real-aaaaaaaaaa" not in real_res.stdout + real_res.stderr


def test_mask_key_and_redact_secret():
    assert mask_key("short_12_ch") == "***"
    assert mask_key("prefix__" + "a" * 12 + "tail") == "prefix__...tail"
    assert redact_secret("Authorization: Bearer " + "z" * 16, "z" * 16) == "Authorization: Bearer [REDACTED]"
