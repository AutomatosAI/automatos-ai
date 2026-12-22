"""Tests for human-session vs server-key MCP profile guidance in config resolution."""
from __future__ import annotations

import pytest

from automatos_cli.config import ENV_PROFILE, resolve_connection
from automatos_cli.errors import ConfigError
from automatos_cli.session import HumanSession, default_session_path, save_sessions


def test_explicit_profile_with_human_session_only_explains_mcp_vs_human_auth(tmp_path):
    cfg_path = tmp_path / "config.toml"
    sess_path = default_session_path(config_path=cfg_path, env={})
    save_sessions(
        {
            "local": HumanSession(
                profile="local",
                url="http://127.0.0.1:8000",
                mode="local_operator",
                session_token="ams_super_secret_should_never_appear",
                allow_insecure_http=True,
            )
        },
        path=sess_path,
        env={},
    )

    with pytest.raises(ConfigError) as exc_info:
        resolve_connection(profile_flag="local", config_path=cfg_path, env={})

    msg = str(exc_info.value)
    assert "human user session" in msg
    assert "not a server-key MCP profile" in msg
    assert "automatos auth login --profile local --url <URL>" in msg
    assert "ams_super_secret_should_never_appear" not in msg


def test_env_profile_with_human_session_only_explains_mcp_vs_human_auth(tmp_path):
    cfg_path = tmp_path / "config.toml"
    sess_path = default_session_path(config_path=cfg_path, env={})
    save_sessions(
        {
            "local": HumanSession(
                profile="local",
                url="http://127.0.0.1:8000",
                mode="local_operator",
                session_token="ams_env_secret_token",
                allow_insecure_http=True,
            )
        },
        path=sess_path,
        env={},
    )

    with pytest.raises(ConfigError) as exc_info:
        resolve_connection(config_path=cfg_path, env={ENV_PROFILE: "local"})

    msg = str(exc_info.value)
    assert "Profile 'local' is signed in as a human user session" in msg
    assert "ams_env_secret_token" not in msg


def test_default_profile_missing_with_human_sessions_present_guides_user_and_counts_overflow(tmp_path):
    cfg_path = tmp_path / "config.toml"
    sess_path = default_session_path(config_path=cfg_path, env={})
    sessions = {
        f"prof-{i}": HumanSession(
            profile=f"prof-{i}",
            url="http://127.0.0.1:8000",
            mode="local_operator",
            session_token=f"ams_hidden_token_value_{i}",
            allow_insecure_http=True,
        )
        for i in range(7)
    }
    save_sessions(sessions, path=sess_path, env={})

    with pytest.raises(ConfigError) as exc_info:
        resolve_connection(config_path=cfg_path, env={})

    msg = str(exc_info.value)
    assert "No server-key MCP profile is configured" in msg
    assert "'prof-0'" in msg
    assert "(+2 more)" in msg
    assert "automatos auth login --url <url>" in msg
    assert "ams_hidden_token_value" not in msg


def test_explicit_unknown_profile_without_human_session_keeps_not_found_error(tmp_path):
    cfg_path = tmp_path / "config.toml"
    with pytest.raises(ConfigError) as exc_info:
        resolve_connection(profile_flag="ghost", config_path=cfg_path, env={})

    msg = str(exc_info.value)
    assert "Profile 'ghost' not found" in msg
    assert "automatos profile list" in msg


def test_malformed_sessions_container_falls_back_cleanly_without_crashing(tmp_path):
    cfg_path = tmp_path / "config.toml"
    sess_path = default_session_path(config_path=cfg_path, env={})
    sess_path.write_text('{"sessions": [1]}\n', encoding="utf-8")
    sess_path.chmod(0o600)

    with pytest.raises(ConfigError) as missing_prof:
        resolve_connection(profile_flag="ghost", config_path=cfg_path, env={})
    assert "Profile 'ghost' not found" in str(missing_prof.value)

    with pytest.raises(ConfigError) as missing_url:
        resolve_connection(config_path=cfg_path, env={})
    assert "No Automatos URL configured" in str(missing_url.value)
