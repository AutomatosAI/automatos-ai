"""Shared fixtures for the CLI host suite — stdlib + pytest only."""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAKE_CLAUDE = Path(__file__).with_name("fake_claude.py")
FAKE_CODEX = Path(__file__).with_name("fake_codex.py")
FAKE_PRINT = Path(__file__).with_name("fake_print_cli.py")
FAKE_COPILOT = Path(__file__).with_name("fake_copilot.py")
FAKE_ANTIGRAVITY = Path(__file__).with_name("fake_antigravity.py")


@pytest.fixture(scope="session", autouse=True)
def _fake_claude_executable():
    for fake in (FAKE_CLAUDE, FAKE_CODEX, FAKE_PRINT, FAKE_COPILOT, FAKE_ANTIGRAVITY):
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def short_tmp():
    """A short temp dir: AF_UNIX socket paths are capped (~104 bytes on macOS)."""
    d = tempfile.mkdtemp(prefix="acli-", dir="/tmp")
    yield Path(d)


@pytest.fixture
def fake_home(short_tmp, monkeypatch):
    """A HOME with a Claude Code that has completed onboarding; nothing else."""
    home = short_tmp / "home"
    home.mkdir()
    (home / ".claude.json").write_text('{"hasCompletedOnboarding": true, "projects": {}}')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    return home


@pytest.fixture
def fake_codex_home(short_tmp, monkeypatch):
    """A HOME whose ~/.codex is logged in with a ChatGPT plan (design §9.1) and
    carries the operator's own config; nothing else."""
    home = short_tmp / "home"
    home.mkdir(exist_ok=True)
    codex = home / ".codex"
    codex.mkdir(exist_ok=True)
    (codex / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "not-a-secret-fixture"}}))
    (codex / "config.toml").write_text('model = "gpt-fake"\nmodel_reasoning_effort = "medium"\n\n[projects."/somewhere/else"]\ntrust_level = "trusted"\n')
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.fixture
def fake_copilot_home(short_tmp, monkeypatch):
    """A HOME whose ~/.copilot is logged in through the keychain (the account
    pointer, no token in the file) and carries the operator's own settings."""
    home = short_tmp / "home"
    home.mkdir(exist_ok=True)
    copilot = home / ".copilot"
    copilot.mkdir(exist_ok=True)
    account = {"host": "https://github.com", "login": "octocat"}
    (copilot / "config.json").write_text(json.dumps({"loggedInUsers": [account], "lastLoggedInUser": account,
                                                     "trustedFolders": ["/somewhere/else"]}))
    (copilot / "settings.json").write_text(json.dumps({"model": "gpt-5.4", "includeCoAuthoredBy": False}))
    monkeypatch.setenv("HOME", str(home))
    for key in ("COPILOT_HOME", "COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "COPILOT_ALLOW_ALL",
                "FAKE_COPILOT_SCENARIO"):
        monkeypatch.delenv(key, raising=False)
    return home


@pytest.fixture
def fake_antigravity_home(short_tmp, monkeypatch):
    """A HOME whose ~/.gemini/antigravity-cli is signed in with Google (no API key)."""
    home = short_tmp / "home"
    home.mkdir(exist_ok=True)
    agy_dir = home / ".gemini" / "antigravity-cli"
    agy_dir.mkdir(parents=True, exist_ok=True)
    (agy_dir / "installation_id").write_text("00000000-0000-0000-0000-000000000001\n", encoding="utf-8")
    (agy_dir / "settings.json").write_text(json.dumps({"trustedWorkspaces": []}), encoding="utf-8")
    cfg_dir = home / ".gemini" / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "hooks.json").write_text("{}\n", encoding="utf-8")
    (cfg_dir / "mcp_config.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "VERTEX_API_KEY",
                "FAKE_ANTIGRAVITY_SCENARIO"):
        monkeypatch.delenv(key, raising=False)
    return home


@pytest.fixture
def env_clean(monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                "CLAUDE_CODE_ENTRYPOINT", "CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("FAKE_CLAUDE_SCENARIO", raising=False)
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_HOME", "FAKE_CODEX_SCENARIO"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _sandbox_tools_present(monkeypatch):
    """Every session here runs the fake ``claude``, which reads the settings
    file but sandboxes nothing — so the host's own check for bubblewrap and
    socat is answered "present" whatever the test machine has installed.
    ``test_session_sandbox.py`` sets the answer itself where the check is
    the point."""
    from automatos_cli_host import sandbox
    from automatos_cli_host.adapters import copilot_sandbox

    monkeypatch.setattr(sandbox, "missing_tools", lambda system=None, path=None: [])
    # GitHub Copilot's own sandbox prerequisites (PRD-253 S2.2), answered the same way.
    monkeypatch.setattr(copilot_sandbox, "missing", lambda system=None, path=None, tun=None: [])
