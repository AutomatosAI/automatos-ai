"""Issue #1659: guard ``LOG_LEVEL=DEBUG`` per edition across API, worker, and Helm chart.

* ``local`` allows ``DEBUG`` without an opt-in.
* ``enterprise`` and ``saas`` (and unset/non-local editions on the worker outside local dev)
  clamp ``DEBUG`` to ``INFO`` with one warning naming ``LOG_LEVEL`` and ``ALLOW_DEBUG_LOGS``,
  unless ``ALLOW_DEBUG_LOGS`` is truthy.
* ``INFO``, ``WARNING``, ``ERROR``, and ``CRITICAL`` are unaffected in every edition.
* API and worker ``log_settings.py`` remain byte-identical.
* ``LogLevelSync`` and ``apply_log_level`` enforce the same guard for runtime System Settings.
* ``server_log_config.LevelFilter`` enforces the same guard in uvicorn's supervising process.
* Helm render fails on ``enterprise`` with ``LOG_LEVEL=DEBUG`` unless ``ALLOW_DEBUG_LOGS`` is truthy.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from core.monitoring import automatos_logging, log_level_sync, log_settings, server_log_config
from core.monitoring.log_level_sync import LogLevelSync
from core.monitoring.server_log_lines import SERVER_LOGGERS

ROOT = Path(__file__).resolve().parents[2]
ORCH = ROOT / "orchestrator"
WORKER_DIR = ROOT / "services" / "workspace-worker"
CHART = ROOT / "charts" / "automatos"
HELM = shutil.which("helm") or "/opt/homebrew/bin/helm"

ENTERPRISE_HELM_ARGS = (
    "--set", "existingSecret=automatos-secrets",
    "--set", "edition.authEdition=enterprise",
    "--set", "edition.enterprise.publicUrl=https://automatos.example.com",
    "--set", "edition.enterprise.clientIpHeader=X-Real-IP",
    "--set", "edition.enterprise.oidc.issuer=https://id.example.com/realms/automatos",
    "--set", "edition.enterprise.oidc.clientId=automatos",
    "--set", "database.sslmode=verify-full",
    "--set", "database.caConfigMap=database-ca",
)


def _clean_env(**overrides: str) -> dict[str, str]:
    drop = {
        "LOG_FORMAT", "LOG_LEVEL", "ALLOW_DEBUG_LOGS",
        "AUTH_EDITION", "ENVIRONMENT", "RAILWAY_ENVIRONMENT",
    }
    return {**{k: v for k, v in os.environ.items() if k not in drop}, **overrides}


def _api_boot(**settings: str) -> subprocess.CompletedProcess:
    script = (
        "import logging\n"
        "from core.monitoring.automatos_logging import setup_logging\n"
        "root = setup_logging(service='test-1659-api', enable_relay=False)\n"
        "print(logging.getLevelName(root.level))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=ORCH,
        env=_clean_env(**settings),
        capture_output=True,
        text=True,
        timeout=120,
    )


def _worker_boot(**settings: str) -> subprocess.CompletedProcess:
    script = (
        "import logging\n"
        "from automatos_logging import setup_logging\n"
        "root = setup_logging(service='test-1659-worker', enable_relay=False)\n"
        "print(logging.getLevelName(root.level))\n"
    )
    return subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        cwd=WORKER_DIR,
        env=_clean_env(**settings),
        capture_output=True,
        text=True,
        timeout=120,
    )


# ── pure helper + parity ─────────────────────────────────────────────────────

def test_api_and_worker_log_settings_are_byte_identical():
    assert (ORCH / "core" / "monitoring" / "log_settings.py").read_bytes() == (
        WORKER_DIR / "log_settings.py"
    ).read_bytes()


def test_allow_debug_logs_is_in_config_and_surface():
    from config import config

    surface = json.loads((ORCH / "reports" / "config-surface.json").read_text(encoding="utf-8"))
    assert "ALLOW_DEBUG_LOGS" in surface["settings"]
    assert isinstance(config.ALLOW_DEBUG_LOGS, bool)


@pytest.mark.parametrize(("edition", "allow", "expected"), [
    (None, False, False),
    ("local", False, True),
    (" LOCAL ", False, True),
    ("enterprise", False, False),
    ("saas", False, False),
    ("", False, False),
    (None, True, True),
    ("enterprise", True, True),
    ("saas", True, True),
    ("", True, True),
])
def test_debug_allowed_matrix(edition, allow, expected):
    assert log_settings.debug_allowed(edition, allow) is expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("1", True), ("true", True), (" YES ", True), ("On", True),
    (None, False), ("", False), ("false", False), ("0", False), ("maybe", False),
])
def test_is_truthy(raw, expected):
    assert log_settings.is_truthy(raw) is expected


@pytest.mark.parametrize("edition", ["enterprise", "saas", ""])
def test_effective_log_level_clamps_debug_with_warning(edition):
    level, warning = log_settings.effective_log_level(" debug ", edition=edition, allow_debug=False)
    assert level == logging.INFO
    assert warning == log_settings.DEBUG_REFUSED
    assert "LOG_LEVEL" in warning and "ALLOW_DEBUG_LOGS" in warning
    assert " debug " not in warning


@pytest.mark.parametrize("raw", ["INFO", "WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"])
@pytest.mark.parametrize("edition", ["local", "enterprise", "saas"])
def test_non_debug_levels_unaffected(raw, edition):
    level, warning = log_settings.effective_log_level(raw, edition=edition, allow_debug=False)
    assert level == log_settings.log_level(raw)
    assert warning is None


# ── API startup + parent process ─────────────────────────────────────────────

def test_api_local_allows_debug():
    done = _api_boot(AUTH_EDITION="local", LOG_LEVEL="DEBUG")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "DEBUG"
    assert log_settings.DEBUG_REFUSED not in done.stderr


@pytest.mark.parametrize("edition", ["enterprise", "saas"])
def test_api_clamps_debug_without_opt_in(edition):
    done = _api_boot(AUTH_EDITION=edition, LOG_LEVEL="DEBUG")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "INFO"
    warnings = [line for line in done.stderr.splitlines() if log_settings.DEBUG_REFUSED in line]
    assert len(warnings) == 1 and "WARNING" in warnings[0], done.stderr


@pytest.mark.parametrize("edition", ["enterprise", "saas"])
@pytest.mark.parametrize("allow", ["true", "1", "yes", "on", " TRUE "])
def test_api_allows_debug_with_opt_in(edition, allow):
    done = _api_boot(AUTH_EDITION=edition, LOG_LEVEL="DEBUG", ALLOW_DEBUG_LOGS=allow)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "DEBUG"
    assert log_settings.DEBUG_REFUSED not in done.stderr


@pytest.mark.parametrize("edition", ["enterprise", "saas"])
@pytest.mark.parametrize("allow, expected", [("false", logging.INFO), ("true", logging.DEBUG)])
def test_server_log_config_level_filter_guards_debug(monkeypatch, edition, allow, expected):
    monkeypatch.setenv("AUTH_EDITION", edition)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("ALLOW_DEBUG_LOGS", allow)
    assert server_log_config.LevelFilter().level == expected


# ── worker startup ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("env", [
    {"AUTH_EDITION": "local", "LOG_LEVEL": "DEBUG"},
    {"ENVIRONMENT": "development", "LOG_LEVEL": "DEBUG"},
])
def test_worker_local_or_dev_allows_debug(env):
    done = _worker_boot(**env)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "DEBUG"
    assert log_settings.DEBUG_REFUSED not in done.stderr


@pytest.mark.parametrize("env", [
    {"AUTH_EDITION": "enterprise", "LOG_LEVEL": "DEBUG"},
    {"AUTH_EDITION": "saas", "LOG_LEVEL": "DEBUG"},
    {"LOG_LEVEL": "DEBUG"},
    {"RAILWAY_ENVIRONMENT": "production", "LOG_LEVEL": "DEBUG"},
    {"ENVIRONMENT": "production", "LOG_LEVEL": "DEBUG"},
    {"AUTH_EDITION": "local", "RAILWAY_ENVIRONMENT": "production", "LOG_LEVEL": "DEBUG"},
    {"AUTH_EDITION": "local", "ENVIRONMENT": "production", "LOG_LEVEL": "DEBUG"},
    {"AUTH_EDITION": "local", "ENVIRONMENT": "preprod", "LOG_LEVEL": "DEBUG"},
])
def test_worker_clamps_debug_without_opt_in(env):
    done = _worker_boot(**env)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "INFO"
    warnings = [line for line in done.stderr.splitlines() if log_settings.DEBUG_REFUSED in line]
    assert len(warnings) == 1 and "WARNING" in warnings[0], done.stderr


@pytest.mark.parametrize("edition", ["enterprise", "saas"])
def test_worker_allows_debug_with_opt_in(edition):
    done = _worker_boot(AUTH_EDITION=edition, LOG_LEVEL="DEBUG", ALLOW_DEBUG_LOGS="true")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "DEBUG"
    assert log_settings.DEBUG_REFUSED not in done.stderr


# ── runtime System Settings sync ─────────────────────────────────────────────

@pytest.fixture
def isolated_root():
    root = logging.getLogger()
    saved_level = root.level
    saved_server = {name: logging.getLogger(name).level for name in SERVER_LOGGERS}
    handler = automatos_logging._own(logging.StreamHandler())
    handler.setLevel(logging.WARNING)
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    yield root, handler
    root.removeHandler(handler)
    root.setLevel(saved_level)
    for name, level in saved_server.items():
        logging.getLogger(name).setLevel(level)


@pytest.mark.parametrize("edition", ["enterprise", "saas"])
def test_apply_log_level_clamps_debug(monkeypatch, caplog, isolated_root, edition):
    root, handler = isolated_root
    monkeypatch.setattr(automatos_logging.config, "AUTH_EDITION", edition)
    monkeypatch.setattr(automatos_logging.config, "ALLOW_DEBUG_LOGS", False)
    with caplog.at_level(logging.WARNING, logger=automatos_logging.__name__):
        assert automatos_logging.apply_log_level("DEBUG") is True
    assert root.level == logging.INFO
    assert handler.level == logging.INFO
    assert [logging.getLogger(name).level for name in SERVER_LOGGERS] == [logging.INFO] * len(SERVER_LOGGERS)
    assert any(log_settings.DEBUG_REFUSED in r.message for r in caplog.records)


@pytest.mark.parametrize("edition", ["enterprise", "saas"])
def test_log_level_sync_clamps_debug_once_without_double_warning(monkeypatch, caplog, isolated_root, edition):
    root, handler = isolated_root
    monkeypatch.setattr(log_level_sync.config, "AUTH_EDITION", edition)
    monkeypatch.setattr(log_level_sync.config, "ALLOW_DEBUG_LOGS", False)
    applied: list[str] = []
    sync = LogLevelSync(read=lambda: "debug", apply=lambda lvl: applied.append(lvl) or True)
    with caplog.at_level(logging.WARNING, logger=log_level_sync.__name__):
        sync.tick()
        sync.tick()
    assert applied == ["INFO"]
    refusals = [r for r in caplog.records if log_settings.DEBUG_REFUSED in r.message]
    assert len(refusals) == 1


@pytest.mark.parametrize("edition", ["enterprise", "saas"])
def test_log_level_sync_with_real_apply_warns_only_once(monkeypatch, caplog, isolated_root, edition):
    root, handler = isolated_root
    monkeypatch.setattr(log_level_sync.config, "AUTH_EDITION", edition)
    monkeypatch.setattr(log_level_sync.config, "ALLOW_DEBUG_LOGS", False)
    sync = LogLevelSync(read=lambda: "DEBUG")
    with caplog.at_level(logging.WARNING):
        sync.tick()
        assert root.level == logging.INFO
        assert handler.level == logging.INFO
    refusals = [r for r in caplog.records if log_settings.DEBUG_REFUSED in r.message]
    assert len(refusals) == 1


# ── Helm render ──────────────────────────────────────────────────────────────

@pytest.mark.skipif(not Path(HELM).exists(), reason="helm binary not installed")
def test_helm_fails_enterprise_debug_without_allow_flag():
    done = subprocess.run(
        [HELM, "template", "demo", str(CHART), *ENTERPRISE_HELM_ARGS, "--set", "config.LOG_LEVEL=DEBUG"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode != 0
    assert "config.LOG_LEVEL" in done.stderr
    assert "config.ALLOW_DEBUG_LOGS" in done.stderr


@pytest.mark.skipif(not Path(HELM).exists(), reason="helm binary not installed")
@pytest.mark.parametrize("allow", ["true", "1", "yes", "on"])
def test_helm_renders_enterprise_debug_with_allow_flag(allow):
    done = subprocess.run(
        [
            HELM, "template", "demo", str(CHART), *ENTERPRISE_HELM_ARGS,
            "--set", "config.LOG_LEVEL=DEBUG",
            "--set-string", f"config.ALLOW_DEBUG_LOGS={allow}",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
