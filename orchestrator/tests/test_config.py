"""
Tests for orchestrator/config.py — PRD-138 US-001
==================================================

Verifies SEMANTIC_TOOL_ROUTING_TOP_K is exposed via the canonical Config
module, defaults to 15 when unset, and honours environment overrides; and that
HARNESS_SELF_MANAGEMENT_ENABLED defaults to False.

The config module reads env vars at class definition time, so each test
reloads it after manipulating os.environ.
"""
import importlib
import os
import sys
from pathlib import Path

import pytest

# Ensure orchestrator package is importable
_orchestrator_root = str(Path(__file__).resolve().parent.parent)
if _orchestrator_root not in sys.path:
    sys.path.insert(0, _orchestrator_root)


@pytest.fixture(autouse=True)
def _restore_config_module():
    """Contain the reload blast radius (PRD-142 W2-S/WS-F test isolation).

    ``_reload_config`` pops ``config`` from ``sys.modules`` and re-imports it,
    which rebinds the shared ``config.config`` singleton to a fresh instance
    built from the *current* env. ``monkeypatch`` restores the env but NOT the
    swapped module, so without this fixture every later test in the run that
    reads ``config`` via a live ``from config import config`` would see this
    reloaded instance — while its own import-time reference is stale. That
    object-identity split silently defeats ``monkeypatch.setattr(config, ...)``
    downstream (e.g. the HARNESS command handler read the flag as its env
    default regardless of the patch). Snapshot the module and put it back.
    """
    saved = sys.modules.get("config")
    try:
        yield
    finally:
        if saved is not None:
            sys.modules["config"] = saved
        else:
            sys.modules.pop("config", None)


def _reload_config(monkeypatch, env_value, name="SEMANTIC_TOOL_ROUTING_TOP_K"):
    """Set/clear the env var ``name`` and reload the config module."""
    if env_value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, env_value)

    # If already imported, drop it so the class-level os.getenv re-runs
    sys.modules.pop("config", None)
    import config  # noqa: WPS433 — intentional re-import after env change
    importlib.reload(config)
    return config


def test_semantic_tool_routing_top_k_default(monkeypatch):
    """When SEMANTIC_TOOL_ROUTING_TOP_K is unset, config exposes default 15."""
    config_module = _reload_config(monkeypatch, None)

    assert hasattr(config_module.config, "SEMANTIC_TOOL_ROUTING_TOP_K")
    assert config_module.config.SEMANTIC_TOOL_ROUTING_TOP_K == 15
    assert isinstance(config_module.config.SEMANTIC_TOOL_ROUTING_TOP_K, int)


def test_semantic_tool_routing_top_k_override(monkeypatch):
    """When SEMANTIC_TOOL_ROUTING_TOP_K=20 in env, config returns 20."""
    config_module = _reload_config(monkeypatch, "20")

    assert config_module.config.SEMANTIC_TOOL_ROUTING_TOP_K == 20
    assert isinstance(config_module.config.SEMANTIC_TOOL_ROUTING_TOP_K, int)


def test_harness_self_management_defaults_false(monkeypatch):
    """HARNESS_SELF_MANAGEMENT_ENABLED is off when unset (HIGH RISK). Moved here from
    test_harness_self_management.py, which PRD-263 US-048 deleted; US-054 redefined it
    as the installation's switch that allows HARNESS to raise approval grants."""
    config_module = _reload_config(monkeypatch, None, name="HARNESS_SELF_MANAGEMENT_ENABLED")

    assert config_module.config.HARNESS_SELF_MANAGEMENT_ENABLED is False


_BUCKET_ENV_VARS = (
    "AUTH_EDITION",
    "S3_DOCUMENTS_BUCKET",
    "MARKETPLACE_S3_BUCKET",
    "RECIPE_LOG_S3_BUCKET",
)


def _reload_config_env(monkeypatch, env: dict[str, str | None]):
    """Clear bucket/edition env vars, neutralize dotenv, apply ``env``, and reload config."""
    for name in _BUCKET_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    sys.modules.pop("config", None)
    import config  # noqa: WPS433 — intentional re-import after env change
    importlib.reload(config)
    return config


def test_enterprise_buckets_fall_back_to_s3_documents_bucket_when_unset(monkeypatch):
    """In enterprise edition, unset MARKETPLACE_S3_BUCKET and RECIPE_LOG_S3_BUCKET fall back to S3_DOCUMENTS_BUCKET."""
    cfg = _reload_config_env(
        monkeypatch,
        {"AUTH_EDITION": "enterprise", "S3_DOCUMENTS_BUCKET": "acme-enterprise-docs"},
    )
    assert cfg.config.S3_DOCUMENTS_BUCKET == "acme-enterprise-docs"
    assert cfg.config.MARKETPLACE_S3_BUCKET == "acme-enterprise-docs"
    assert cfg.config.RECIPE_LOG_S3_BUCKET == "acme-enterprise-docs"


def test_enterprise_buckets_fall_back_when_empty_or_blank(monkeypatch):
    """Empty/whitespace bucket env vars in enterprise edition behave as unset and fall back to S3_DOCUMENTS_BUCKET."""
    cfg = _reload_config_env(
        monkeypatch,
        {
            "AUTH_EDITION": "enterprise",
            "S3_DOCUMENTS_BUCKET": "acme-enterprise-docs",
            "MARKETPLACE_S3_BUCKET": "",
            "RECIPE_LOG_S3_BUCKET": "   ",
        },
    )
    assert cfg.config.MARKETPLACE_S3_BUCKET == "acme-enterprise-docs"
    assert cfg.config.RECIPE_LOG_S3_BUCKET == "acme-enterprise-docs"


def test_enterprise_buckets_keep_defaults_when_s3_documents_bucket_unset(monkeypatch):
    """In enterprise edition without S3_DOCUMENTS_BUCKET set, historical defaults remain intact."""
    cfg = _reload_config_env(monkeypatch, {"AUTH_EDITION": "enterprise"})
    assert cfg.config.MARKETPLACE_S3_BUCKET == "automatos-marketplace"
    assert cfg.config.RECIPE_LOG_S3_BUCKET == "automatos-ai"


def test_enterprise_explicit_bucket_overrides_take_precedence(monkeypatch):
    """Explicit MARKETPLACE_S3_BUCKET and RECIPE_LOG_S3_BUCKET win over S3_DOCUMENTS_BUCKET in enterprise."""
    cfg = _reload_config_env(
        monkeypatch,
        {
            "AUTH_EDITION": "enterprise",
            "S3_DOCUMENTS_BUCKET": "acme-enterprise-docs",
            "MARKETPLACE_S3_BUCKET": "acme-custom-marketplace",
            "RECIPE_LOG_S3_BUCKET": "acme-custom-recipes",
        },
    )
    assert cfg.config.MARKETPLACE_S3_BUCKET == "acme-custom-marketplace"
    assert cfg.config.RECIPE_LOG_S3_BUCKET == "acme-custom-recipes"


@pytest.mark.parametrize("edition", ["saas", "local"])
def test_non_enterprise_buckets_keep_existing_defaults(monkeypatch, edition):
    """SaaS and local editions keep their existing defaults even when S3_DOCUMENTS_BUCKET is set."""
    cfg = _reload_config_env(
        monkeypatch,
        {"AUTH_EDITION": edition, "S3_DOCUMENTS_BUCKET": "other-docs-bucket"},
    )
    assert cfg.config.MARKETPLACE_S3_BUCKET == "automatos-marketplace"
    assert cfg.config.RECIPE_LOG_S3_BUCKET == "automatos-ai"
