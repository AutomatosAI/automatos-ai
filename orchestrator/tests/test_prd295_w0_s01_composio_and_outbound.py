"""PRD-295 Wave 0 S0.1 — ``calls_composio`` gate + PRD-282 ``OUTBOUND_PRIVATE_ALLOW``."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from api import composio as composio_api  # noqa: E402
from api import composio_agent_features as composio_features_api  # noqa: E402
from config import config  # noqa: E402
from core import edition_start_up, editions  # noqa: E402
from core.composio import client as composio_client  # noqa: E402
from core.composio import gate as composio_gate  # noqa: E402
from core.composio.tool_executor import ComposioToolExecutor  # noqa: E402
from core.security import outbound_allow, web_access as wa  # noqa: E402
from modules.tools.composio_tool_router import ComposioToolRouter  # noqa: E402
from modules.tools.execution import exec_composio  # noqa: E402
from services import web_search  # noqa: E402
from services.composio_sync_scheduler import ComposioSyncScheduler  # noqa: E402

ORCH = Path(__file__).resolve().parents[1]


def test_config_surface_includes_s01_settings():
    surface = set(json.loads((ORCH / "reports" / "config-surface.json").read_text(encoding="utf-8"))["settings"])
    assert "ENTERPRISE_CALLS_COMPOSIO" in surface
    assert "OUTBOUND_PRIVATE_ALLOW" in surface


def test_calls_composio_edition_defaults_and_startup_validation(monkeypatch):
    assert editions.capabilities_for("local").calls_composio is True
    assert editions.capabilities_for("saas").calls_composio is True
    assert editions.capabilities_for("enterprise").calls_composio is False

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "false")
    assert editions.current().calls_composio is False
    assert composio_gate.composio_allowed() is False

    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "true")
    assert editions.current().calls_composio is True
    assert composio_gate.composio_allowed() is True

    # Malformed ENTERPRISE_CALLS_COMPOSIO fails startup in enterprise.
    with pytest.raises(edition_start_up.EditionNotReady, match="ENTERPRISE_CALLS_COMPOSIO"):
        edition_start_up.check_hosted_service_settings(
            editions.capabilities_for("enterprise"),
            {"ENTERPRISE_CALLS_COMPOSIO": "maybe"},
        )


@pytest.mark.asyncio
async def test_calls_composio_off_blocks_routes_executor_router_and_scheduler(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "false")

    # 1. Routes refused at router dependency with 403 (both routers).
    app = FastAPI()
    app.include_router(composio_api.router)
    app.include_router(composio_features_api.router)
    resp = TestClient(app).get("/api/composio/apps")
    assert resp.status_code == 403
    assert "calls_composio" in resp.json()["detail"]
    resp_feat = TestClient(app).get("/api/composio/agents/1/apps/github/features")
    assert resp_feat.status_code == 403
    assert "calls_composio" in resp_feat.json()["detail"]

    # 1b. Central degrade seam (composio_available + get_composio_client + web_search fallback).
    composio_client.reset_composio_availability()
    monkeypatch.setattr(config, "COMPOSIO_API_KEY", "test-key")
    assert composio_client.composio_available() is False
    assert "calls_composio" in (composio_client.composio_unavailable_reason() or "")
    with pytest.raises(RuntimeError, match="calls_composio"):
        composio_client.get_composio_client()
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    monkeypatch.setattr(config, "SEARXNG_URL", "http://searxng:8080")
    assert web_search.resolve_backend() == "searxng"

    # 2. Execution layer refused.
    assert exec_composio.get_composio_executor(db=None) is None
    ex = ComposioToolExecutor(db=None)
    out = await ex.execute("GITHUB_LIST_REPOS", {}, agent_id=1, workspace_id=uuid.uuid4())
    assert out["success"] is False and "calls_composio" in out["error"]

    # 3. Tool router refused.
    router = ComposioToolRouter(db_session=None, workspace_id=uuid.uuid4(), assigned_apps=["github"])
    assert router._get_or_create_session() is None

    # 4. Sync scheduler skips registration and run cleanly without calling jobs.
    scheduled = []
    monkeypatch.setattr("core.jobs.schedules.schedule", lambda *a, **k: scheduled.append(a))
    sched = ComposioSyncScheduler()
    await sched.start(scheduler=SimpleNamespace())
    assert scheduled == []
    await sched._run_sync()  # no-op, does not raise or touch sync_all_composio_actions


def test_resolve_outbound_requires_valid_purpose(monkeypatch):
    monkeypatch.setattr(config, "WEB_ACCESS", True)
    with pytest.raises(TypeError):
        wa.resolve_outbound("https://example.com")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="unknown outbound purpose"):
        wa.resolve_outbound("https://example.com", purpose="bogus")


def test_outbound_private_allow_enforcement_and_isolation(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "WEB_ACCESS", True)
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", ())
    monkeypatch.setattr(
        config,
        "OUTBOUND_PRIVATE_ALLOW",
        "partner=ghes.corp.internal:443,mcp=mcp.corp.internal:8443,model=vllm.corp.internal:8000,git_proxy=gitproxy.internal:8443",
    )

    dns_map = {
        "ghes.corp.internal": ["10.20.30.40"],
        "mcp.corp.internal": ["172.16.5.9"],
        "vllm.corp.internal": ["192.168.10.2"],
        "gitproxy.internal": ["fd12:3456:789a::1"],
        "mixed.corp.internal": ["10.20.30.40", "169.254.169.254"],
        "loop.corp.internal": ["10.20.30.40", "127.0.0.1"],
        "imds6.corp.internal": ["fd00:ec2::254"],
    }
    monkeypatch.setattr(
        wa,
        "_getaddrinfo",
        lambda host, port, proto=None: [(2, 1, 6, "", (ip, port)) for ip in dns_map[host]],
    )

    # Exact purpose + host + port succeeds and pins checked IP.
    ok_partner = wa.resolve_outbound("https://ghes.corp.internal/api/v3", purpose="partner", enforce_switch=False)
    assert ok_partner.ok and ok_partner.ip == "10.20.30.40" and ok_partner.port == 443
    assert wa.resolve_outbound("https://mcp.corp.internal:8443/mcp", purpose="mcp", enforce_switch=False).ok
    assert wa.resolve_outbound("http://vllm.corp.internal:8000/v1", purpose="model", enforce_switch=False).ok
    assert wa.resolve_outbound("https://gitproxy.internal:8443/git", purpose="git_proxy", enforce_switch=False).ok

    # Wrong port or wrong purpose (especially fetch / callback) is refused!
    assert not wa.resolve_outbound("https://ghes.corp.internal:8443/api", purpose="partner", enforce_switch=False).ok
    assert not wa.resolve_outbound("https://ghes.corp.internal/api", purpose="fetch", enforce_switch=False).ok
    assert not wa.resolve_outbound("https://ghes.corp.internal/api", purpose="callback", enforce_switch=False).ok
    assert not wa.resolve_outbound("https://ghes.corp.internal/api", purpose="mcp", enforce_switch=False).ok

    # Mixed DNS answers containing IMDS/loopback, AWS IPv6 IMDS, or public+private are refused.
    dns_map["mixed-pub.corp.internal"] = ["93.184.216.34", "10.20.30.40"]
    dns_map["fd12::1"] = ["fd12::1"]
    monkeypatch.setattr(
        config,
        "OUTBOUND_PRIVATE_ALLOW",
        "partner=mixed.corp.internal:443,partner=loop.corp.internal:443,"
        "partner=imds6.corp.internal:443,partner=mixed-pub.corp.internal:443,"
        "git_proxy=[FD12:0000::1]:8443",
    )
    assert not wa.resolve_outbound("https://mixed.corp.internal/", purpose="partner", enforce_switch=False).ok
    assert not wa.resolve_outbound("https://loop.corp.internal/", purpose="partner", enforce_switch=False).ok
    assert not wa.resolve_outbound("https://imds6.corp.internal/", purpose="partner", enforce_switch=False).ok
    mixed_pub = wa.resolve_outbound("https://mixed-pub.corp.internal/", purpose="partner", enforce_switch=False)
    assert not mixed_pub.ok and "mixed public and private" in mixed_pub.reason
    # Non-canonical IPv6 literal matches canonical URL host.
    v6_ok = wa.resolve_outbound("https://[fd12::1]:8443/git", purpose="git_proxy", enforce_switch=False)
    assert v6_ok.ok and v6_ok.ip == "fd12::1"


@pytest.mark.parametrize(
    "raw,allow_private,expected",
    [
        ("partner=*.corp.internal:443", True, "wildcard"),
        ("partner=10.0.0.0/8:443", True, "CIDR"),
        ("partner=ghes.corp.internal", True, "exact host and :port"),
        ("fetch=ghes.corp.internal:443", True, "disallowed purpose"),
        ("callback=ghes.corp.internal:443", True, "disallowed purpose"),
        ("partner=127.0.0.1:443", True, "non-allowable"),
        ("partner=169.254.169.254:80", True, "non-allowable"),
        ("partner=[fd00:ec2::254]:443", True, "non-allowable"),
        ("partner=localhost:443", True, "loopback or metadata"),
        ("partner=sub.localhost:443", True, "loopback or metadata"),
        ("partner=metadata.google.internal:80", True, "loopback or metadata"),
        ("partner=ghes.corp.internal:443", False, "hosted edition"),
    ],
)
def test_outbound_private_allow_startup_refusals(raw, allow_private, expected):
    with pytest.raises(RuntimeError, match=expected):
        outbound_allow.validate_outbound_private_allow(raw, allow_private=allow_private)


def test_config_validate_auth_edition_checks_outbound_private_allow(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", str(uuid.uuid4()))
    monkeypatch.setattr(config, "OUTBOUND_PRIVATE_ALLOW", "fetch=10.0.0.1:443")
    with pytest.raises(RuntimeError, match="disallowed purpose"):
        config.validate_auth_edition()
