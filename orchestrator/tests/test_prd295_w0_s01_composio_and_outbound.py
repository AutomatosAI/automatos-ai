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
from config import config  # noqa: E402
from core import edition_start_up, editions  # noqa: E402
from core.composio import gate as composio_gate  # noqa: E402
from core.composio.tool_executor import ComposioToolExecutor  # noqa: E402
from core.security import outbound_allow, web_access as wa  # noqa: E402
from modules.tools.composio_tool_router import ComposioToolRouter  # noqa: E402
from modules.tools.execution import exec_composio  # noqa: E402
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

    # Workspace-level opt-out still disables Composio when edition allows it.
    ws_off = SimpleNamespace(settings={"composio_enabled": False})
    ws_on = SimpleNamespace(settings={"composio_enabled": True})
    assert composio_gate.composio_allowed(ws_off) is False
    assert composio_gate.composio_allowed(ws_on) is True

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

    # 1. Routes refused at router dependency with 403.
    app = FastAPI()
    app.include_router(composio_api.router)
    resp = TestClient(app).get("/api/composio/apps")
    assert resp.status_code == 403
    assert "calls_composio" in resp.json()["detail"]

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

    # Mixed DNS answers containing IMDS/loopback or AWS IPv6 IMDS are unconditionally refused.
    monkeypatch.setattr(
        config,
        "OUTBOUND_PRIVATE_ALLOW",
        "partner=mixed.corp.internal:443,partner=loop.corp.internal:443,partner=imds6.corp.internal:443",
    )
    assert not wa.resolve_outbound("https://mixed.corp.internal/", purpose="partner", enforce_switch=False).ok
    assert not wa.resolve_outbound("https://loop.corp.internal/", purpose="partner", enforce_switch=False).ok
    assert not wa.resolve_outbound("https://imds6.corp.internal/", purpose="partner", enforce_switch=False).ok


@pytest.mark.parametrize(
    "raw,edition,expected",
    [
        ("partner=*.corp.internal:443", "enterprise", "wildcard"),
        ("partner=10.0.0.0/8:443", "enterprise", "CIDR"),
        ("partner=ghes.corp.internal", "enterprise", "exact host and :port"),
        ("fetch=ghes.corp.internal:443", "enterprise", "disallowed purpose"),
        ("callback=ghes.corp.internal:443", "enterprise", "disallowed purpose"),
        ("partner=127.0.0.1:443", "enterprise", "non-allowable"),
        ("partner=169.254.169.254:80", "enterprise", "non-allowable"),
        ("partner=[fd00:ec2::254]:443", "enterprise", "non-allowable"),
        ("partner=ghes.corp.internal:443", "saas", "AUTH_EDITION=saas"),
    ],
)
def test_outbound_private_allow_startup_refusals(raw, edition, expected):
    with pytest.raises(RuntimeError, match=expected):
        outbound_allow.validate_outbound_private_allow(raw, edition_name=edition)
