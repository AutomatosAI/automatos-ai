"""IDEA-070 Wave 2 — OKF v0.3, Channels-as-Connections capability routing, and unified policy facade tests."""
from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event

from api import connections_registry as conn_api
from api import notifications as notifications_api
from channels.capabilities import (
    CHANNEL_CAPABILITIES,
    get_channel_capability,
    has_default_target,
    is_valid_discord_channel_id,
    is_valid_e164,
    notification_platforms,
)
from channels.drivers import SendResult, list_platforms
from channels.drivers.discord import DiscordDriver
from channels.drivers.whatsapp import WhatsAppDriver
from channels.facts import _notifying_platforms
from core.composio.agent_apps import (
    agents_using_apps,
    app_access_mode,
    inherits_workspace_apps,
    may_use_app,
)
from core.composio.scope_tiers import ERROR_READ_ONLY_WRITE_BLOCKED, ERROR_WRITE_NOT_INHERITABLE
from core.composio.tool_executor import ComposioToolExecutor
from core.composio.workspace_action_switches import ACTION_DISABLED_ERROR_TYPE
from core.connections import okf as okf_mod
from core.connections.okf import (
    MAX_FILE_BYTES,
    MAX_FRONTMATTER_BYTES,
    TRUST_DOWNGRADED_POST_EDIT,
    TRUST_UNVERIFIED,
    TRUST_VERIFIED,
    detect_okf_bundle,
    parse_okf_bundle,
    parse_okf_frontmatter,
    project_okf_data_source,
    resolve_bundle_path,
)
from core.connections.policy import (
    GRANT_ALL_APPS,
    GRANT_EXPLICIT,
    GRANT_MODULE,
    GRANT_WORKSPACE_AUTO,
    can_agent_use_connection,
    list_connection_agents,
    list_effective_agent_connections,
)
from core.models import Agent, Workspace
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import AgentAppAssignment, ComposioActionCache, ComposioAppCache
from core.models.dashboards import TelemetryDatasource
from core.models.tool_assignments import WorkspaceToolConfig
from core.services.notification_catalogue import DESTINATIONS, OUTSIDE_DESTINATIONS
from core.services.notification_dispatcher import EXTERNAL_DESTINATIONS


def _valid_v1_pack(name: str = "billing", title: str = "Billing Pack") -> dict:
    return {
        "schema": "automatos-partner-pack/v1",
        "name": name,
        "title": title,
        "version": "1.0.0",
        "tools": [
            {
                "name": "invoices",
                "description": "List invoices",
                "operations": [
                    {"name": "list", "description": "List", "path": "/invoices", "response": {"keep": ["id"]}}
                ],
            }
        ],
    }


@pytest.fixture()
def isolated_db():
    from core.database.database import SessionLocal, engine

    conn = engine.connect()
    txn = conn.begin()
    db = SessionLocal(bind=conn, join_transaction_mode="create_savepoint")
    try:
        yield db
    finally:
        db.close()
        txn.rollback()
        conn.close()


def _make_workspace(db) -> uuid.UUID:
    ws_id = uuid.uuid4()
    db.add(Workspace(id=ws_id, name=f"w2-{ws_id.hex[:6]}", slug=f"w2-{ws_id.hex[:6]}"))
    db.flush()
    return ws_id


def _make_agent(
    db,
    ws_id: uuid.UUID,
    name: str,
    *,
    configuration=None,
    status: str = "active",
    agent_type: str = "custom",
    is_system_agent: bool = False,
) -> Agent:
    agent = Agent(
        name=name,
        agent_type=agent_type,
        status=status,
        workspace_id=ws_id,
        configuration=configuration or {},
        is_system_agent=is_system_agent,
    )
    db.add(agent)
    db.flush()
    return agent


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. OKF v0.3 Detector, Parser & Data-Source Projection
# ---------------------------------------------------------------------------


def test_okf_positive_bundle_aux_skip_vendor_keys_and_projection(tmp_path: Path):
    _write(
        tmp_path / "index.md",
        "---\nokf_version: 0.3\ntitle: Finance Knowledge\nx-owner: revops\n---\n# Index\n",
    )
    _write(tmp_path / "log.md", "# Changelog\n- Initial\n")
    _write(tmp_path / "README.md", "---\ntype: Ignored\n---\nReadme\n")
    _write(tmp_path / "AGENTS.md", "---\ntype: Ignored\n---\nAgents\n")
    _write(tmp_path / "docs" / "SKILL.md", "---\ntype: Ignored\n---\nSkill\n")
    _write(
        tmp_path / "metrics" / "arr.md",
        "---\n"
        "type: Metric\n"
        "title: ARR\n"
        "country: NO\n"
        "mode: on\n"
        "fallback: off\n"
        "answer: yes\n"
        "active: true\n"
        "archived: false\n"
        "x-team: finance\n"
        "generated:\n  at: 2026-01-10T08:00:00Z\n"
        "verified:\n  at: 2026-01-10T09:00:00+00:00\n"
        "---\n"
        "Annual recurring revenue.\n",
    )
    _write(
        tmp_path / "policies" / "refunds.md",
        "---\n"
        "type: Policy\n"
        "title: Refunds\n"
        "deprecated: true\n"
        "superseded_by: metrics/arr.md\n"
        "generated:\n  at: 2026-01-12T10:00:00\n"
        "verified:\n  at: 2026-01-11T10:00:00Z\n"
        "---\n"
        "Old refund policy.\n",
    )
    _write(
        tmp_path / "runbooks" / "pager.md",
        "---\ntype: Runbook\ntitle: Pager\n---\nNo verification yet.\n",
    )
    _write(
        tmp_path / "runbooks" / "broken.md",
        "---\ntype: [unclosed\n---\nBroken YAML.\n",
    )

    bundle = parse_okf_bundle(tmp_path)
    assert bundle is not None
    assert detect_okf_bundle(tmp_path) is not None
    assert bundle.okf_version == "0.3"
    assert bundle.log_present is True
    assert len(bundle.concepts) == 3
    assert any("malformed_yaml:runbooks/broken.md" in w for w in bundle.warnings)

    by_path = {c.rel_path: c for c in bundle.concepts}
    assert set(by_path) == {"metrics/arr.md", "policies/refunds.md", "runbooks/pager.md"}

    arr = by_path["metrics/arr.md"]
    assert arr.concept_type == "Metric"
    assert arr.trust_tier == TRUST_VERIFIED
    assert arr.frontmatter["country"] == "NO"
    assert arr.frontmatter["mode"] == "on"
    assert arr.frontmatter["fallback"] == "off"
    assert arr.frontmatter["answer"] == "yes"
    assert arr.frontmatter["active"] is True
    assert arr.frontmatter["archived"] is False
    assert arr.vendor_extensions == {"x-team": "finance"}

    refunds = by_path["policies/refunds.md"]
    assert refunds.deprecated is True
    assert refunds.trust_tier == TRUST_DOWNGRADED_POST_EDIT
    assert refunds.superseded_by_valid is True
    assert refunds.superseded_by_resolved == "metrics/arr.md"

    pager = by_path["runbooks/pager.md"]
    assert pager.trust_tier == TRUST_UNVERIFIED

    # Standard PyYAML SafeLoader must remain unmutated
    assert yaml.safe_load("country: NO")["country"] is False

    projected = project_okf_data_source(bundle)
    assert projected == {
        "connection_label": "GitHub · OKF v0.3",
        "okf_version": "0.3",
        "concept_count": 3,
        "verified_count": 1,
        "downgraded_count": 1,
        "unverified_count": 1,
        "deprecated_count": 1,
        "log_present": True,
        "types": {"Metric": 1, "Policy": 1, "Runbook": 1},
    }


def test_okf_negative_plain_repo_and_traversal_jail(tmp_path: Path):
    plain = tmp_path / "plain"
    _write(plain / "README.md", "# Plain repo\n")
    assert parse_okf_bundle(plain) is None

    outside = tmp_path / "secret.md"
    _write(outside, "---\ntype: Secret\n---\nOutside bundle\n")

    bundle_dir = tmp_path / "bundle"
    _write(bundle_dir / "index.md", "---\nokf_version: '0.3'\n---\n")
    _write(bundle_dir / "good.md", "---\ntype: Metric\n---\nOk\n")
    os.symlink(outside, bundle_dir / "evil_link.md")

    _write(bundle_dir / "trav_dotdot.md", "---\ntype: Policy\ndeprecated: true\nsuperseded_by: ../secret.md\n---\n")
    _write(bundle_dir / "trav_abs.md", "---\ntype: Policy\ndeprecated: true\nsuperseded_by: /../../etc/passwd\n---\n")
    _write(bundle_dir / "trav_sym.md", "---\ntype: Policy\ndeprecated: true\nsuperseded_by: evil_link.md\n---\n")

    assert resolve_bundle_path(bundle_dir, "../secret.md") is None
    assert resolve_bundle_path(bundle_dir, "/../../etc/passwd") is None
    assert resolve_bundle_path(bundle_dir, "good.md\x00.txt") is None
    assert resolve_bundle_path(bundle_dir, "evil_link.md") is None
    assert resolve_bundle_path(bundle_dir, "good.md") == (bundle_dir / "good.md").resolve()

    bundle = parse_okf_bundle(bundle_dir)
    assert bundle is not None
    by_path = {c.rel_path: c for c in bundle.concepts}
    assert "evil_link.md" not in by_path
    assert any("escaped_symlink:evil_link.md" in w for w in bundle.warnings)
    for bad in ("trav_dotdot.md", "trav_abs.md", "trav_sym.md"):
        assert by_path[bad].superseded_by_valid is False
        assert by_path[bad].superseded_by_resolved is None


def test_okf_frontmatter_yaml12_and_dos_guards(tmp_path: Path, monkeypatch):
    fm, had = parse_okf_frontmatter(
        "---\nno_flag: no\nNO_UPPER: NO\nyes_flag: yes\non_flag: on\noff_flag: off\nreal_true: true\nreal_false: false\n---\nbody"
    )
    assert had is True
    assert fm == {
        "no_flag": "no",
        "NO_UPPER": "NO",
        "yes_flag": "yes",
        "on_flag": "on",
        "off_flag": "off",
        "real_true": True,
        "real_false": False,
    }

    # YAML anchors/aliases (billion-laughs) rejected cleanly
    bomb = "---\na: &a ['lol', 'lol']\nb: &b [*a, *a]\nc: [*b, *b]\n---\nbody"
    fm_bomb, had_bomb = parse_okf_frontmatter(bomb)
    assert fm_bomb is None and had_bomb is True

    # Oversized frontmatter rejected cleanly
    big_fm = "---\ntitle: " + ("x" * (MAX_FRONTMATTER_BYTES + 100)) + "\n---\nbody"
    fm_big, had_big = parse_okf_frontmatter(big_fm)
    assert fm_big is None and had_big is True

    # Oversized markdown file skipped with warning
    bundle_dir = tmp_path / "dos_bundle"
    _write(bundle_dir / "index.md", "---\nokf_version: 0.3\n---\n")
    _write(bundle_dir / "huge.md", "---\ntype: Metric\n---\n" + ("a" * (MAX_FILE_BYTES + 10)))
    _write(bundle_dir / "ok.md", "---\ntype: Metric\n---\nsmall\n")
    parsed = parse_okf_bundle(bundle_dir)
    assert parsed is not None
    assert [c.rel_path for c in parsed.concepts] == ["ok.md"]
    assert any("file_too_large:huge.md" in w for w in parsed.warnings)

    # Bundle file count cap
    monkeypatch.setattr(okf_mod, "MAX_BUNDLE_FILES", 2)
    cap_dir = tmp_path / "cap_bundle"
    _write(cap_dir / "index.md", "---\nokf_version: 0.3\n---\n")
    _write(cap_dir / "a.md", "---\ntype: Metric\n---\n")
    _write(cap_dir / "b.md", "---\ntype: Metric\n---\n")
    _write(cap_dir / "c.md", "---\ntype: Metric\n---\n")
    capped = parse_okf_bundle(cap_dir)
    assert capped is not None
    assert len(capped.concepts) <= 2
    assert "max_bundle_files_exceeded" in capped.warnings

    # Bundle directory depth cap
    monkeypatch.setattr(okf_mod, "MAX_BUNDLE_FILES", 100)
    monkeypatch.setattr(okf_mod, "MAX_BUNDLE_DEPTH", 2)
    depth_dir = tmp_path / "depth_bundle"
    _write(depth_dir / "index.md", "---\nokf_version: 0.3\n---\n")
    _write(depth_dir / "d1" / "d2" / "d3" / "deep.md", "---\ntype: Metric\n---\n")
    depth_parsed = parse_okf_bundle(depth_dir)
    assert depth_parsed is not None
    assert depth_parsed.concepts == ()
    assert any(w.startswith("max_depth_exceeded:") for w in depth_parsed.warnings)


# ---------------------------------------------------------------------------
# 2. Channels-as-Connections & Capability-Driven Notification Routing
# ---------------------------------------------------------------------------


def test_channel_capabilities_single_source_of_truth_all_five_drivers():
    expected = frozenset({"telegram", "slack", "discord", "whatsapp", "webhook"})
    assert notification_platforms() == expected
    assert frozenset(list_platforms()) == expected
    assert EXTERNAL_DESTINATIONS == expected
    assert OUTSIDE_DESTINATIONS == expected
    assert _notifying_platforms() == expected
    assert expected <= notifications_api._VALID_DESTINATIONS
    assert {d.value for d in DESTINATIONS if d.outside} == expected
    for plat in expected:
        cap = get_channel_capability(plat)
        assert cap is not None
        assert cap.domain_category == "email_and_messaging"
        assert "channel" in cap.capabilities and "notifications" in cap.capabilities
    assert set(CHANNEL_CAPABILITIES) == expected


def test_has_default_target_e164_and_discord_snowflake():
    assert is_valid_e164("+14155551234") is True
    assert is_valid_e164("14155551234") is False
    assert is_valid_e164("+01234567") is False
    assert is_valid_e164("+١٤١٥٥٥٥١٢٣٤") is False  # Unicode Arabic-Indic digits rejected

    assert is_valid_discord_channel_id("123456789012345678") is True
    assert is_valid_discord_channel_id("../users/@me") is False
    assert is_valid_discord_channel_id("123/../../x") is False
    assert is_valid_discord_channel_id("١٢٣٤٥") is False

    assert has_default_target("discord", {"default_channel_id": "123456"}) is True
    assert has_default_target("discord", {"default_channel_id": "../users/@me"}) is False
    assert has_default_target("discord", {}) is False
    assert has_default_target("whatsapp", {"default_recipient": "+14155551234"}) is True
    assert has_default_target("whatsapp", {"default_recipient": "+١٤١٥٥٥٥١٢٣٤"}) is False
    assert has_default_target("whatsapp", {"default_recipient": "not-e164"}) is False
    assert has_default_target("whatsapp", {}) is False
    assert has_default_target("slack", {"default_channel": "#ops"}) is True
    assert has_default_target("webhook", {"webhook_url": "https://example.com/hook"}) is True


def test_discord_and_whatsapp_validation_fallback_and_fail_closed():
    discord = DiscordDriver()
    wa = WhatsAppDriver()

    # Fail closed when both target and default are missing
    assert asyncio.run(discord.send(workspace_id="ws", config={"bot_token": "tok"}, target=None, text="hi")).ok is False
    assert asyncio.run(wa.send(workspace_id="ws", config={"phone_number_id": "1", "access_token": "tok"}, target=None, text="hi")).ok is False

    # Discord path traversal rejected on both explicit target and default_channel_id
    res_dc_trav = asyncio.run(
        discord.send(workspace_id="ws", config={"bot_token": "tok"}, target="../users/@me", text="hi")
    )
    assert res_dc_trav.ok is False and res_dc_trav.retryable is False
    res_dc_trav_def = asyncio.run(
        discord.send(workspace_id="ws", config={"bot_token": "tok", "default_channel_id": "../users/@me"}, target=None, text="hi")
    )
    assert res_dc_trav_def.ok is False and res_dc_trav_def.retryable is False

    # WhatsApp rejects invalid default_recipient, invalid explicit target, and Unicode digits
    for bad in ("555-1234", "+١٤١٥٥٥٥١٢٣٤", "not-e164"):
        r_def = asyncio.run(
            wa.send(workspace_id="ws", config={"phone_number_id": "1", "access_token": "tok", "default_recipient": bad}, target=None, text="hi")
        )
        r_exp = asyncio.run(
            wa.send(workspace_id="ws", config={"phone_number_id": "1", "access_token": "tok"}, target=bad, text="hi")
        )
        assert r_def.ok is False and "E.164" in (r_def.error or "")
        assert r_exp.ok is False and "E.164" in (r_exp.error or "")

    # Fallback succeeds when default_channel_id / valid ASCII E.164 default_recipient are configured
    sent_dc, sent_wa = [], []

    async def _fake_dc_post(token, target, text):
        sent_dc.append((target, text))
        return SendResult(ok=True, latency_ms=1)

    async def _fake_wa_post(phone_id, token, target, text):
        sent_wa.append((target, text))
        return SendResult(ok=True, latency_ms=1)

    with patch.object(discord, "_post_text", side_effect=_fake_dc_post):
        out_dc = asyncio.run(
            discord.send(workspace_id="ws", config={"bot_token": "tok", "default_channel_id": "99887766"}, target=None, text="alert")
        )
    assert out_dc.ok is True and sent_dc == [("99887766", "alert")]

    with patch.object(wa, "_post_text", side_effect=_fake_wa_post):
        out_wa = asyncio.run(
            wa.send(workspace_id="ws", config={"phone_number_id": "1", "access_token": "tok", "default_recipient": "+14155550199"}, target=None, text="alert")
        )
    assert out_wa.ok is True and sent_wa == [("+14155550199", "alert")]


# ---------------------------------------------------------------------------
# 3. Workspace Isolation, Inheritance Propagation, & Unified Policy Facade
# ---------------------------------------------------------------------------


def _seed_policy_world(db):
    ws_a = _make_workspace(db)
    ws_b = _make_workspace(db)
    agent_auto = _make_agent(db, ws_a, "Auto", is_system_agent=True)
    agent_explicit = _make_agent(
        db,
        ws_a,
        "Beta Explicit",
        configuration={"partner_packs": ["billing"], "mcp_servers": ["linear"]},
    )
    agent_other_ws = _make_agent(db, ws_b, "Gamma Other WS")

    db.add(AgentAppAssignment(agent_id=agent_explicit.id, app_name="GITHUB", app_type="EXTERNAL", is_active=True, config={}))
    entity = ComposioEntity(workspace_id=ws_a, composio_entity_id=f"ent-{ws_a.hex[:8]}")
    db.add(entity)
    db.flush()

    c_ro = ComposioConnection(
        entity_id=entity.id, app_name="GITHUB", alias="read_only", scope_tier="read_only",
        is_default=True, inheritable=True, status="active", connection_id="ca_gh_ro",
    )
    c_wa = ComposioConnection(
        entity_id=entity.id, app_name="GITHUB", alias="write_approved", scope_tier="write_approved",
        is_default=False, inheritable=False, status="active", connection_id="ca_gh_wa",
    )
    pack = WorkspaceToolConfig(
        workspace_id=ws_a, tool_id="partner:billing", display_name="Billing Pack", enabled=True,
        configuration={"agents": [agent_explicit.id], "pack": _valid_v1_pack("billing", "Billing Pack")},
    )
    mcp = WorkspaceToolConfig(
        workspace_id=ws_a, tool_id="mcp:linear", display_name="Linear MCP", enabled=True,
        configuration={"endpoint_url": "https://mcp.linear.internal/mcp", "agents": [agent_explicit.id]},
        cached_metadata={"tools": [{"name": "delete_issue", "annotations": {"destructiveHint": True}}]},
    )
    ds_open = TelemetryDatasource(
        id=uuid.uuid4(), workspace_id=ws_a, name="Prom Open", engine="prometheus",
        base_url="https://prom.internal", auth_mode="none", tenant_label="namespace",
        tenant_values=["prod"], is_enabled=True, allow_agent_read=True,
    )
    ds_closed = TelemetryDatasource(
        id=uuid.uuid4(), workspace_id=ws_a, name="Prom Locked", engine="prometheus",
        base_url="https://prom-locked.internal", auth_mode="none", tenant_label="namespace",
        tenant_values=["prod"], is_enabled=True, allow_agent_read=False,
    )
    db.add_all([c_ro, c_wa, pack, mcp, ds_open, ds_closed])
    db.flush()
    return SimpleNamespace(
        ws_a=ws_a,
        ws_b=ws_b,
        agent_inherit=agent_auto,
        agent_explicit=agent_explicit,
        agent_other_ws=agent_other_ws,
        c_ro=c_ro,
        c_wa=c_wa,
        pack=pack,
        mcp=mcp,
        ds_open=ds_open,
        ds_closed=ds_closed,
    )


def test_agent_apps_workspace_isolation_and_non_inheritable_exclusion(isolated_db):
    db = isolated_db
    w = _seed_policy_world(db)

    assert inherits_workspace_apps(db, w.agent_other_ws.id, workspace_id=w.ws_a) is False
    assert may_use_app(db, w.agent_other_ws.id, "GITHUB", workspace_id=w.ws_a) is False
    assert app_access_mode(db, w.agent_other_ws.id, workspace_id=w.ws_a) == "selected"
    assert inherits_workspace_apps(db, w.agent_inherit.id, workspace_id=w.ws_a) is True

    ro_who = agents_using_apps(db, w.ws_a, ["GITHUB"], alias="read_only")["GITHUB"]
    assert {a["name"]: a["via"] for a in ro_who} == {"Auto": "all_apps", "Beta Explicit": "assigned"}

    wa_who = agents_using_apps(db, w.ws_a, ["GITHUB"], alias="write_approved")["GITHUB"]
    assert [(a["name"], a["via"]) for a in wa_who] == [("Beta Explicit", "assigned")]

    # Nonexistent or inactive explicit alias fails closed even though read_only exists
    missing_alias_who = agents_using_apps(db, w.ws_a, ["GITHUB"], alias="nonexistent_alias")["GITHUB"]
    assert [(a["name"], a["via"]) for a in missing_alias_who] == [("Beta Explicit", "assigned")]


def test_tool_executor_propagates_inherited_true_blocking_non_inheritable_alias(isolated_db):
    db = isolated_db
    w = _seed_policy_world(db)
    if db.query(ComposioAppCache).filter(ComposioAppCache.app_name == "GITHUB").first() is None:
        db.add(
            ComposioAppCache(
                app_name="GITHUB", app_slug="github", display_name="GitHub",
                categories=["git"], auth_schemes=["OAUTH2"], action_count=1, trigger_count=0,
            )
        )
        db.flush()
    existing_action = (
        db.query(ComposioActionCache)
        .filter(ComposioActionCache.app_name == "GITHUB", ComposioActionCache.action_name == "GITHUB_CREATE_ISSUE")
        .first()
    )
    if existing_action is None:
        db.add(
            ComposioActionCache(
                app_name="GITHUB", action_name="GITHUB_CREATE_ISSUE",
                action_slug="github-create-issue", display_name="Create Issue", parameters={},
            )
        )
        db.flush()

    fake_client = MagicMock()
    executor = ComposioToolExecutor(db, client=fake_client)
    res = asyncio.run(
        executor.execute(
            action="GITHUB_CREATE_ISSUE", params={"title": "Test"},
            agent_id=w.agent_inherit.id, workspace_id=w.ws_a,
            app_name="GITHUB", connection_alias="write_approved",
        )
    )
    assert res["success"] is False
    assert res["error_type"] == ERROR_WRITE_NOT_INHERITABLE
    fake_client.execute_action.assert_not_called()


def test_policy_facade_parity_across_all_four_backends(isolated_db):
    db = isolated_db
    w = _seed_policy_world(db)

    with patch("core.connections.policy.partner_tools_enabled", return_value=True), \
         patch("core.connections.policy.is_workspace_auto", side_effect=lambda a: bool(getattr(a, "is_system_agent", False))):
        # 1. Composio read_only allows read, denies write, denies alias mismatch
        assert can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"composio:{w.c_ro.id}", action="GITHUB_GET_REPO").allowed is True
        assert can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"composio:{w.c_ro.id}", action="GITHUB_CREATE_ISSUE", is_write=True).error_type == ERROR_READ_ONLY_WRITE_BLOCKED
        assert can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"composio:{w.c_ro.id}", explicit_alias="wrong").error_type == "connection_alias_mismatch"

        # 2. Composio write_approved denies inheriting agent even with explicit alias
        dec_inh_wa = can_agent_use_connection(
            db, w.ws_a, w.agent_inherit.id, f"composio:{w.c_wa.id}",
            action="GITHUB_CREATE_ISSUE", is_write=True, explicit_alias="write_approved",
        )
        assert dec_inh_wa.allowed is False and dec_inh_wa.error_type == ERROR_WRITE_NOT_INHERITABLE
        dec_exp_wa = can_agent_use_connection(
            db, w.ws_a, w.agent_explicit.id, f"composio:{w.c_wa.id}",
            action="GITHUB_CREATE_ISSUE", is_write=True, explicit_alias="write_approved",
        )
        assert dec_exp_wa.allowed is True and dec_exp_wa.grant == GRANT_EXPLICIT

        # 3. Partner pack dual-grant
        assert can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"tool_cfg:{w.pack.id}").allowed is True
        assert can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"tool_cfg:{w.pack.id}").allowed is False

        # 4. MCP-Out dual-grant + destructiveHint enforcement
        assert can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"tool_cfg:{w.mcp.id}").allowed is True
        assert can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"tool_cfg:{w.mcp.id}").allowed is False
        assert can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"tool_cfg:{w.mcp.id}", action="delete_issue").error_type == "destructive_action_requires_approval"

        # 5. Telemetry: Workspace Auto allowed implicitly; specialist denied unless explicitly named
        dec_auto_ds = can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"telemetry:{w.ds_open.id}")
        assert dec_auto_ds.allowed is True and dec_auto_ds.grant == GRANT_WORKSPACE_AUTO
        assert can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"telemetry:{w.ds_open.id}", is_write=True).error_type == ERROR_READ_ONLY_WRITE_BLOCKED
        assert can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"telemetry:{w.ds_closed.id}").allowed is False
        assert can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"telemetry:{w.ds_open.id}").error_type == "telemetry_not_granted"

        # Grant specialist agent ds_open explicitly
        w.agent_explicit.configuration = {**w.agent_explicit.configuration, "telemetry_datasources": [str(w.ds_open.id)]}
        db.flush()
        dec_spec_ds = can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"telemetry:{w.ds_open.id}")
        assert dec_spec_ds.allowed is True and dec_spec_ds.grant == GRANT_EXPLICIT

        # 6. Cross-workspace agent strictly denied
        assert can_agent_use_connection(db, w.ws_a, w.agent_other_ws.id, f"telemetry:{w.ds_open.id}").allowed is False

        # 7. list_connection_agents parity
        assert [(a["name"], a["grant"]) for a in list_connection_agents(db, w.ws_a, f"composio:{w.c_wa.id}")] == [("Beta Explicit", GRANT_EXPLICIT)]
        assert [(a["name"], a["grant"]) for a in list_connection_agents(db, w.ws_a, f"tool_cfg:{w.pack.id}")] == [("Beta Explicit", GRANT_EXPLICIT)]
        assert [(a["name"], a["grant"]) for a in list_connection_agents(db, w.ws_a, f"tool_cfg:{w.mcp.id}")] == [("Beta Explicit", GRANT_EXPLICIT)]
        assert {(a["name"], a["grant"]) for a in list_connection_agents(db, w.ws_a, f"telemetry:{w.ds_open.id}")} == {
            ("Auto", GRANT_WORKSPACE_AUTO),
            ("Beta Explicit", GRANT_EXPLICIT),
        }
        assert list_connection_agents(db, w.ws_a, f"telemetry:{w.ds_closed.id}") == []

        # 8. list_effective_agent_connections parity
        inh_conns = list_effective_agent_connections(db, w.ws_a, w.agent_inherit.id)
        assert {c.id for c in inh_conns} == {f"composio:{w.c_ro.id}", f"telemetry:{w.ds_open.id}"}
        assert {c.grant for c in inh_conns} == {GRANT_ALL_APPS, GRANT_WORKSPACE_AUTO}

        exp_conns = list_effective_agent_connections(db, w.ws_a, w.agent_explicit.id)
        assert {c.id for c in exp_conns} == {
            f"composio:{w.c_ro.id}",
            f"composio:{w.c_wa.id}",
            f"tool_cfg:{w.pack.id}",
            f"tool_cfg:{w.mcp.id}",
            f"telemetry:{w.ds_open.id}",
        }


def test_policy_facade_extra_security_guards(isolated_db, monkeypatch):
    db = isolated_db
    w = _seed_policy_world(db)

    # Disabled workspace action switch blocks Composio action
    db.add(
        WorkspaceToolConfig(
            workspace_id=w.ws_a, tool_id="github", display_name="GitHub Switches", enabled=True,
            configuration={"disabled_actions": ["GITHUB_GET_REPO"]},
        )
    )
    # Module-owned partner pack
    mod_pack = WorkspaceToolConfig(
        workspace_id=w.ws_a, tool_id="partner:warroom", display_name="War Room Pack", enabled=True,
        configuration={
            "module_id": "acme.warroom",
            "pack": _valid_v1_pack("warroom", "War Room Pack"),
        },
    )
    db.add(mod_pack)
    db.flush()

    with patch("core.connections.policy.partner_tools_enabled", return_value=True):
        assert can_agent_use_connection(db, w.ws_a, w.agent_inherit.id, f"composio:{w.c_ro.id}", action="GITHUB_GET_REPO").error_type == ACTION_DISABLED_ERROR_TYPE

        # Partner pack refused when partner_writes=False and is_write=True
        fake_caps = SimpleNamespace(calls_composio=True, partner_writes=False)
        with patch("core.connections.policy.editions.current", return_value=fake_caps):
            assert can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"tool_cfg:{w.pack.id}", is_write=True).error_type == "partner_writes_disabled"

        # Module-owned pack appears as GRANT_MODULE when module_state_for_pack allows it
        fake_state = SimpleNamespace(read_only=True)
        with patch("core.connections.policy.module_state_for_pack", return_value=fake_state):
            dec = can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"tool_cfg:{mod_pack.id}")
            assert dec.allowed is True and dec.grant == GRANT_MODULE
            assert can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"tool_cfg:{mod_pack.id}", is_write=True).error_type == "module_read_only"
            effective = list_effective_agent_connections(db, w.ws_a, w.agent_explicit.id)
            assert any(c.id == f"tool_cfg:{mod_pack.id}" and c.grant == GRANT_MODULE for c in effective)

    # Partner pack refused when PARTNER_TOOLS_ENABLED is False
    with patch("core.connections.policy.partner_tools_enabled", return_value=False):
        assert can_agent_use_connection(db, w.ws_a, w.agent_explicit.id, f"tool_cfg:{w.pack.id}").error_type == "partner_tools_disabled"


def test_list_effective_agent_connections_query_count_o1_at_24_connections(isolated_db):
    db = isolated_db
    w = _seed_policy_world(db)
    entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == w.ws_a).one()
    for i in range(10):
        db.add(
            ComposioConnection(
                entity_id=entity.id, app_name=f"APP{i}", alias="default", scope_tier="standard",
                is_default=True, inheritable=True, status="active", connection_id=f"ca_app_{i}",
            )
        )
        db.add(
            TelemetryDatasource(
                id=uuid.uuid4(), workspace_id=w.ws_a, name=f"Prom-{i}", engine="prometheus",
                base_url=f"https://prom-{i}.internal", auth_mode="none", tenant_label="namespace",
                tenant_values=["prod"], is_enabled=True, allow_agent_read=True,
            )
        )
    db.flush()

    counter = {"n": 0}

    def _before_exec(_conn, _cursor, _stmt, _params, _ctx, _many):
        counter["n"] += 1

    bind = db.get_bind()
    with patch("core.connections.policy.is_workspace_auto", return_value=True):
        event.listen(bind, "before_cursor_execute", _before_exec)
        try:
            items = list_effective_agent_connections(db, w.ws_a, w.agent_inherit.id)
        finally:
            event.remove(bind, "before_cursor_execute", _before_exec)

    assert len(items) >= 22
    assert counter["n"] <= 4, f"Expected O(1) <= 4 SQL queries, got {counter['n']}"


def test_agent_connections_http_route_scoping_and_sdk_key_rejection(isolated_db):
    db = isolated_db
    w = _seed_policy_world(db)
    w.agent_explicit.configuration = {**w.agent_explicit.configuration, "telemetry_datasources": [str(w.ds_open.id)]}
    db.commit()

    app = FastAPI()
    app.include_router(conn_api.router)
    viewer_ctx = SimpleNamespace(workspace_id=w.ws_a, auth_type="anonymous", user=SimpleNamespace(id="1"))
    app.dependency_overrides[conn_api.get_request_context_hybrid] = lambda: viewer_ctx
    app.dependency_overrides[conn_api.get_db] = lambda: db
    app.dependency_overrides[conn_api._READ_DEPS[1].dependency] = lambda: None

    client = TestClient(app)
    with patch("core.connections.policy.partner_tools_enabled", return_value=True):
        resp = client.get(f"/api/v1/connections/agent/{w.agent_explicit.id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["workspace_id"] == str(w.ws_a)
    assert body["agent_id"] == w.agent_explicit.id
    assert body["total"] == 5
    assert "mcp.linear.internal" not in resp.text
    assert "prom.internal" not in resp.text
    assert "metadata" not in resp.text

    cross = client.get(f"/api/v1/connections/agent/{w.agent_other_ws.id}")
    assert cross.status_code == 404

    sdk_ctx = SimpleNamespace(workspace_id=w.ws_a, auth_type="sdk_key", user=None)
    app.dependency_overrides[conn_api.get_request_context_hybrid] = lambda: sdk_ctx
    denied = client.get(f"/api/v1/connections/agent/{w.agent_explicit.id}")
    assert denied.status_code == 403
