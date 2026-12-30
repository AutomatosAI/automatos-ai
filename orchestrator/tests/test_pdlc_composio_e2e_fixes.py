"""Regression tests for the 2026-12-30 live Shopify & Non-Techie PDLC E2E bugs.

Covers:
1. BUG-20261230-01: Case-insensitive ComposioConnection.status matching + idempotent
   conservative dashboard connection reconciliation (`sync_dashboard_connections`,
   pending-sibling protection, write_approved preservation, IntegrityError resilience,
   and composio_available/SDK error handling on `POST /api/composio/connections/sync`).
2. BUG-20261230-02: Per-file diff bounding in `github_pr._fence_pr_diff_outputs` and
   line-bounded truncation in `pr_diff_mapper._truncate_utf8` (no cross-file YAML bleed,
   strict byte budget, binary/lockfile preservation).
3. BUG-20261230-03: `compound_nli.build_workspace_nli_callable` invokes
   `LLMManager.generate_response(messages=[...])` matching its real signature, fails
   closed without workspace_id, registers `pdlc_compound_nli`, and runs safely both
   synchronously and inside an active asyncio event loop with non-blocking timeout.
4. BUG-20261230-04: `context_graph.match_standards` includes bounded root `AGENTS.md` /
   `CLAUDE.md` fallback standards only when targeted rules produce no match.
"""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError

from api import composio as composio_api
from api.composio_connection_state import sync_dashboard_connections
from core.composio.workspace_apps import active_app_names
from core.llm.manager import LLMManager
from core.models.composio import ComposioConnection, ComposioEntity
from services.credits.classification import CUSTOMER_PURPOSES
from services.pdlc import compound_nli
from services.pdlc.base_ref_files import InMemoryBaseRefProvider
from services.pdlc.context_graph import match_standards
from services.pdlc.context_packet import build_packet_from_provider
from services.pdlc.pr_diff_mapper import _truncate_utf8, parse_unified_diff
from services.workflow_engine.checks import github_pr
from services.workflow_engine.checks.composio_actions import _find_active_connection, connected_app_names

pytest_plugins = ("tests.helpers_prd320",)


def test_pr_diff_bounding_never_splices_adjacent_yaml_files(monkeypatch):
    """Oversized multi-file YAML diffs must drop trailing files cleanly, never splice stg into dev."""
    monkeypatch.setattr(github_pr, "MAX_PR_DIFF_BYTES", 900)
    dev_lines = [
        "@@ -0,0 +1,20 @@",
        "+apiVersion: v1",
        "+kind: Namespace",
        "+metadata:",
        "+  name: ddef-dev",
        "+---",
        "+env:",
        "+  - name: APP_ENV",
        "+    value: dev",
        "+  - name: EMAIL_MODE",
        "+    value: sandbox",
    ] + [f"+# dev padding line {i:02d} xxxxxxxxxxxxxxxxxxxxxxxxxx" for i in range(10)]
    stg_lines = [
        "@@ -0,0 +1,15 @@",
        "+apiVersion: v1",
        "+kind: Namespace",
        "+metadata:",
        "+  name: ddef-stg",
        "+---",
        "+env:",
        "+  - name: APP_ENV",
        "+    value: stg",
        "+  - name: EMAIL_MODE",
        "+    value: allowlist",
    ] + [f"+# stg padding line {i:02d} yyyyyyyyyyyyyyyyyyyyyyyyyy" for i in range(10)]

    chunks = [
        "--- deploy/k8s/dev.yaml (added)\n" + "\n".join(dev_lines),
        "--- deploy/k8s/stg.yaml (added)\n" + "\n".join(stg_lines),
    ]
    _, fenced_diff, annotated_diff, truncated = github_pr._fence_pr_diff_outputs(
        "DDEF-Studios/ddef-factory-sim", 7, ["deploy/k8s/dev.yaml", "deploy/k8s/stg.yaml"], chunks,
    )
    assert truncated is True
    assert "deploy/k8s/dev.yaml" in annotated_diff
    assert "ddef-stg" not in annotated_diff
    assert "value: stg" not in annotated_diff
    assert "allowlist" not in annotated_diff
    assert "diff truncated at size budget" in fenced_diff

    parsed = parse_unified_diff(fenced_diff, max_bytes=900)
    assert list(parsed.files.keys()) == ["deploy/k8s/dev.yaml"]


def test_pr_diff_preserves_binary_and_lockfile_chunks():
    """Binary-only or lockfile-only PRs must remain visible in fenced diff output."""
    chunks = [
        "--- assets/logo.png (added)\n[binary or omitted patch]",
        "--- package-lock.json (modified)\n@@ -1,1 +1,1 @@\n-old\n+new",
    ]
    _, fenced_diff, _, truncated = github_pr._fence_pr_diff_outputs(
        "DDEF-Studios/ddef-factory-sim", 8, ["assets/logo.png", "package-lock.json"], chunks,
    )
    assert truncated is False
    assert "assets/logo.png" in fenced_diff
    assert "package-lock.json" in fenced_diff


def test_truncate_utf8_preserves_line_boundaries():
    text = "\n".join(f"[R:{i}] +line number {i}" for i in range(1, 30))
    clipped = _truncate_utf8(text, 140)
    assert len(clipped.encode("utf-8")) <= 140
    assert clipped.endswith("[... diff truncated at byte budget ...]")
    body_lines = clipped.splitlines()[:-1]
    assert body_lines
    assert body_lines == text.splitlines()[: len(body_lines)]


def test_compound_nli_callable_matches_llm_manager_signature_and_runs_in_async_loop(monkeypatch):
    """Stage B2 NLI callable must pass messages=[...] to LLMManager, fail closed on None ws, and run in async."""
    sig = inspect.signature(LLMManager.generate_response)
    assert "messages" in sig.parameters
    assert "pdlc_compound_nli" in CUSTOMER_PURPOSES
    assert compound_nli.build_workspace_nli_callable(None) is None

    captured: dict = {}

    class _FakeLLMManager:
        def __init__(self, **kwargs):
            captured["init_kwargs"] = kwargs

        async def generate_response(self, messages, tools=None, on_delta=None):
            captured["messages"] = messages
            return SimpleNamespace(
                content='[{"rule_id":"AGENTS.md#L1","relation":"neutral","confidence":0.9,"rationale":"distinct"}]'
            )

    monkeypatch.setattr("core.llm.manager.LLMManager", _FakeLLMManager)
    monkeypatch.setattr(
        "core.llm.manager.get_provider_and_model_from_settings",
        lambda: ("openrouter", "qwen/qwen3-32b"),
    )

    ws_id = uuid4()
    fn = compound_nli.build_workspace_nli_callable(ws_id)
    assert callable(fn)
    assert captured["init_kwargs"]["provider"] == "openrouter"
    assert captured["init_kwargs"]["model"] == "qwen/qwen3-32b"
    assert captured["init_kwargs"]["workspace_id"] == ws_id
    assert captured["init_kwargs"]["request_type"] == "pdlc_compound_nli"

    out_sync = fn(
        candidate_title="Pin setuptools",
        candidate_statement="Keep include = ['app*'] in pyproject.toml.",
        rules=[{"rule_id": "AGENTS.md#L1", "text": "Use Python 3.12"}],
    )
    assert isinstance(out_sync, list) and out_sync[0]["relation"] == "neutral"
    assert isinstance(captured["messages"], list) and captured["messages"][0]["role"] == "user"

    async def _invoke_in_loop():
        return fn(
            candidate_title="Guard async dedup",
            candidate_statement="Reserve shipment_id before awaiting.",
            rules=[{"rule_id": "AGENTS.md#L1", "text": "Use Python 3.12"}],
        )

    out_async = asyncio.run(_invoke_in_loop())
    assert isinstance(out_async, list) and out_async[0]["rule_id"] == "AGENTS.md#L1"


def test_context_packet_includes_root_agents_md_for_external_repos_without_polluting_monorepo():
    """External repos get bounded root AGENTS.md; monorepo paths already matching rules don't pull full CLAUDE.md."""
    ext_files = {
        "AGENTS.md": "# AGENTS.md\n\n## Standards\n- Verify X-DDEF-Signature on mutating endpoints.\n- Never log PII.\n",
        "app/main.py": "def create_order():\n    return {'ok': True}\n",
    }
    ext_provider = InMemoryBaseRefProvider(ext_files, base_ref="main")
    matched = match_standards(ext_provider, ["app/main.py"])
    assert any(rule.source_path == "AGENTS.md" for rule, _, _ in matched)

    packet = build_packet_from_provider(
        task_id="ddef-external-01",
        base_ref_provider=ext_provider,
        spec_text="Add shipment email notification.",
        touched_files=["app/main.py"],
        token_budget=4000,
    )
    assert packet.manifest.budget_by_tier["path_matched_standards"] > 0
    assert any(item.path == "AGENTS.md#repo_agents_md" for item in packet.manifest.included)

    # Automatos monorepo path where AGENTS.md already matches -> must NOT fallback-inject full CLAUDE.md.
    mono_files = {
        "AGENTS.md": "## Hard rules\n- Keep files small.\n",
        "CLAUDE.md": "# Huge CLAUDE.md\n" + ("extra\n" * 200),
        "orchestrator/api/foo.py": "def route():\n    return 1\n",
    }
    mono_provider = InMemoryBaseRefProvider(mono_files, base_ref="main")
    mono_matched = match_standards(mono_provider, ["orchestrator/api/foo.py"])
    assert [r.source_path for r, _, _ in mono_matched] == ["AGENTS.md"]


def test_sync_dashboard_connections_guards_pending_write_approved_defaults_and_integrity(monkeypatch):
    """Sync inserts missing ACTIVE apps insert-only as read_only, fires on_connected per app, and handles IntegrityError."""
    stored: list[dict] = [
        {
            "app_name": "GITHUB",
            "alias": "default",
            "status": "disconnected",
            "scope_tier": "write_approved",
            "is_default": False,
            "connection_id": "ca_old_gh",
        },
        {
            "app_name": "SLACK",
            "alias": "ops_write",
            "status": "pending",
            "scope_tier": "write_approved",
            "is_default": False,
            "connection_id": None,
        },
        {
            "app_name": "LINEAR",
            "alias": "read_acct",
            "status": "active",
            "scope_tier": "read_only",
            "is_default": True,
            "connection_id": "ca_lin_read",
        },
    ]
    entity_manager = MagicMock()
    entity_manager.db = MagicMock()
    entity_manager.get_entity_connections.side_effect = lambda _eid: list(stored)
    pending_add: list = []

    def _db_add(row):
        pending_add.append(row)

    def _db_commit():
        row = pending_add.pop()
        if row.app_name == "NOTION":
            raise IntegrityError("stmt", {}, Exception("dup"))
        stored.append({
            "app_name": row.app_name,
            "alias": row.alias,
            "status": row.status,
            "scope_tier": row.scope_tier,
            "is_default": row.is_default,
            "connection_id": row.connection_id,
        })

    entity_manager.db.add.side_effect = _db_add
    entity_manager.db.commit.side_effect = _db_commit
    connected_events: list[str] = []
    monkeypatch.setattr(
        "api.composio_connection_state.on_connected",
        lambda _em, app_name, _ws: connected_events.append(app_name),
    )

    fake_accounts = [
        SimpleNamespace(id="ca_new_gh", status="ACTIVE", user_id="pg-ws1", toolkit=SimpleNamespace(slug="github")),
        SimpleNamespace(id="ca_new_slack", status="ACTIVE", user_id="pg-ws1", toolkit=SimpleNamespace(slug="slack")),
        SimpleNamespace(id="ca_lin_dash", status="ACTIVE", user_id="pg-ws1", toolkit=SimpleNamespace(slug="linear")),
        SimpleNamespace(id="ca_gmail_1", status="ACTIVE", user_id="pg-ws1", toolkit=SimpleNamespace(slug="gmail")),
        SimpleNamespace(id="ca_shopify_1", status="ACTIVE", user_id="pg-ws1", toolkit=SimpleNamespace(slug="shopify")),
        SimpleNamespace(id="ca_notion_race", status="ACTIVE", user_id="pg-ws1", toolkit=SimpleNamespace(slug="notion")),
        SimpleNamespace(id="ca_wrong_user", status="ACTIVE", user_id="pg-other", toolkit=SimpleNamespace(slug="jira")),
    ]
    client = MagicMock()
    client.composio.connected_accounts.list.return_value = SimpleNamespace(items=fake_accounts, next_cursor=None)

    entity = {"id": 1, "composio_entity_id": "pg-ws1"}
    first = sync_dashboard_connections(entity_manager, client, entity, uuid4())
    assert [s["app_name"] for s in first["synced"]] == ["LINEAR", "GMAIL", "SHOPIFY"]
    assert connected_events == ["LINEAR", "GMAIL", "SHOPIFY"]
    assert all(s["scope_tier"] == "read_only" for s in first["synced"])
    # Existing disconnected write_approved default on GITHUB and pending SLACK were NOT overwritten/hijacked.
    assert next(r for r in stored if r["app_name"] == "GITHUB")["scope_tier"] == "write_approved"
    assert not any(r["app_name"] == "SLACK" and r["alias"] == "default" for r in stored)
    # LINEAR already had an active is_default=True alias -> synced default must NOT steal is_default.
    lin_def = next(r for r in stored if r["app_name"] == "LINEAR" and r["alias"] == "default")
    assert lin_def["is_default"] is False
    # NOTION IntegrityError rolled back cleanly without crashing.
    entity_manager.db.rollback.assert_called_once()

    # Second run is strictly idempotent
    second = sync_dashboard_connections(entity_manager, client, entity, uuid4())
    assert second["synced"] == []


def test_sync_connections_route_handles_unavailable_and_sdk_errors(monkeypatch):
    ctx = SimpleNamespace(workspace_id=uuid4())
    monkeypatch.setattr("core.composio.client.composio_available", lambda: False)
    monkeypatch.setattr("core.composio.client.composio_unavailable_reason", lambda: "COMPOSIO_API_KEY not set")
    with pytest.raises(HTTPException) as exc_400:
        composio_api.sync_connections(ctx=ctx, db=MagicMock())
    assert exc_400.value.status_code == 400

    monkeypatch.setattr("core.composio.client.composio_available", lambda: True)
    monkeypatch.setattr(composio_api, "get_composio_client", lambda: MagicMock())
    fake_em = MagicMock()
    fake_em.get_or_create_entity.return_value = {"id": 1, "composio_entity_id": "ent-1"}
    monkeypatch.setattr(composio_api, "EntityManager", lambda _db: fake_em)
    monkeypatch.setattr(
        "api.composio_connection_state.sync_dashboard_connections",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("upstream 502")),
    )
    with pytest.raises(HTTPException) as exc_503:
        composio_api.sync_connections(ctx=ctx, db=MagicMock())
    assert exc_503.value.status_code == 503


def test_composio_workflow_actions_and_workspace_apps_match_uppercase_active_status(world):
    """Rows stored with uppercase 'ACTIVE' must still resolve in workflow checks and workspace_apps."""
    with world.sessions() as db:
        ent = ComposioEntity(workspace_id=world.id, composio_entity_id=f"ent-upper-{world.id.hex[:8]}")
        db.add(ent)
        db.flush()
        db.add(
            ComposioConnection(
                entity_id=ent.id,
                app_name="GMAIL",
                alias="default",
                scope_tier="standard",
                inheritable=True,
                is_default=True,
                status="ACTIVE",
                connection_id="ca_upper_1",
            )
        )
        db.commit()

        assert _find_active_connection(db, world.id, "GMAIL") is not None
        assert connected_app_names(db, world.id) == ["gmail"]
        assert active_app_names(db, world.id) == {"GMAIL"}
