"""Tests for PRD-318 US-101 (D10, D4, D5): workspace-level Composio app action switches."""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import Response

from api.tools import app_actions, save_app_actions
from core.composio.tool_executor import ComposioToolExecutor
from core.composio.workspace_action_switches import (
    ACTION_DISABLED_ERROR_TYPE,
    DISABLED_ACTIONS_KEY,
    LEGACY_ENABLED_ACTIONS_KEY,
    LEGACY_REVIEW_HEADER,
    disabled_actions_by_app,
    disabled_actions_for_app,
    is_action_disabled,
)
from core.models.composio_cache import AgentAppAssignment, ComposioActionCache, ComposioAppCache
from core.models.core import Agent
from core.models.tool_assignments import WorkspaceToolConfig
from core.models.workspaces import Workspace
from modules.tools.execution.unified_executor import UnifiedToolExecutor
from modules.tools.services.composio_hint_service import ComposioHintService
from modules.tools.services.composio_tool_service import ComposioToolService
from modules.tools import tool_router as tool_router_mod


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def isolated_db():
    """Real PostgreSQL session rolled back after each test (savepoint supports route db.commit())."""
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
    db.add(Workspace(id=ws_id, name=f"ws-{ws_id.hex[:8]}", slug=f"ws-{ws_id.hex[:8]}"))
    db.flush()
    return ws_id


def _seed_gmail_cache(db, *, action_name: str, slug: str, display: str, desc: str = "Email action") -> None:
    if db.query(ComposioAppCache).filter(ComposioAppCache.app_name == "GMAIL").first() is None:
        db.add(ComposioAppCache(
            app_name="GMAIL",
            app_slug="gmail",
            display_name="Gmail",
            description="Email by Google",
            categories=["Communication"],
            auth_schemes=["OAUTH2"],
        ))
        db.flush()
    db.add(ComposioActionCache(
        app_name="GMAIL",
        action_name=action_name,
        action_slug=slug,
        display_name=display,
        description=desc,
        parameters={"type": "object", "properties": {}},
    ))
    db.flush()


def _make_agent(db, workspace_id: uuid.UUID) -> Agent:
    agent = Agent(
        name=f"test-agent-{uuid.uuid4().hex[:6]}",
        agent_type="custom",
        workspace_id=workspace_id,
    )
    db.add(agent)
    db.flush()
    db.add(AgentAppAssignment(
        agent_id=agent.id,
        app_name="GMAIL",
        app_type="EXTERNAL",
        is_active=True,
    ))
    db.flush()
    return agent


def _ctx(workspace_id: uuid.UUID) -> SimpleNamespace:
    return SimpleNamespace(workspace_id=workspace_id, user_id=1)


def _mock_connected_executor(db) -> tuple[ComposioToolExecutor, MagicMock]:
    executor = ComposioToolExecutor(db)
    fake_client = MagicMock()
    fake_client.execute_action.return_value = {"success": True, "data": {"ok": True}, "error": None}
    executor._client = fake_client
    return executor, fake_client


def test_api_never_saved_shows_all_on_and_saving_writes_disabled_actions(isolated_db):
    db = isolated_db
    ws_id = _make_workspace(db)
    db.query(ComposioActionCache).filter(ComposioActionCache.app_name == "GMAIL").delete()
    _seed_gmail_cache(db, action_name="GMAIL_SEND_EMAIL", slug="gmail-send-email", display="Send email")
    _seed_gmail_cache(db, action_name="GMAIL_DELETE_EMAIL", slug="gmail-delete-email", display="Delete email")

    # 101.4: never saved -> every action starts on, no legacy review flag.
    resp = Response()
    items = app_actions("GMAIL", resp, search=None, include_meta=False, limit=5000, offset=0, ctx=_ctx(ws_id), db=db)
    assert [i["name"] for i in items] == ["GMAIL_DELETE_EMAIL", "GMAIL_SEND_EMAIL"]
    assert all(i["enabled"] is True for i in items)
    assert all("legacy_switches_unreviewed" not in i for i in items)
    assert LEGACY_REVIEW_HEADER not in resp.headers

    # 101.1: saving writes disabled_actions on WorkspaceToolConfig.
    saved = save_app_actions(
        "GMAIL",
        {"actions": ["GMAIL_SEND_EMAIL"], "disabled_actions": ["GMAIL_DELETE_EMAIL"]},
        ctx=_ctx(ws_id),
        db=db,
    )
    assert saved["disabled_count"] == 1
    assert saved["enabled_count"] == 1

    row = db.query(WorkspaceToolConfig).filter(
        WorkspaceToolConfig.workspace_id == ws_id,
        WorkspaceToolConfig.tool_id == "gmail",
    ).one()
    assert row.configuration == {DISABLED_ACTIONS_KEY: ["GMAIL_DELETE_EMAIL"]}

    resp2 = Response()
    items2 = app_actions("GMAIL", resp2, search=None, include_meta=False, limit=5000, offset=0, ctx=_ctx(ws_id), db=db)
    by_name = {i["name"]: i["enabled"] for i in items2}
    assert by_name == {"GMAIL_SEND_EMAIL": True, "GMAIL_DELETE_EMAIL": False}
    assert LEGACY_REVIEW_HEADER not in resp2.headers

    # Empty {} payload and invalid payloads are refused with 422 (never silently disable everything).
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_empty:
        save_app_actions("GMAIL", {}, ctx=_ctx(ws_id), db=db)
    assert exc_empty.value.status_code == 422

    with pytest.raises(HTTPException) as exc_bad:
        save_app_actions("GMAIL", {"disabled_actions": "not-a-list"}, ctx=_ctx(ws_id), db=db)
    assert exc_bad.value.status_code == 422

    # Legacy {"actions": [...]} payload converts accurately (including display-name / prefixed variants).
    db.query(ComposioActionCache).filter(ComposioActionCache.app_name == "GMAIL").delete()
    _seed_gmail_cache(db, action_name="SEND EMAIL", slug="send-email", display="Send email")
    _seed_gmail_cache(db, action_name="DELETE EMAIL", slug="delete-email", display="Delete email")
    legacy_save = save_app_actions("GMAIL", {"actions": ["GMAIL_SEND_EMAIL"]}, ctx=_ctx(ws_id), db=db)
    assert legacy_save["disabled_count"] == 1
    assert legacy_save["enabled_count"] == 1
    db.refresh(row)
    assert row.configuration == {DISABLED_ACTIONS_KEY: ["DELETE EMAIL"]}


def test_legacy_enabled_actions_shows_review_flag_and_enforces_nothing(isolated_db):
    db = isolated_db
    ws_id = _make_workspace(db)
    db.query(ComposioActionCache).filter(ComposioActionCache.app_name == "GMAIL").delete()
    _seed_gmail_cache(db, action_name="GMAIL_SEND_EMAIL", slug="gmail-send-email", display="Send email")
    _seed_gmail_cache(db, action_name="GMAIL_DELETE_EMAIL", slug="gmail-delete-email", display="Delete email")

    # Pre-PRD-318 row: only enabled_actions stored (empty or partial).
    db.add(WorkspaceToolConfig(
        workspace_id=ws_id,
        tool_id="gmail",
        display_name="GMAIL",
        enabled=True,
        configuration={LEGACY_ENABLED_ACTIONS_KEY: ["GMAIL_SEND_EMAIL"]},
    ))
    db.flush()

    # D4: nothing is disabled yet; UI gets legacy review flag and all switches shown on.
    assert disabled_actions_for_app(db, ws_id, "GMAIL") == set()
    resp = Response()
    items = app_actions("GMAIL", resp, search=None, include_meta=False, limit=5000, offset=0, ctx=_ctx(ws_id), db=db)
    assert resp.headers.get(LEGACY_REVIEW_HEADER) == "true"
    assert all(i["enabled"] is True for i in items)
    assert all(i.get("legacy_switches_unreviewed") is True for i in items)

    # include_meta=True exposes the legacy review flag even when cache returns 0 actions.
    resp_meta = Response()
    meta = app_actions("GMAIL", resp_meta, search="does-not-match", include_meta=True, limit=5000, offset=0, ctx=_ctx(ws_id), db=db)
    assert meta == {"actions": [], "legacy_switches_unreviewed": True, "disabled_actions": []}

    # Once saved via POST, legacy key is replaced by disabled_actions and banner clears.
    save_app_actions("GMAIL", {"disabled_actions": ["GMAIL_DELETE_EMAIL"]}, ctx=_ctx(ws_id), db=db)
    row = db.query(WorkspaceToolConfig).filter(
        WorkspaceToolConfig.workspace_id == ws_id,
        WorkspaceToolConfig.tool_id == "gmail",
    ).one()
    assert LEGACY_ENABLED_ACTIONS_KEY not in row.configuration
    assert row.configuration[DISABLED_ACTIONS_KEY] == ["GMAIL_DELETE_EMAIL"]
    resp_after = Response()
    items_after = app_actions("GMAIL", resp_after, search=None, include_meta=False, limit=5000, offset=0, ctx=_ctx(ws_id), db=db)
    assert LEGACY_REVIEW_HEADER not in resp_after.headers
    assert all("legacy_switches_unreviewed" not in i for i in items_after)


@pytest.mark.parametrize("stored_disabled", [
    "DELETE EMAIL",        # cached original_action (display name)
    "GMAIL_DELETE_EMAIL",  # reconstructed APP_... name
    "delete_email",        # requested unprefixed name
])
def test_executor_refuses_switched_off_action_by_all_three_names_and_allows_platform_jobs(isolated_db, stored_disabled):
    db = isolated_db
    ws_id = _make_workspace(db)
    agent = _make_agent(db, ws_id)
    db.query(ComposioActionCache).filter(ComposioActionCache.app_name == "GMAIL").delete()
    # Cache stores display name without prefix and prefixed slug so requested != original_action != rebuilt action_upper.
    _seed_gmail_cache(db, action_name="DELETE EMAIL", slug="gmail-delete-email", display="Delete email")
    db.add(WorkspaceToolConfig(
        workspace_id=ws_id,
        tool_id="gmail",
        display_name="GMAIL",
        enabled=True,
        configuration={DISABLED_ACTIONS_KEY: [stored_disabled]},
    ))
    db.flush()

    executor, fake_client = _mock_connected_executor(db)

    with patch("core.composio.gate.composio_disabled_reason", return_value=None), \
         patch("core.composio.tool_executor.composio_action_denial_async", return_value=None), \
         patch("core.composio.tool_executor.post_action_refusal", return_value=None), \
         patch("core.composio.entity_manager.EntityManager.get_connected_apps", return_value=["GMAIL"]), \
         patch.object(executor, "get_entity_for_workspace", return_value={"composio_entity_id": "ent-1"}):
        # 101.2: validate_feature_access itself is NOT where workspace switches live.
        assert executor.validate_feature_access(agent.id, "GMAIL_DELETE_EMAIL", app_name="GMAIL") is True

        # Agent call refused by EACH of the three action names (requested, original_action, rebuilt APP_...).
        for called_name in ("delete_email", "DELETE EMAIL", "GMAIL_DELETE_EMAIL"):
            refused = _run(executor.execute(
                action=called_name,
                params={},
                agent_id=agent.id,
                workspace_id=ws_id,
                app_name="GMAIL",
            ))
            assert refused["success"] is False, called_name
            assert refused["error_type"] == ACTION_DISABLED_ERROR_TYPE, called_name
            assert "Tools & Integrations" in refused["error"]
            assert "switched off for agents" in refused["error"]
        fake_client.execute_action.assert_not_called()

        # D5: platform job (skip_validation=True) still runs!
        allowed = _run(executor.execute(
            action="GMAIL_DELETE_EMAIL",
            params={},
            agent_id=agent.id,
            workspace_id=ws_id,
            app_name="GMAIL",
            skip_validation=True,
        ))
        assert allowed["success"] is True
        fake_client.execute_action.assert_called_once()


def test_single_action_tool_and_composio_execute_both_refuse_switched_off_action(isolated_db):
    db = isolated_db
    ws_id = _make_workspace(db)
    agent = _make_agent(db, ws_id)
    db.query(ComposioActionCache).filter(ComposioActionCache.app_name == "GMAIL").delete()
    _seed_gmail_cache(db, action_name="GMAIL_DELETE_EMAIL", slug="gmail-delete-email", display="Delete email")
    db.add(WorkspaceToolConfig(
        workspace_id=ws_id,
        tool_id="gmail",
        display_name="GMAIL",
        enabled=True,
        configuration={DISABLED_ACTIONS_KEY: ["GMAIL_DELETE_EMAIL"]},
    ))
    db.flush()

    comp_exec, fake_client = _mock_connected_executor(db)
    unified = UnifiedToolExecutor.__new__(UnifiedToolExecutor)
    unified.db = db
    unified.db_session = db
    from modules.tools.registry.tool_registry import ToolSpec

    comp_spec = ToolSpec(
        name="composio_GMAIL_DELETE_EMAIL",
        description="Delete email",
        category="communication",
        parameters={},
        executor_class="ComposioToolExecutor",
        executor_method="execute",
        metadata={"integration_type": "composio", "action": "GMAIL_DELETE_EMAIL"},
    )
    with patch("core.composio.gate.composio_disabled_reason", return_value=None), \
         patch("core.composio.tool_executor.composio_action_denial_async", return_value=None), \
         patch("core.composio.tool_executor.post_action_refusal", return_value=None), \
         patch("core.composio.entity_manager.EntityManager.get_connected_apps", return_value=["GMAIL"]), \
         patch.object(UnifiedToolExecutor, "composio_executor", new=property(lambda _self: comp_exec)):
        # Registry single-action tool path (_execute_composio_tool, no explicit app_name)
        r_registry_single = _run(unified._execute_composio_tool(
            comp_spec,
            {},
            agent.id,
            workspace_id=ws_id,
        ))
        # SDK per-action tool path (without app_name)
        r_single = _run(unified._execute_composio_execute(
            "GMAIL_DELETE_EMAIL",
            {"action": "GMAIL_DELETE_EMAIL", "params": {}},
            agent.id,
            workspace_id=ws_id,
        ))
        # Meta-tool composio_execute path
        r_meta = _run(unified._execute_composio_execute(
            "composio_execute",
            {"action": "GMAIL_DELETE_EMAIL", "params": {}, "app_name": "GMAIL"},
            agent.id,
            workspace_id=ws_id,
        ))

    assert r_registry_single["success"] is False and r_registry_single["error_type"] == ACTION_DISABLED_ERROR_TYPE
    assert r_single["success"] is False and r_single["error_type"] == ACTION_DISABLED_ERROR_TYPE
    assert r_meta["success"] is False and r_meta["error_type"] == ACTION_DISABLED_ERROR_TYPE
    fake_client.execute_action.assert_not_called()


def test_executor_fails_closed_when_disabled_actions_cannot_be_read(isolated_db):
    db = isolated_db
    ws_id = _make_workspace(db)
    agent = _make_agent(db, ws_id)
    db.query(ComposioActionCache).filter(ComposioActionCache.app_name == "GMAIL").delete()
    _seed_gmail_cache(db, action_name="GMAIL_SEND_EMAIL", slug="gmail-send-email", display="Send email")

    executor, fake_client = _mock_connected_executor(db)

    with patch("core.composio.gate.composio_disabled_reason", return_value=None), \
         patch("core.composio.tool_executor.composio_action_denial_async", return_value=None), \
         patch("core.composio.tool_executor.post_action_refusal", return_value=None), \
         patch("core.composio.entity_manager.EntityManager.get_connected_apps", return_value=["GMAIL"]), \
         patch("core.composio.workspace_action_switches.disabled_actions_for_app", side_effect=RuntimeError("db down")):
        res = _run(executor.execute(
            action="GMAIL_SEND_EMAIL",
            params={},
            agent_id=agent.id,
            workspace_id=ws_id,
            app_name="GMAIL",
        ))

    assert res["success"] is False
    assert res["error_type"] == ACTION_DISABLED_ERROR_TYPE
    fake_client.execute_action.assert_not_called()

    # Also fail closed when stored WorkspaceToolConfig.configuration is malformed in DB.
    db.add(WorkspaceToolConfig(
        workspace_id=ws_id,
        tool_id="gmail",
        display_name="GMAIL",
        enabled=True,
        configuration={DISABLED_ACTIONS_KEY: "corrupted-not-a-list"},
    ))
    db.flush()
    with patch("core.composio.gate.composio_disabled_reason", return_value=None), \
         patch("core.composio.tool_executor.composio_action_denial_async", return_value=None), \
         patch("core.composio.tool_executor.post_action_refusal", return_value=None), \
         patch("core.composio.entity_manager.EntityManager.get_connected_apps", return_value=["GMAIL"]):
        res_bad = _run(executor.execute(
            action="GMAIL_SEND_EMAIL",
            params={},
            agent_id=agent.id,
            workspace_id=ws_id,
            app_name="GMAIL",
        ))
    assert res_bad["success"] is False
    assert res_bad["error_type"] == ACTION_DISABLED_ERROR_TYPE
    fake_client.execute_action.assert_not_called()


def test_disabled_actions_omitted_from_all_model_offering_surfaces(isolated_db):
    db = isolated_db
    ws_id = _make_workspace(db)
    agent = _make_agent(db, ws_id)
    db.query(ComposioActionCache).filter(ComposioActionCache.app_name == "GMAIL").delete()
    _seed_gmail_cache(db, action_name="GMAIL_SEND_EMAIL", slug="gmail-send-email", display="Send email", desc="Send an email")
    _seed_gmail_cache(db, action_name="GMAIL_FETCH_EMAILS", slug="gmail-fetch-emails", display="Fetch emails", desc="Fetch inbox emails")
    db.add(WorkspaceToolConfig(
        workspace_id=ws_id,
        tool_id="gmail",
        display_name="GMAIL",
        enabled=True,
        configuration={DISABLED_ACTIONS_KEY: ["GMAIL_SEND_EMAIL"]},
    ))
    db.flush()

    # 1. ComposioToolService omits disabled actions (including multi-word app names without item['app_name']).
    db.add(WorkspaceToolConfig(
        workspace_id=ws_id,
        tool_id="composio_search",
        display_name="COMPOSIO_SEARCH",
        enabled=True,
        configuration={DISABLED_ACTIONS_KEY: ["COMPOSIO_SEARCH_NEWS"]},
    ))
    db.flush()
    fake_client = MagicMock()
    fake_client.get_action_schemas_by_name.return_value = [
        {"action_name": "GMAIL_SEND_EMAIL", "schema": {"type": "function", "function": {"name": "GMAIL_SEND_EMAIL"}}},
        {"action_name": "GMAIL_FETCH_EMAILS", "schema": {"type": "function", "function": {"name": "GMAIL_FETCH_EMAILS"}}},
        {"action_name": "COMPOSIO_SEARCH_NEWS", "schema": {"type": "function", "function": {"name": "COMPOSIO_SEARCH_NEWS"}}},
        {"action_name": "COMPOSIO_SEARCH_WEB", "schema": {"type": "function", "function": {"name": "COMPOSIO_SEARCH_WEB"}}},
    ]
    fake_client.search_actions_for_step.return_value = fake_client.get_action_schemas_by_name.return_value
    svc = ComposioToolService(db)
    with patch.object(svc, "_resolve_allowed_apps", return_value=["GMAIL", "COMPOSIO_SEARCH"]), \
         patch.object(svc, "_resolve_entity_id", return_value="ent-1"), \
         patch("modules.tools.services.composio_tool_service.get_composio_client", return_value=fake_client):
        res_exact = svc.get_tools_for_step(agent.id, ws_id, "Run GMAIL_SEND_EMAIL, GMAIL_FETCH_EMAILS, COMPOSIO_SEARCH_NEWS, COMPOSIO_SEARCH_WEB")
        res_search = svc.get_tools_for_step(agent.id, ws_id, "send email and search news")
    assert res_exact.action_set == {"GMAIL_FETCH_EMAILS", "COMPOSIO_SEARCH_WEB"}
    assert res_search.action_set == {"GMAIL_FETCH_EMAILS", "COMPOSIO_SEARCH_WEB"}

    # 2. ComposioHintService omits disabled actions from ALL tiers (Tier 1 capability, token_filtered, fallback, recipe).
    from modules.tools.capabilities.models import ComposioActionMetadata

    ComposioActionMetadata.__table__.create(bind=db.connection(), checkfirst=True)
    db.query(ComposioActionMetadata).filter(ComposioActionMetadata.app_id == "gmail").delete()
    db.add_all([
        ComposioActionMetadata(
            app_id="gmail", action_id="GMAIL_SEND_EMAIL", capabilities=["message.send"],
            intent_keywords=["send", "email"], destructive=False, classification_confidence=0.95,
        ),
        ComposioActionMetadata(
            app_id="gmail", action_id="GMAIL_FETCH_EMAILS", capabilities=["message.send"],
            intent_keywords=["fetch", "email"], destructive=False, classification_confidence=0.80,
        ),
    ])
    db.flush()
    hint_svc = ComposioHintService(db)
    with patch.object(hint_svc, "_resolve_allowed_apps", return_value=["GMAIL"]), \
         patch.object(hint_svc, "_enrich_params_from_sdk", return_value=None):
        h_cap = hint_svc.build_hints(agent.id, "send an email message", workspace_id=ws_id)
        with patch.object(hint_svc, "_capability_based_hints", return_value=False):
            h_token = hint_svc.build_hints(agent.id, "send email", workspace_id=ws_id)
            h_fallback = hint_svc.build_hints(agent.id, "zzzzzz", workspace_id=ws_id)
        h_recipe = hint_svc.build_hints(agent.id, "send fetch email", workspace_id=ws_id, recipe_mode=True)
    assert h_cap.strategy_used == "capability"
    for h in (h_cap, h_token, h_fallback, h_recipe):
        assert "GMAIL_SEND_EMAIL" not in h.matched_actions
        assert "GMAIL_SEND_EMAIL" not in "\n".join(h.hint_lines)

    # 2b. SDK enrichment must not re-introduce disabled actions into app_matches or param hints.
    sdk_client = MagicMock()
    sdk_client.get_app_actions.return_value = [
        {"name": "GMAIL_SEND_EMAIL", "parameters": {"properties": {"to": {"type": "string"}}}},
        {"name": "GMAIL_FETCH_EMAILS", "parameters": {"properties": {"query": {"type": "string"}}}},
        {"name": "GMAIL_LIST_LABELS", "parameters": {"properties": {}}},
    ]
    from core.composio import lookup_cache
    lookup_cache.APP_ACTIONS.clear()
    with patch.object(hint_svc, "_resolve_allowed_apps", return_value=["GMAIL"]), \
         patch("core.composio.client.get_composio_client", return_value=sdk_client):
        h_enriched = hint_svc.build_hints(agent.id, "send an email message", workspace_id=ws_id)
    assert "GMAIL_SEND_EMAIL" not in h_enriched.matched_actions
    assert "GMAIL_FETCH_EMAILS" in h_enriched.matched_actions
    assert "GMAIL_LIST_LABELS" in h_enriched.matched_actions

    # 3. tool_executor composio_action_not_mapped omits disabled actions from suggested_actions & auto-map.
    executor, _ = _mock_connected_executor(db)
    with patch("core.composio.gate.composio_disabled_reason", return_value=None), \
         patch("core.composio.tool_executor.composio_action_denial_async", return_value=None), \
         patch("core.composio.tool_executor.post_action_refusal", return_value=None), \
         patch("core.composio.entity_manager.EntityManager.get_connected_apps", return_value=["GMAIL"]):
        unmapped = _run(executor.execute(
            action="GMAIL_SEND_OUTBOUND_MSG",  # shares tokens with GMAIL_SEND_EMAIL, not close enough to GMAIL_FETCH_EMAILS
            params={},
            agent_id=agent.id,
            workspace_id=ws_id,
            app_name="GMAIL",
        ))
    assert unmapped["success"] is False
    assert unmapped["error_type"] == "composio_action_not_mapped"
    suggested_names = [s["action"] for s in (unmapped.get("data") or {}).get("suggested_actions", [])]
    assert "GMAIL_SEND_EMAIL" not in suggested_names

    # 4. tool_router composio_execute enriched description omits disabled actions.
    comp_spec = SimpleNamespace(
        name="composio_execute",
        description="Execute Composio action",
        to_openai_format=lambda: {"name": "composio_execute", "description": "Execute Composio action", "parameters": {}},
    )
    fake_registry = MagicMock()
    fake_registry.get_all_tools.return_value = [comp_spec]
    fake_registry.validate_tool_access.return_value = (True, "ok")
    with patch.object(tool_router_mod, "registry_get_tool_registry", return_value=fake_registry), \
         patch.object(tool_router_mod, "_offerable_candidates", side_effect=lambda c, _t: c), \
         patch("modules.tools.discovery.get_action_registry", side_effect=RuntimeError("skip platform")):
        tools_payload = tool_router_mod._get_tools_for_agent_core(
            agent_id=agent.id,
            session_used=db,
            workspace_id=ws_id,
            is_admin=False,
            is_super_admin=False,
            query=None,
            narrowing=(None, None, set()),
            trace_id="test",
            start_time=0.0,
        )
    comp_tool = next(t for t in tools_payload if t["function"]["name"] == "composio_execute")
    assert "GMAIL_FETCH_EMAILS" in comp_tool["function"]["description"]
    assert "GMAIL_SEND_EMAIL" not in comp_tool["function"]["description"]

    # 5. chatbot/service.py missing-params candidate suggestions omit disabled actions.
    from consumers.chatbot.service import StreamingChatService

    chat_svc = StreamingChatService.__new__(StreamingChatService)
    chat_svc.db = db
    chat_svc.workspace_id = ws_id
    followups: list[dict] = []
    with patch("core.composio.entity_manager.EntityManager.get_entity_by_workspace", return_value=None):
        chat_svc._build_composio_param_recovery(
            llm_messages=[{"role": "user", "content": "send fetch email"}],
            agent_runtime=SimpleNamespace(agent_id=agent.id),
            followup_system_messages=followups,
        )
    assert followups
    assert "GMAIL_SEND_EMAIL" not in followups[0]["content"]
    assert "GMAIL_FETCH_EMAILS" in followups[0]["content"]

    # Helper sanity check
    by_app = disabled_actions_by_app(db, ws_id, ["GMAIL"])
    assert is_action_disabled(by_app["GMAIL"], "GMAIL", "GMAIL_SEND_EMAIL") is True
    assert is_action_disabled(by_app["GMAIL"], "GMAIL", "GMAIL_FETCH_EMAILS") is False
