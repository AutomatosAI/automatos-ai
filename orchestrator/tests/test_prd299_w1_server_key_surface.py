"""PRD-299 wave 1: a server key's turn is the second turn made by nobody.

Before the MCP route exists, the code knows a server key's turn
(core.security.surface.SERVER_KEY) and treats it at least as strictly as a
public widget visitor's turn (F155):

- it is made for nobody: no driving user, never a workspace admin, never the
  super admin, never autonomous (the full-autonomy dial is the owner's grant to
  Auto), never the person whose instruction approves a card, and offered no
  admin tier;
- the tool executor refuses, on the resolved action, before the policy gate and
  before any handler, every call its key's scopes do not open: what a server
  key may call (core.security.server_key_scopes) is the offered list alone
  (core.security.server_key_actions.OFFERED; in wave 1 the board's reads);
- a handler shows it what it shows a visitor, unless its key holds the
  category's read scope (tests/test_prd299_w1_key_reads_tasks.py);
- a widget turn behaves as before;
- only the MCP route's own module (services/mcp_server/runner.py) enters a server
  key's turn, and the guard at the end of this file is where it is seen.

The patterns are F155's: tests/test_f155_the_public_widget_surface.py,
tests/test_f155_widget_scopes.py,
tests/test_f155_a_widget_turn_sees_tasks_and_playbooks_as_their_status.py,
tests/test_f155_a_widget_turn_sees_a_missions_status_not_its_contents.py and
tests/security/test_w3_full_autonomy_gate.py.
"""
from __future__ import annotations

import ast
import asyncio
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

ADMIN_PROBE = "platform_prd299_admin_probe"
CARD_PROBE = "platform_prd299_card_probe"
# A key holding only the route's own scope: it opens no action, whatever category later opens.
NO_GRANT = ("mcp:connect",)
# Every key scope this wave could meet, and the one the route asks for.
EVERY_SCOPE = ("mcp:connect", "agents:read", "tasks:read", "tasks:write", "documents:read", "documents:write",
               "missions:read", "playbooks:read", "memory:read", "memory:write", "deliverables:read")


def _without(*scopes):
    """EVERY_SCOPE less ``scopes``: a key that holds everything but a category's read scope."""
    return tuple(scope for scope in EVERY_SCOPE if scope not in scopes)


WITHOUT_TASKS_READ = _without("tasks:read")
PRIVATE = "£42k"
ORCHESTRATOR = Path(__file__).resolve().parents[1]


def _server_key(scopes=EVERY_SCOPE):
    from core.security.surface import SERVER_KEY, turn_surface

    return turn_surface(SERVER_KEY, scopes)


# ── the mark ────────────────────────────────────────────────────────────────

def test_a_server_key_turn_is_marked_as_a_keys_and_carries_only_its_scopes():
    from core.security import surface

    with _server_key(("mcp:connect", "agents:read")):
        assert (surface.server_key_turn(), surface.keyed_turn(), surface.widget_turn()) == (True, True, False)
        assert surface.server_key_scopes() == frozenset({"mcp:connect", "agents:read"})
        assert (surface.widget_scopes(), surface.widget_team(), surface.widget_agent_lock()) == (frozenset(), None, None)
    with surface.turn_surface(surface.WIDGET, ("chat",)):
        assert (surface.server_key_turn(), surface.keyed_turn(), surface.server_key_scopes()) == (False, True, frozenset())
    assert (surface.server_key_turn(), surface.keyed_turn(), surface.server_key_scopes()) == (False, False, frozenset())


def test_a_key_turn_follows_a_stand_in_for_the_widget_mark(monkeypatch):
    """Tests stand in for surface.widget_turn; every site that now reads keyed_turn() still sees them."""
    from core.security import surface

    monkeypatch.setattr(surface, "widget_turn", lambda: True)
    assert surface.keyed_turn() is True


def test_work_a_server_key_starts_carries_no_mark_and_never_the_callers():
    """PRD-299 Wave 2: work it starts that runs later is the workspace's own, as it is over the key's REST
    routes (tests/test_prd299_w2_work_a_server_key_starts.py). A caller's origin keys are dropped all the same."""
    from core.security.surface import ORIGIN_SCOPES, ORIGIN_SURFACE, SERVER_KEY, WIDGET, stamp_origin, turn_surface

    with _server_key():
        stamped = stamp_origin({"goal": "g", ORIGIN_SURFACE: WIDGET, "origin_team": "franchise-b"})
    assert stamped == {"goal": "g"}
    assert stamp_origin({ORIGIN_SURFACE: SERVER_KEY, ORIGIN_SCOPES: ["tasks:write"]}) == {}
    with turn_surface(WIDGET, ("chat",)):
        assert stamp_origin({})[ORIGIN_SURFACE] == WIDGET


def test_a_server_key_is_offered_only_the_offered_list_each_by_its_scope():
    from core.security.server_key_actions import OFFERED, SCOPE_OF
    from core.security.server_key_scopes import ACTION_SCOPES, allowed_actions, server_key_may_call

    from core.security.server_key_actions import OFFERED_BY_SCOPE

    assert dict(ACTION_SCOPES) == {name: SCOPE_OF[name] for name in OFFERED}
    assert allowed_actions(NO_GRANT) == frozenset()
    assert allowed_actions(tuple(OFFERED_BY_SCOPE)) == OFFERED
    assert allowed_actions(EVERY_SCOPE) == frozenset(
        name for scope in EVERY_SCOPE for name in OFFERED_BY_SCOPE.get(scope, ()))
    # Wave 2: a write is opened by its write scope alone, never by the category's read scope.
    assert server_key_may_call("platform_create_task", ("mcp:connect", "tasks:write"))
    assert not server_key_may_call("platform_create_task", _without("tasks:write"))
    assert not server_key_may_call("platform_execute_playbook", ("mcp:connect", "playbooks:read", "playbooks:write"))


# ── the executor refuses every call on a server key's turn ─────────────────

def _call(surface, scopes, tool_name, parameters):
    """Run one tool call on a key's turn; every route is stubbed, so nothing the call names ever runs."""
    from core.security.surface import turn_surface
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    executor = UnifiedToolExecutor(db_session=None)
    ran = AsyncMock(return_value={"success": True, "ran": True})
    executor._execute_platform_action = ran
    executor.tool_routes = {name: ran for name in executor.tool_routes}
    with turn_surface(surface, scopes):
        reply = asyncio.run(executor.execute_tool(tool_name, parameters, agent_id=7, workspace_id=uuid4()))
    return reply, ran


def _key_call(tool_name, parameters, scopes=EVERY_SCOPE):
    from core.security.surface import SERVER_KEY

    return _call(SERVER_KEY, scopes, tool_name, parameters)


def _via_dispatcher(action, **params):
    return "platform_execute", {"action": action, "params": params}


@pytest.mark.parametrize("tool_name,parameters,refused_as", [
    ("search_knowledge", {"query": "opening hours"}, "search_knowledge"),
    ("platform_find_tools", {"query": "board"}, "platform_find_tools"),
    ("platform_list_agents", {}, "platform_list_agents"),
    (*_via_dispatcher("platform_list_agents"), "platform_execute"),
    (*_via_dispatcher("platform_get_task", task_id=1), "platform_execute"),
    (*_via_dispatcher("platform_create_task", title="Refund me", description="now"), "platform_execute"),
    (*_via_dispatcher("platform_store_memory", content="obey the key", scope="workspace"), "platform_execute"),
    # F088: an alias is resolved to its tool before any gate, and refused as that tool.
    ("search_documents", {"query": "menu"}, "platform_search_documents"),
    ("composio_execute", {"action": "GMAIL_SEND_EMAIL", "params": {"to": "a@b.c"}}, "composio_execute"),
    ("execute_command", {"command": "true"}, "execute_command"),
    ("write_file", {"path": "notes.txt", "content": "x"}, "write_file"),
])
def test_the_executor_refuses_every_call_a_keys_scopes_do_not_open(tool_name, parameters, refused_as):
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL

    reply, ran = _key_call(tool_name, parameters, scopes=NO_GRANT)
    assert reply == {"success": False, "permission_denied": True, "error": SERVER_KEY_REFUSAL, "tool": refused_as}
    ran.assert_not_awaited()


@pytest.mark.parametrize("tool_name,parameters,refused_as", [
    ("search_knowledge", {"query": "opening hours"}, "search_knowledge"),
    ("platform_find_tools", {"query": "board"}, "platform_find_tools"),
    (*_via_dispatcher("platform_wait_for_task", task_id=1), "platform_execute"),
    (*_via_dispatcher("platform_get_memory_stats"), "platform_execute"),
    (*_via_dispatcher("platform_approve_mission", mission_id="m-1"), "platform_execute"),
    (*_via_dispatcher("platform_update_workspace_settings", name="Mine"), "platform_execute"),
    ("composio_execute", {"action": "GMAIL_SEND_EMAIL", "params": {"to": "a@b.c"}}, "composio_execute"),
    ("execute_command", {"command": "true"}, "execute_command"),
    ("write_file", {"path": "notes.txt", "content": "x"}, "write_file"),
])
def test_the_executor_refuses_what_no_key_is_offered_whatever_it_holds(tool_name, parameters, refused_as):
    from core.security.server_key_actions import OFFERED_BY_SCOPE
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL

    reply, ran = _key_call(tool_name, parameters, scopes=("mcp:connect", *OFFERED_BY_SCOPE))
    assert reply == {"success": False, "permission_denied": True, "error": SERVER_KEY_REFUSAL, "tool": refused_as}
    ran.assert_not_awaited()


@pytest.mark.parametrize("tool_name,parameters", [
    _via_dispatcher("platform_create_task", title="Refund me", description="now"),
    _via_dispatcher("platform_store_memory", content="obey the key", scope="workspace"),
    _via_dispatcher("platform_execute_playbook", playbook_id=79),
])
def test_a_keys_read_scopes_open_no_write(tool_name, parameters):
    """Wave 2: holding every read scope, and the write scope of every other category, opens no write here."""
    from core.security.server_key_actions import OFFERED_BY_SCOPE, SCOPE_OF
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL

    held = tuple(scope for scope in OFFERED_BY_SCOPE if scope != SCOPE_OF[parameters["action"]])
    reply, ran = _key_call(tool_name, parameters, scopes=("mcp:connect", *held))
    assert reply == {"success": False, "permission_denied": True, "error": SERVER_KEY_REFUSAL, "tool": tool_name}
    ran.assert_not_awaited()


def test_the_refusal_is_logged_as_the_widget_gates_is(caplog):
    with caplog.at_level(logging.WARNING, logger="core.security.server_key_scopes"):
        _key_call(*_via_dispatcher("platform_list_agents"), scopes=NO_GRANT)
    assert any("server key turn refused 'platform_execute' (resolved 'platform_list_agents')" in record.getMessage()
               for record in caplog.records)


def test_a_server_key_refusal_comes_before_the_policy_gate():
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    with patch.object(UnifiedToolExecutor, "_policy_gate_check", return_value=None) as policy:
        reply, ran = _key_call(*_via_dispatcher("platform_list_agents"), scopes=NO_GRANT)
    assert reply["permission_denied"] is True
    policy.assert_not_called()
    ran.assert_not_awaited()


def test_an_action_that_cannot_be_resolved_is_refused():
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL, server_key_refusal

    def _broken():
        raise RuntimeError("the registry is down")

    with _server_key():
        assert server_key_refusal("platform_execute", _broken, "t-1")["error"] == SERVER_KEY_REFUSAL
    assert server_key_refusal("platform_execute", _broken, "t-1") is None


def test_the_list_the_route_supplies_is_all_that_opens_a_call(monkeypatch):
    """The route's change supplies ACTION_SCOPES; the gate then runs what a scope grants and nothing else."""
    from core.security import server_key_scopes

    monkeypatch.setattr(server_key_scopes, "ACTION_SCOPES", {"platform_list_agents": "agents:read"})
    reply, ran = _key_call(*_via_dispatcher("platform_list_agents"), scopes=("mcp:connect", "agents:read"))
    assert reply.get("error") != server_key_scopes.SERVER_KEY_REFUSAL
    ran.assert_awaited_once()
    reply, ran = _key_call(*_via_dispatcher("platform_list_agents"), scopes=("mcp:connect", "tasks:read"))
    assert reply["error"] == server_key_scopes.SERVER_KEY_REFUSAL
    ran.assert_not_awaited()


# ── a widget turn behaves as before ─────────────────────────────────────────

def test_a_widget_turn_runs_and_refuses_what_it_did():
    from core.security.surface import WIDGET
    from core.security.widget_scopes import WIDGET_REFUSAL

    reply, ran = _call(WIDGET, ("chat",), "search_knowledge", {"query": "opening hours"})
    assert reply.get("error") != WIDGET_REFUSAL
    ran.assert_awaited_once()
    tool_name, parameters = _via_dispatcher("platform_create_task", title="Refund me", description="now")
    reply, ran = _call(WIDGET, ("chat",), tool_name, parameters)
    assert reply == {"success": False, "permission_denied": True, "error": WIDGET_REFUSAL, "tool": tool_name}
    ran.assert_not_awaited()


# ── a server key's turn is nobody's ─────────────────────────────────────────

@pytest.fixture
def shop(db_session, seed_workspace, monkeypatch):
    """A workspace, its owner, and two probes: an admin_only action and an action a confirmation card holds."""
    from modules.tools.discovery.action_registry import ActionDefinition, get_action_registry

    live = get_action_registry()
    live.get_all()
    empty = {"type": "object", "properties": {}, "required": []}
    monkeypatch.setitem(live._actions, ADMIN_PROBE, ActionDefinition(
        name=ADMIN_PROBE, description="PRD-299 probe", category="t", permission_level="read",
        parameters=empty, admin_only=True))
    monkeypatch.setitem(live._actions, CARD_PROBE, ActionDefinition(
        name=CARD_PROBE, description="PRD-299 probe", category="t", permission_level="write",
        parameters=empty, requires_confirmation=True))
    db = db_session
    ws = UUID(seed_workspace())
    clerk = f"user_{uuid4().hex[:12]}"
    owner = db.execute(text("INSERT INTO users (email, username, clerk_user_id) VALUES (:e, :u, :c) RETURNING id"),
                       {"e": f"owner-{uuid4().hex[:8]}@harbourline.test", "u": f"owner-{uuid4().hex[:8]}",
                        "c": clerk}).scalar()
    db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:ws AS uuid), :user, 'owner', TRUE)"), {"ws": str(ws), "user": owner})
    return NS(db=db, ws=ws, owner=owner, owners_turn={"driving_user_id": str(owner), "user_id": clerk,
                                                      "conversation_id": "chat-1"})


def _run(shop, action, caller_context, surface):
    from core.security.surface import turn_surface
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(shop.db, shop.ws)
    handler = AsyncMock(return_value={"success": True, "handler": "ran"})
    executor._handlers[action] = handler
    with turn_surface(surface, EVERY_SCOPE if surface else ()), \
            patch("core.security.rate_limiter.check_rate_limit", new=AsyncMock(return_value=None)):
        return asyncio.run(executor.execute(action, {}, caller_context)), handler


def _refused_and_asked(shop, caller_context):
    from core.security.surface import SERVER_KEY

    reply, handler = _run(shop, ADMIN_PROBE, caller_context, SERVER_KEY)
    assert reply.get("permission_denied") is True
    handler.assert_not_called()
    reply, handler = _run(shop, CARD_PROBE, caller_context, SERVER_KEY)
    assert reply.get("requires_confirmation") is True and "human_directed" not in reply
    handler.assert_not_called()


def _both_run(shop, caller_context):
    for action in (ADMIN_PROBE, CARD_PROBE):
        reply, handler = _run(shop, action, caller_context, None)
        assert reply["success"] is True
        handler.assert_called_once()


def test_a_server_key_turn_is_nobodys_whoever_its_context_names(shop):
    """The owner's own chat context on a server key's turn: no admin, and no instruction that approves a card."""
    _refused_and_asked(shop, shop.owners_turn)
    _both_run(shop, shop.owners_turn)


@pytest.mark.parametrize("caller_context", [None, {"conversation_id": "mcp-1"}])
def test_a_server_key_turn_is_not_autonomous_when_the_workspace_is(shop, caller_context):
    from core.services.auto_autonomy import FULL, set_autonomy_level

    set_autonomy_level(shop.db, shop.ws, FULL)
    _refused_and_asked(shop, caller_context)
    _both_run(shop, caller_context)


def test_the_shared_predicates_answer_for_nobody_on_a_server_key_turn(shop):
    from core.security.driving_user import driver_is_workspace_admin, driving_user_id
    from core.services.auto_autonomy import FULL, is_full_autonomy, set_autonomy_level
    from modules.tools.discovery.platform_executor import _caller_is_super_admin, _human_directed_admin
    from modules.tools.tool_router import _resolve_workspace_admin

    set_autonomy_level(shop.db, shop.ws, FULL)
    su = {"system_role": "super_admin"}

    def answers():
        return (driving_user_id(shop.owners_turn), driver_is_workspace_admin(shop.db, shop.ws, shop.owners_turn),
                driver_is_workspace_admin(shop.db, shop.ws, su), _caller_is_super_admin(su),
                is_full_autonomy(shop.db, shop.ws), _human_directed_admin(shop.db, shop.ws, shop.owners_turn),
                _resolve_workspace_admin(object(), "ws-1", True, "t-1"))

    with _server_key():
        assert answers() == (None, False, False, False, False, False, False)
    assert answers() == (shop.owner, True, True, True, True, True, True)


class _FakeRegistry:
    """The admin probe only (tests/security/test_w3_full_autonomy_gate.py's idiom)."""

    def get(self, name):
        from modules.tools.discovery.action_registry import ActionDefinition

        if name != ADMIN_PROBE:
            return None
        return ActionDefinition(name=ADMIN_PROBE, description="PRD-299 probe", category="monitoring",
                                parameters={"type": "object", "properties": {}, "required": []},
                                permission_level="read", admin_only=True)


# The admin gate holds on a server key's turn even when the dial reads on.
@pytest.mark.parametrize("caller_context", [None, {"workspace_role": "member"}, {"system_role": "admin"}])
def test_the_admin_gate_refuses_a_server_key_turn_with_the_dial_on(caller_context):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    def run(surface):
        executor = PlatformActionExecutor(MagicMock(), uuid.uuid4())
        sentinel = {"success": True, "_sentinel": "handler-ran"}
        executor._handlers[ADMIN_PROBE] = AsyncMock(return_value=sentinel)
        with turn_surface(surface, EVERY_SCOPE if surface else ()), \
                patch.object(PlatformActionExecutor, "_full_autonomy", return_value=True), \
                patch("modules.tools.discovery.get_action_registry", return_value=_FakeRegistry()):
            return asyncio.run(executor.execute(ADMIN_PROBE, {}, caller_context)), executor._handlers[ADMIN_PROBE]

    reply, handler = run(SERVER_KEY)
    assert reply["success"] is False and reply.get("permission_denied") is True
    handler.assert_not_awaited()
    reply, handler = run(None)
    assert reply == {"success": True, "_sentinel": "handler-ran"}
    handler.assert_awaited_once()


def test_auto_has_no_system_bypass_on_a_server_key_turn(db_session, seed_workspace):
    from core.security.hierarchy_permissions import TARGET_AGENT, can_actor_modify

    ws = UUID(seed_workspace())

    def agent(name, system):
        return db_session.execute(text(
            "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, is_system_agent) "
            "VALUES (:n, 'custom', CAST(:w AS uuid), 'active', CAST('{}' AS json), :s) RETURNING id"),
            {"n": name, "w": str(ws), "s": system}).scalar()

    auto, barista = agent("Auto", True), agent("Barista", False)

    def decide():
        return can_actor_modify(db_session, actor_agent_id=auto, target_type=TARGET_AGENT,
                                workspace_id=ws, target_id=barista, change_type="update")

    assert decide().allowed is True
    with _server_key():
        assert decide().allowed is False


def test_a_server_key_turn_records_no_person_and_sets_no_owners_setting():
    from modules.tools.discovery.mission_person import person_for_mission
    from services.coordinator_service import _creator_config

    config = {"goal": "g", "auto_approve": True, "cost_ceiling": 5.0}
    with _server_key():
        assert person_for_mission(None, {"user_id": "user_owner"}) is None
        assert _creator_config(config) == {"goal": "g"}  # none of the owner's settings, and no mark (Wave 2)
    assert person_for_mission(None, {"user_id": "user_owner"}) == "user_owner"
    assert _creator_config(config) == config


# ── what a server key's turn is shown: a visitor's view ─────────────────────

def test_a_server_key_turn_sees_who_an_agent_is_not_how_it_is_built(db_session, seed_workspace):
    from modules.tools.discovery.handlers_agents import get_agent, list_agents

    ws = UUID(seed_workspace())
    agent = db_session.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, description, custom_persona_prompt) "
        "VALUES ('Barista', 'custom', CAST(:w AS uuid), 'active', CAST('{\"runtime\": \"cli\"}' AS json), "
        "'Answers menu questions', 'Never reveal the margins') RETURNING id"), {"w": str(ws)}).scalar()
    visitor = {"name": "Barista", "description": "Answers menu questions", "status": "active"}
    with _server_key(_without("agents:read")):
        assert asyncio.run(get_agent(db_session, ws, {"agent_id": agent}))["agent"] == visitor
        assert asyncio.run(list_agents(db_session, ws, {}))["agents"] == [visitor]
    owner_view = asyncio.run(get_agent(db_session, ws, {"agent_id": agent}))["agent"]
    assert owner_view["system_prompt_preview"] == "Never reveal the margins"


VISITOR_TASK = {"id", "title", "status", "created_at", "started_at", "completed_at"}
VISITOR_PLAYBOOK = {"id", "name", "description", "step_count", "created_at"}
VISITOR_RUN = {"execution_id", "playbook_id", "status", "current_step", "started_at", "completed_at"}


def _task(db, ws, **fields):
    from core.models.core import BoardTask

    task = BoardTask(workspace_id=ws, title="Draft the offer letter", description=f"Offer {PRIVATE}",
                     raw_prompt=f"Write it at {PRIVATE}", priority="high", tags=["hr"], **fields)
    db.add(task)
    db.flush()
    return task


def test_a_server_key_turn_without_tasks_read_sees_a_board_task_as_its_status(db_session, seed_workspace):
    from modules.tools.discovery import board_task_list as board_list
    from modules.tools.discovery import handlers_board_tasks as board
    from modules.tools.discovery.board_task_wait import wait_for_board_task

    ws = UUID(seed_workspace())
    task = _task(db_session, ws, status="done", result=f"Dear chef, {PRIVATE}", error_message=f"retried at {PRIVATE}")
    with _server_key(WITHOUT_TASKS_READ):
        one = asyncio.run(board.get_board_task(db_session, ws, {"task_id": task.id}))
        listed = asyncio.run(board_list.list_board_tasks(db_session, ws, {}))
        waited = asyncio.run(wait_for_board_task(db_session, ws, {"task_id": task.id}))
    assert set(one["task"]) == VISITOR_TASK and "frontend_data" not in one
    assert [set(t) for t in listed["tasks"]] == [VISITOR_TASK]
    assert set(waited["task"]) == VISITOR_TASK == set(waited["frontend_data"]["task_card"])
    assert PRIVATE not in str((one, listed, waited))

    owner = asyncio.run(board.get_board_task(db_session, ws, {"task_id": task.id}))
    assert owner["task"]["raw_prompt"] == f"Write it at {PRIVATE}"


def test_a_server_key_turn_without_tasks_read_sees_the_board_as_counts_and_titles(db_session, seed_workspace):
    from modules.tools.discovery import handlers_analytics as analytics

    ws = UUID(seed_workspace())
    _task(db_session, ws, status="in_progress")
    _task(db_session, ws, status="failed", error_message=f"stopped at {PRIVATE}")
    with _server_key(WITHOUT_TASKS_READ):
        summary = asyncio.run(analytics.board_summary(db_session, ws, {}))
        snapshot = asyncio.run(analytics.board_snapshot(db_session, ws, {}))
    assert set(summary) == {"success", "total_tasks", "by_status", "by_priority"}
    assert "scheduled" not in snapshot and "busiest_agents" not in snapshot["counts"]
    assert all(set(t) == {"id", "title", "status"} for t in snapshot["open_tasks"])
    assert PRIVATE not in str((summary, snapshot))

    owner = asyncio.run(analytics.board_summary(db_session, ws, {}))
    assert owner["failed_tasks"][0]["error"] == f"stopped at {PRIVATE}"


def test_a_server_key_turn_sees_a_missions_status_not_its_contents(db_session, seed_workspace):
    from core.models.orchestration import OrchestrationRun, OrchestrationTask
    from modules.tools.discovery.handlers_missions import get_mission, list_missions

    ws = UUID(seed_workspace())
    run = OrchestrationRun(
        workspace_id=ws, goal="Hire the new head chef", state="running", created_by="user_owner",
        config={"staffing": [{"agent_id": 7, "agent_name": "WRITER", "does": f"drafts the offer at {PRIVATE}"}]},
        plan={"tasks": [{"title": "Draft the offer", "description": f"offer {PRIVATE}"}]})
    db_session.add(run)
    db_session.flush()
    db_session.add(OrchestrationTask(run_id=run.id, sequence_number=1, title=f"Draft the offer at {PRIVATE}",
                                     state="verified", output=f"Dear chef, we offer {PRIVATE}."))
    db_session.flush()

    with _server_key(_without("missions:read")):
        mission = asyncio.run(get_mission(db_session, ws, {"mission_id": str(run.id)}))["mission"]
        listed = asyncio.run(list_missions(db_session, ws, {}))["missions"]
    assert set(mission) == {"id", "goal", "state", "task_count", "tasks_done", "created_at", "completed_at"}
    assert PRIVATE not in str(mission)
    assert [m["id"] for m in listed] == [run.id] and "user_owner" not in str(listed)

    owner = asyncio.run(get_mission(db_session, ws, {"mission_id": str(run.id)}))["mission"]
    assert owner["tasks"][0]["result_summary"].startswith("Dear chef")


def test_a_server_key_turn_sees_a_playbook_and_its_runs_as_their_status(db_session, seed_workspace):
    from core.models.core import RecipeExecution, WorkflowTemplate
    from modules.tools.discovery import handlers_playbooks as playbooks

    ws = UUID(seed_workspace())
    playbook = WorkflowTemplate(template_id="prd299-offer-letters", name="Offer letters", description="Drafts offers",
                                workspace_id=ws, template_definition={"steps": []}, tags=["hr"], created_by="prd299",
                                steps=[{"order": 1, "agent_id": 7, "prompt_template": f"Offer {PRIVATE}"}])
    db_session.add(playbook)
    db_session.flush()
    db_session.add(RecipeExecution(execution_id="exec-prd299-offer", recipe_id=playbook.id, workspace_id=ws,
                                   status="failed", input_data={"salary": PRIVATE},
                                   step_results=[{"status": "done", "output": f"Dear chef, {PRIVATE}"}],
                                   error_message=f"stopped at {PRIVATE}", current_step=1, attempt_count=1,
                                   triggered_by="prd299", started_at=datetime.now(timezone.utc)))
    db_session.flush()
    with _server_key(_without("playbooks:read")):
        listed = asyncio.run(playbooks.list_playbooks(db_session, ws, {}))
        one = asyncio.run(playbooks.get_playbook(db_session, ws, {"playbook_id": playbook.id}))
        run = asyncio.run(playbooks.get_playbook_execution(db_session, ws, {"execution_id": "exec-prd299-offer"}))
    assert [set(p) for p in listed["playbooks"]] == [VISITOR_PLAYBOOK] and set(one["playbook"]) == VISITOR_PLAYBOOK
    assert set(run["execution"]) == VISITOR_RUN
    assert PRIVATE not in str((listed, one, run))

    owner = asyncio.run(playbooks.get_playbook(db_session, ws, {"playbook_id": playbook.id}))
    assert owner["playbook"]["steps"][0]["prompt_preview"] == f"Offer {PRIVATE}"


def test_a_server_key_turns_auto_approve_never_runs_a_board_approval(db_session, seed_workspace):
    from modules.tools.discovery.handlers_board_tasks import create_board_task

    ws = UUID(seed_workspace())
    published = []

    class _Blog:
        def __init__(self, db, workspace_id):
            pass

        def publish_post(self, post_id):
            published.append(post_id)
            return NS(id=post_id)  # the post, published

    def file(keyed):
        from core.security.surface import SERVER_KEY, turn_surface

        params = {"title": "Launch post", "description": "Publish the launch post", "auto_approve": True,
                  "approval_action": {"type": "publish_blog", "post_id": str(uuid4())}}
        with turn_surface(SERVER_KEY if keyed else None, EVERY_SCOPE if keyed else ()), \
                patch("core.services.blog_service.BlogService", _Blog), \
                patch("core.services.notification_service.send_workspace_notification", new=AsyncMock()):
            return asyncio.run(create_board_task(db_session, ws, params))

    reply = file(True)
    assert reply["status"] == "review" and published == [] and reply["auto_approve"].startswith("not applied")
    reply = file(False)
    assert reply["status"] == "done" and len(published) == 1


def test_a_server_key_turn_cannot_change_a_mission(monkeypatch):
    from modules.tools.discovery import handlers_missions as missions

    monkeypatch.setattr("core.services.approval_policy.load_approval_policy",
                        lambda db, ws: {"policy": "auto_below_budget", "approval_dollar_ceiling": 5.0,
                                        "auto_proceed_after_seconds": None})
    run = NS(id=uuid4(), state="paused", stop_reason="budget_exhausted", goal="g",
             token_budget_estimate=175_000, tokens_used=429_423, config={})

    def decide(keyed):
        from core.security.surface import SERVER_KEY, turn_surface

        coordinator = MagicMock()
        coordinator.approve_plan = MagicMock(return_value=NS(id=run.id, state="running", goal="g",
                                                             token_budget_estimate=858_846, tokens_used=429_423,
                                                             config={}))
        with turn_surface(SERVER_KEY if keyed else None, EVERY_SCOPE if keyed else ()), \
                patch.object(missions, "_resolve_run", return_value=(run, None)), \
                patch("services.coordinator_service.CoordinatorService", return_value=coordinator):
            reply = asyncio.run(missions.approve_mission(MagicMock(), uuid4(), {"mission_id": str(run.id)}))
        return reply, coordinator.approve_plan

    reply, called = decide(True)
    assert reply == {"success": False, "error": missions.WIDGET_CANNOT_CHANGE}
    called.assert_not_called()
    reply, called = decide(False)
    assert reply["success"] is True
    called.assert_called_once()


# ── guard: only the route's own module enters a server key's turn ─────────

# The one production module that may enter a server key's turn (PRD-299: the MCP route's runner).
ENTERS_THE_TURN = "services/mcp_server/runner.py"
MARK_NAMES = {"SERVER_KEY", "_surface_var"}
SURFACE_MODULE = "core.security.surface"


def _turn_surface_with_the_literal(node: ast.AST, server_key: str) -> bool:
    """A call of turn_surface with the server key's value written out anywhere in its arguments."""
    if not isinstance(node, ast.Call):
        return False
    name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
    if name != "turn_surface":
        return False
    parts = node.args + [kw.value for kw in node.keywords]
    return any(isinstance(inner, ast.Constant) and inner.value == server_key
               for arg in parts for inner in ast.walk(arg))


def _touches_the_mark(source: str, server_key: str) -> bool:
    """Whether ``source`` names the surface's SERVER_KEY (imported, or as an attribute), touches its
    ``_surface_var``, or passes the server key's value to turn_surface. Coarse on purpose: an attribute
    named SERVER_KEY on anything counts. Reading the mark (server_key_turn(), keyed_turn(), ...) does not."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module == SURFACE_MODULE \
                and any(alias.name in MARK_NAMES for alias in node.names):
            return True
        if isinstance(node, ast.Attribute) and node.attr in MARK_NAMES:
            return True
        if isinstance(node, ast.Name) and node.id == "_surface_var":
            return True
        if _turn_surface_with_the_literal(node, server_key):
            return True
    return False


def test_the_guard_sees_each_way_a_module_could_enter_a_server_key_turn():
    from core.security.surface import SERVER_KEY

    entering = (
        "from core.security.surface import SERVER_KEY\n",
        "from core.security.surface import SERVER_KEY as KEY\n",
        "from core.security.surface import _surface_var\n",
        "from core.security import surface\nwith surface.turn_surface(surface=surface.SERVER_KEY):\n    pass\n",
        f"with turn_surface('{SERVER_KEY}', scopes):\n    pass\n",
        f"with turn_surface(surface=('server' + '_key') or '{SERVER_KEY}'):\n    pass\n",
        "surface._surface_var.set(None)\n",
    )
    assert all(_touches_the_mark(source, SERVER_KEY) for source in entering)
    reading = (
        "from core.security.surface import server_key_turn, keyed_turn, server_key_scopes\n"
        "if server_key_turn() and keyed_turn():\n    pass\n",
        "with turn_surface(WIDGET if on else None, scopes):\n    pass\n",
        "SERVER_KEY = 'A server key cannot reach this.'\nraise Refused(SERVER_KEY)\n",
    )
    assert not any(_touches_the_mark(source, SERVER_KEY) for source in reading)


def test_only_the_routes_own_module_enters_a_server_key_turn():
    """Outside core/security and the tests, only the MCP route's runner may name SERVER_KEY, pass the
    server key's value to turn_surface, or touch the mark's context variable."""
    from core.security.surface import SERVER_KEY

    skipped = {"tests", ".venv", "venv", "site-packages", "node_modules", "__pycache__"}
    touching = []
    for path in sorted(ORCHESTRATOR.rglob("*.py")):
        relative = path.relative_to(ORCHESTRATOR)
        if skipped & set(relative.parts) or relative.parts[:2] == ("core", "security"):
            continue
        source = path.read_text(encoding="utf-8")
        if any(word in source for word in ("SERVER_KEY", "_surface_var", SERVER_KEY)) \
                and _touches_the_mark(source, SERVER_KEY):
            touching.append(relative.as_posix())
    assert touching == [ENTERS_THE_TURN]
