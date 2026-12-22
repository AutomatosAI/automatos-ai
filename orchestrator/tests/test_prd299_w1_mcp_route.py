"""PRD-299 US-101, US-102, US-104: POST /api/v1/mcp, Automatos over MCP for a server key.

- **US-101.** Off by default (404). On, it answers initialize (echoing a supported protocol version, else
  the newest, which the MCP-Protocol-Version header names), notifications (202), ping, tools/list and
  tools/call over one JSON answer, with no session id; a GET is 405. Only a server key holding
  mcp:connect passes. The route is in the committed route manifest and classified by the authz sweep.
- **US-102.** tools/list: the route's short list of actions the key may call (D8,
  tests/test_prd299_mcp_default_list.py), then find_action and run_action, in a fixed order and the same
  bytes each time; ``?tools=all`` lists every action it may call; a key that may call nothing is listed
  nothing. Each tool's hints match its registry entry. Admin, super-admin and excluded actions are never
  listed, found or run.
- **US-104.** A key's call runs on the key's turn, made by no agent and for no person: its log row names
  no user and records nothing as directed by a person, and it is never kept as a tool outcome Auto recalls
  or as a tool gap. A read may only read (core/read_only_call.py).
- **Bounds.** A body past the route's cap is 413, counted as it arrives; a call's arguments and run_action's
  action name are bounded before anything runs; one key holds a share of the route's slots at most.

The patterns are tests/test_prd245_session_tools.py (the wire), tests/test_afp_w5b_product_workspaces.py
(a TestClient on one router with real keys) and tests/test_prd299_w1_server_key_surface.py (probes in the
live registry, the executor's gate).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from core.security.server_key_actions import OFFERED, OFFERED_TASKS, SCOPE_OF
from core.security.server_key_excluded import EXCLUDED
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.mcp_server.caller import KEY_INSTRUCTIONS, UNKNOWN_TOOL
from tests.helpers_prd299 import (
    PROTOCOL_VERSION,
    ROUTE,
    call_tool,
    drop_workspace,
    initialize,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    rpc,
    tool_text,
)

BOARD = ("mcp:connect", "tasks:read")
EVERY_OPENED_SCOPE = ("mcp:connect",) + tuple(sorted(set(SCOPE_OF.values())))
ADMIN_PROBE = "platform_prd299_route_admin_probe"
SU_PROBE = "platform_prd299_route_su_probe"
ORCHESTRATOR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = make_workspace(new_session, "prd299-route")
    yield ws
    drop_workspace(new_session, ws)


@pytest.fixture
def client(monkeypatch):
    return route_client(monkeypatch)


@pytest.fixture
def board_key(new_session, workspace):
    return mint_server_key(new_session, workspace, BOARD)


# ── US-101: the route ───────────────────────────────────────────────────────

def test_the_route_is_off_by_default_and_then_answers_404(new_session, workspace, client, monkeypatch):
    from config import Config, config

    if "MCP_SERVER_ENABLED" not in os.environ:
        assert Config.MCP_SERVER_ENABLED is False
    key = mint_server_key(new_session, workspace, BOARD)
    monkeypatch.setattr(config, "MCP_SERVER_ENABLED", False)
    assert rpc(client, key["key"], "ping").status_code == 404
    assert rpc(client, None, "ping").status_code == 404


def test_initialize_echoes_a_supported_version_else_the_newest(client, board_key):
    assert initialize(client, board_key["key"], "2025-06-18")["protocolVersion"] == "2025-06-18"
    answer = initialize(client, board_key["key"], "2099-01-01")
    assert answer["protocolVersion"] == PROTOCOL_VERSION == "2025-11-25"
    assert answer["serverInfo"]["name"] == "automatos" and answer["instructions"] == KEY_INSTRUCTIONS
    assert answer["capabilities"] == {"tools": {"listChanged": False}}
    reply = rpc(client, board_key["key"], "initialize", {"protocolVersion": "2025-11-25"})
    assert reply.headers["MCP-Protocol-Version"] == "2025-11-25"
    assert "mcp-session-id" not in {name.lower() for name in reply.headers}


def test_a_notification_is_202_ping_answers_and_a_get_is_405(client, board_key):
    assert rpc(client, board_key["key"], "notifications/initialized", rpc_id=None).status_code == 202
    assert rpc(client, board_key["key"], "ping").json() == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert client.get(ROUTE, headers={"Authorization": f"Bearer {board_key['key']}"}).status_code == 405


def test_a_body_that_is_not_json_is_a_parse_error(client, board_key):
    reply = client.post(ROUTE, content=b"{not json", headers={"Authorization": f"Bearer {board_key['key']}",
                                                               "Content-Type": "application/json"})
    assert reply.json() == {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "invalid JSON"}}


def test_only_a_server_key_with_mcp_connect_reaches_the_route(new_session, workspace, client):
    no_connect = mint_server_key(new_session, workspace, ("tasks:read",))
    publishable = mint_server_key(new_session, workspace, BOARD, key_type="public")
    persons_token = "a-persons-session"
    assert [rpc(client, token, "ping").status_code
            for token in (no_connect["key"], publishable["key"], persons_token, None)] == [403, 403, 403, 401]


def test_the_route_is_mounted_manifested_and_classified_as_its_own_auth():
    from core.auth.server_key_gate import KEY_SCOPE_MARKER_ATTR
    from router_manifest import MANIFEST_ROUTERS
    from tests.test_p2w2_authz_boundary_sweep import OWN_AUTH_ROUTES

    manifest = json.loads((ORCHESTRATOR / "reports" / "route-manifest.json").read_text())
    assert {"method": "POST", "path": ROUTE} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])
    assert any(spec.module == "api.mcp_server" and not spec.optional for spec in MANIFEST_ROUTERS)
    assert ("POST", ROUTE) in OWN_AUTH_ROUTES

    import api.mcp_server as route

    [endpoint] = [r for r in route.router.routes if getattr(r, "path", None) == ROUTE]
    assert endpoint.methods == {"POST"}
    marks = [getattr(d.call, KEY_SCOPE_MARKER_ATTR, None) for d in endpoint.dependant.dependencies]
    assert marks == ["mcp:connect"]


# ── US-102: what a key is listed ────────────────────────────────────────────

def test_tools_list_is_the_short_list_then_the_routes_own_and_the_same_bytes(client, board_key):
    first = rpc(client, board_key["key"], "tools/list")
    assert first.content == rpc(client, board_key["key"], "tools/list").content
    assert [tool["name"] for tool in first.json()["result"]["tools"]] == [
        "platform_board_snapshot", "platform_get_task", "find_action", "run_action"]
    every = list_tools(client, board_key["key"], list_all=True)
    assert [tool["name"] for tool in every] == [
        "platform_board_snapshot", "platform_board_summary", "platform_get_task", "platform_list_tasks",
        "find_action", "run_action"]
    assert {tool["name"] for tool in every[:-2]} == set(OFFERED_TASKS)
    for run in (first.json()["result"]["tools"][-1], every[-1]):
        # run_action names no action: a list of every name would be paid by the client's model on each turn
        assert run["inputSchema"]["properties"]["action"] == {
            "type": "string", "description": "The action's name, as find_action gives it."}
        assert run["annotations"] == {"readOnlyHint": True, "destructiveHint": False}


@pytest.mark.parametrize("scopes", [("mcp:connect",), ("mcp:connect", "chat")])
def test_a_key_that_may_call_nothing_is_listed_nothing(new_session, workspace, client, scopes):
    key = mint_server_key(new_session, workspace, scopes)
    assert list_tools(client, key["key"]) == [] == list_tools(client, key["key"], list_all=True)


def test_every_offered_tools_hints_match_its_registry_entry(monkeypatch):
    from config import config
    from modules.tools.discovery.action_registry import get_action_registry
    from services.mcp_server.catalogue import ROUTE_TOOLS, hints, tools_for

    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)  # PRD-300: its actions are offered only while it is on
    tools = [tool for tool in tools_for(EVERY_OPENED_SCOPE, list_all=True) if tool["name"] not in ROUTE_TOOLS]
    assert {tool["name"] for tool in tools} == set(OFFERED)
    for tool in tools:
        action = get_action_registry().get(tool["name"])
        assert tool["annotations"] == {"readOnlyHint": action.permission_level == "read",
                                       "destructiveHint": action.permission_level == "destructive"}, tool["name"]
        assert tool["description"] == action.description
        assert tool["inputSchema"]["properties"] == (action.parameters or {}).get("properties", {})
    assert hints(("write",)) == {"readOnlyHint": False, "destructiveHint": False}
    assert hints(("read", "destructive")) == {"readOnlyHint": False, "destructiveHint": True}


# ── US-102: admin, super-admin and excluded actions are never listed, found or run ──

def _admin_and_super_admin_names():
    from modules.tools.discovery.action_registry import get_action_registry

    return sorted(a.name for a in get_action_registry().get_all()
                  if getattr(a, "admin_only", False) or getattr(a, "super_admin_only", False))


def test_no_admin_super_admin_or_excluded_action_is_listed_or_callable_by_name():
    from services.mcp_server.caller import KeyCaller
    from services.mcp_server.catalogue import tools_for

    never = set(EXCLUDED) | set(_admin_and_super_admin_names())
    listed = tools_for(EVERY_OPENED_SCOPE, list_all=True)
    assert never.isdisjoint(tool["name"] for tool in listed)
    assert "enum" not in listed[-1]["inputSchema"]["properties"]["action"]  # run_action names no action at all
    caller = KeyCaller(workspace_id=None, scopes=EVERY_OPENED_SCOPE, principal="sdk:test")
    assert [name for name in sorted(never) if caller.offered_tool(name) is not None] == []


def test_an_excluded_or_admin_action_is_never_run_through_the_route(new_session, workspace, client):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    key = mint_server_key(new_session, workspace, EVERY_OPENED_SCOPE)
    names = ["platform_list_api_keys"] + _admin_and_super_admin_names()[:1]
    with patch.object(PlatformActionExecutor, "execute", new=AsyncMock(return_value={"success": True})) as ran:
        for name in names:
            by_name = call_tool(client, key["key"], name)
            assert (by_name["isError"], tool_text(by_name)) == (True, UNKNOWN_TOOL)
            via_run = call_tool(client, key["key"], "run_action", {"action": name, "params": {}})
            assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL)
    ran.assert_not_awaited()


@pytest.fixture
def probes(monkeypatch):
    """An admin_only and a super_admin_only read in the live registry, as if a later change offered them."""
    from core.security import server_key_actions, server_key_scopes
    from modules.tools.discovery.action_registry import ActionDefinition, get_action_registry
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    live = get_action_registry()
    live.get_all()
    empty = {"type": "object", "properties": {}, "required": []}
    for name, flag in ((ADMIN_PROBE, "admin_only"), (SU_PROBE, "super_admin_only")):
        monkeypatch.setitem(live._actions, name, ActionDefinition(
            name=name, description="prd299 probe board reader", category="tasks", permission_level="read",
            parameters=empty, promoted=True, **{flag: True}))
    monkeypatch.setattr(server_key_actions, "OFFERED", OFFERED | {ADMIN_PROBE, SU_PROBE})
    monkeypatch.setattr(server_key_scopes, "ACTION_SCOPES",
                        {**server_key_scopes.ACTION_SCOPES, ADMIN_PROBE: "tasks:read", SU_PROBE: "tasks:read"})
    handler = AsyncMock(return_value={"success": True, "probe": "ran"})
    built = PlatformActionExecutor.__init__

    def with_the_probes(self, *args, **kwargs):
        built(self, *args, **kwargs)
        self._handlers = {**self._handlers, ADMIN_PROBE: handler, SU_PROBE: handler}

    monkeypatch.setattr(PlatformActionExecutor, "__init__", with_the_probes)
    return handler


def test_an_offered_admin_or_super_admin_action_is_still_never_listed_found_or_run(client, board_key, probes,
                                                                                  monkeypatch):
    from modules.tools.discovery import action_semantic_index

    monkeypatch.setattr(action_semantic_index, "get_action_semantic_index",
                        lambda: (_ for _ in ()).throw(RuntimeError("no ranker here")))
    listed = [tool["name"] for tool in list_tools(client, board_key["key"], list_all=True)]
    assert ADMIN_PROBE not in listed and SU_PROBE not in listed
    found = json.loads(tool_text(call_tool(client, board_key["key"], "find_action", {"query": "prd299 probe"})))
    assert found["ranker"] == "keyword" and found["matches"] == []
    for name in (ADMIN_PROBE, SU_PROBE):
        reply = call_tool(client, board_key["key"], name)
        assert reply["isError"] is True, name
    probes.assert_not_awaited()


def test_a_category_the_workspace_is_not_shown_is_neither_listed_nor_found(client, board_key, monkeypatch):
    """PRD-251B: what a workspace is not shown (Socials while off, an app not connected, the modules' tools
    with no module on) is left out of a key's list and search, as it is left out of Auto's catalogue."""
    from modules.tools.discovery import action_semantic_index, hidden_categories

    monkeypatch.setattr(action_semantic_index, "get_action_semantic_index",
                        lambda: (_ for _ in ()).throw(RuntimeError("no ranker here")))
    shown = [tool["name"] for tool in list_tools(client, board_key["key"], list_all=True)]
    assert "platform_list_tasks" in shown
    monkeypatch.setattr(hidden_categories, "hidden_categories_for_workspace",
                        lambda workspace_id, db=None: ("tasks",))
    assert list_tools(client, board_key["key"], list_all=True) == []
    found = json.loads(tool_text(call_tool(client, board_key["key"], "find_action", {"query": "list tasks"})))
    assert found["matches"] == []


def test_find_action_reads_the_whole_ranking_before_it_cuts_to_what_the_key_may_call(client, board_key,
                                                                                    monkeypatch):
    """A key's actions are a small part of the catalogue: one of them ranked behind thirty the key may not
    call is still found, and the answer is cut to the limit asked for."""
    from modules.tools.discovery import action_semantic_index

    others = sorted(set(SCOPE_OF) - OFFERED)[:30]
    asked = {}

    class _Ranker:
        async def rank_actions(self, *, query, top_k, **_):
            asked["top_k"] = top_k
            ranking = [(name, 0.9) for name in others]
            return (ranking + [("platform_list_tasks", 0.4), ("platform_get_task", 0.3)])[:top_k]

    monkeypatch.setattr(action_semantic_index, "get_action_semantic_index", lambda: _Ranker())
    reply = call_tool(client, board_key["key"], "find_action", {"query": "zzqx", "limit": 1})
    found = json.loads(tool_text(reply))
    assert found["ranker"] == "semantic" and [row["action"] for row in found["matches"]] == ["platform_list_tasks"]
    assert found["matches"][0]["call_with"].startswith("run_action(action='platform_list_tasks'")
    assert asked["top_k"] > len(others) + 2


def test_find_action_answers_each_match_its_parameters_whole(client, new_session, workspace, monkeypatch):
    """Most of what a key may call is not in its tool list, so find_action is where its client reads an
    action's parameters: the schema ``?tools=all`` lists for it, with a parameter's allowed values and an
    array's items, not the short form of the search's own rows (types and descriptions)."""
    from modules.tools.discovery import action_semantic_index

    class _Ranker:
        async def rank_actions(self, **_):
            return [("platform_update_task_status", 0.9), ("platform_list_tasks", 0.8)]

    monkeypatch.setattr(action_semantic_index, "get_action_semantic_index", lambda: _Ranker())
    key = mint_server_key(new_session, workspace, BOARD + ("tasks:write",))["key"]
    listed = {tool["name"]: tool["inputSchema"] for tool in list_tools(client, key, list_all=True)}
    assert "platform_update_task_status" not in [tool["name"] for tool in list_tools(client, key)]
    found = json.loads(tool_text(call_tool(client, key, "find_action", {"query": "zzqx"})))
    assert [row["action"] for row in found["matches"]] == ["platform_update_task_status", "platform_list_tasks"]
    for row in found["matches"]:
        assert row["params"] == listed[row["action"]], row["action"]
    moved = found["matches"][0]["params"]["properties"]
    assert moved["status"]["enum"] and moved["task_ids"]["items"]
    assert found["matches"][1]["params"]["properties"]["priority"]["enum"]
    bare = call_tool(client, key, "find_action", {"query": "zzqx", "include_params": False})
    assert all("params" not in row for row in json.loads(tool_text(bare))["matches"])


# ── US-102: a call outside the key's scopes, an unknown tool, a failure ────

def test_an_offered_action_the_keys_scopes_do_not_open_is_refused_by_the_executor(new_session, workspace,
                                                                                  client):
    key = mint_server_key(new_session, workspace, ("mcp:connect", "agents:read"))
    reply = call_tool(client, key["key"], "platform_list_tasks")
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)


def test_a_route_failure_is_a_fixed_sentence_never_the_exception(client, board_key, caplog):
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    secret = "psycopg.OperationalError at /orchestrator/x.py"
    with patch.object(UnifiedToolExecutor, "execute_tool", new=AsyncMock(side_effect=RuntimeError(secret))):
        reply = call_tool(client, board_key["key"], "platform_list_tasks")
    assert reply["isError"] is True and secret not in tool_text(reply)
    assert tool_text(reply) == "platform_list_tasks could not run — the operator can see why in the backend log."
    bad = call_tool(client, board_key["key"], "run_action", {"action": "platform_list_tasks", "params": "all"})
    assert tool_text(bad) == "run_action's params must be an object."


def test_each_call_after_a_requests_first_is_charged_to_the_key(new_session, workspace, client, monkeypatch):
    from services import key_limits

    key = mint_server_key(new_session, workspace, BOARD)
    charged = []
    monkeypatch.setattr(key_limits, "enforce_on_own_session", lambda ctx: charged.append(ctx.api_key_id) or ctx)
    batch = [{"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": "no_such_tool"}}
             for n in range(3)]
    reply = client.post(ROUTE, json=batch, headers={"Authorization": f"Bearer {key['key']}"})
    assert [message["result"]["isError"] for message in reply.json()] == [True, True, True]
    assert charged == [key["id"]] * 3  # the gate's one, then the second and third calls


# ── US-104: a key's call is the key's, never a person's ─────────────────────

def test_a_keys_call_runs_on_its_turn_for_no_agent_and_no_person(client, board_key):
    from core.security import surface
    from core.security.driving_user import driving_user_id
    from modules.tools.execution import telemetry
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    seen = {}

    async def recorded(self, **kwargs):
        seen.update(kwargs, turn=(surface.server_key_turn(), surface.server_key_scopes()))
        return {"success": True, "result": "ok"}

    with patch.object(UnifiedToolExecutor, "execute_tool", new=recorded):
        call_tool(client, board_key["key"], "platform_list_tasks", {"status": "done"})
    assert seen["tool_name"] == "platform_execute"
    assert seen["parameters"] == {"action": "platform_list_tasks", "params": {"status": "done"}}
    key = f"sdk:{board_key['id']}"
    assert seen["agent_id"] == 0 and seen["trace_id"] == f"mcp:{key}:platform_list_tasks"
    # All its caller context holds is what the tool log keeps: no user, no conversation, no words.
    assert seen["caller_context"] == {"telemetry_source": "server_key", "server_key": key,
                                      "server_key_action": "platform_list_tasks"}
    assert seen["turn"] == (True, frozenset(BOARD)) and driving_user_id(seen["caller_context"]) is None
    row = telemetry._log_entry(None, lambda **columns: columns, tool_name="platform_execute",
                               parameters=seen["parameters"], agent_id=0, workspace_id=None,
                               result={"success": True}, execution_time_ms=1, ctx=seen["caller_context"])
    assert (row["user_id"], row["agent_id"], row["user_query"]) == (None, None, None)
    assert row["router_decision"] == {"server_key": key, "action": "platform_list_tasks"}
    assert row["telemetry_source"] == "server_key"


def test_a_keys_row_is_left_out_of_what_learns_from_or_measures_the_agents_calls():
    """The nightly graph builder and the HARNESS figures read production rows; a key's has a source of its
    own, which fits the column."""
    from core.models.composio_cache import ToolExecutionLog
    from core.services.edge_builder_logs import READ_SOURCES
    from modules.tools.execution import telemetry
    from services.harness_metrics import PRODUCTION_TELEMETRY
    from services.mcp_server.runner import KEY_CALL_SOURCE

    assert KEY_CALL_SOURCE not in READ_SOURCES and KEY_CALL_SOURCE != PRODUCTION_TELEMETRY
    assert len(KEY_CALL_SOURCE) <= ToolExecutionLog.telemetry_source.type.length
    # Every other call's decision is as it was: nothing names a key that no key made.
    assert telemetry._for_a_server_key({}, None) is None
    assert telemetry._for_a_server_key({"conversation_id": "c1"}, {"turn_id": "t1"}) == {"turn_id": "t1"}


def test_a_keys_call_is_never_kept_as_a_lesson_for_the_workspaces_agents(monkeypatch):
    """The executor keeps a failed or notable call as a tool_outcome memory Auto recalls; a key's is not kept."""
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.memory import tool_outcome_capture as capture

    written = []

    async def write(record, **kwargs):
        written.append(record)

    monkeypatch.setattr(capture, "write_tool_outcome", write)
    monkeypatch.setattr(capture, "should_dedupe", lambda outcome_hash: False)
    failed = {"success": False, "error": "Task 99 not found"}

    def capture_one():
        return capture.capture_tool_outcome(tool_name="platform_execute", parameters={"action": "platform_get_task"},
                                            result=failed, workspace_id="11111111-1111-1111-1111-111111111111",
                                            agent_id=0)

    async def on_and_off_the_turn():
        with turn_surface(SERVER_KEY, BOARD):
            keyed = capture_one()
        unkeyed = capture_one()
        if unkeyed is not None:
            await unkeyed
        return keyed, unkeyed

    keyed, unkeyed = asyncio.run(on_and_off_the_turn())
    assert keyed is None and unkeyed is not None
    assert [record["metadata"]["action"] for record in written] == ["platform_get_task"]


def test_the_routes_calls_take_slots_of_their_own_through_the_session_tools_mechanism(monkeypatch):
    """MCP_SERVER_CONCURRENCY bounds the route's calls running at once (services/session_tool_slots.py, as
    SESSION_TOOL_CONCURRENCY bounds a session's), and a burst on the route takes no session's slot."""
    from config import config
    from services import session_tool_slots as slots

    monkeypatch.setattr(config, "MCP_SERVER_CONCURRENCY", 2)
    monkeypatch.setattr(config, "SESSION_TOOL_CONCURRENCY", 1)
    running, peak = [0], [0]

    async def one_call(holder, release):
        async with slots.mcp_server_slot(holder):
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            await release.wait()
            running[0] -= 1

    async def burst():
        release = asyncio.Event()
        calls = [asyncio.create_task(one_call(f"sdk:key-{n}", release)) for n in range(5)]
        await asyncio.sleep(0.01)
        async with slots.session_tool_slot():  # a session's call still finds its own slot
            session_ran = True
        release.set()
        await asyncio.gather(*calls)
        return session_ran

    assert asyncio.run(burst()) is True
    assert peak[0] == 2 == slots.slot_count(slots.MCP_SERVER_SETTING)
    assert slots.slot_count() == 1


def test_one_key_holds_at_most_its_share_of_the_routes_slots(monkeypatch):
    """One key's burst holds half the route's slots at most, so another key's call runs beside it. A key's
    own semaphore is kept only while one of its calls waits on or holds it."""
    import gc

    from config import config
    from services import session_tool_slots as slots

    monkeypatch.setattr(config, "MCP_SERVER_CONCURRENCY", 4)
    entered = {"sdk:a": 0, "sdk:b": 0}

    async def one_call(holder, release):
        async with slots.mcp_server_slot(holder):
            entered[holder] += 1
            await release.wait()

    async def burst():
        release = asyncio.Event()
        calls = [asyncio.create_task(one_call("sdk:a", release)) for _ in range(6)]
        calls.append(asyncio.create_task(one_call("sdk:b", release)))
        await asyncio.sleep(0.01)
        beside = dict(entered)
        release.set()
        await asyncio.gather(*calls)
        del calls
        gc.collect()
        return beside, len(slots._KEY_SLOTS[asyncio.get_running_loop()])

    assert slots.key_slot_count() == 2
    assert asyncio.run(burst()) == ({"sdk:a": 2, "sdk:b": 1}, 0)
    assert entered == {"sdk:a": 6, "sdk:b": 1}


# ── What a key sends is bounded before anything runs ────────────────────────

def _json_headers(key):
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def test_a_body_past_the_cap_is_413_whether_or_not_its_length_is_declared(client, board_key):
    from api.mcp_server import MAX_BODY_BYTES

    headers = _json_headers(board_key["key"])
    over = b"[" + b" " * MAX_BODY_BYTES + b"]"
    declared = client.post(ROUTE, content=over, headers=headers)
    chunked = client.post(ROUTE, content=iter([over[:1], over[1:]]), headers=headers)
    assert (declared.status_code, chunked.status_code) == (413, 413)
    assert "content-length" not in chunked.request.headers
    ping = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode()
    within = client.post(ROUTE, content=b" " * (MAX_BODY_BYTES - len(ping)) + ping, headers=headers)
    assert within.json() == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_a_body_nested_past_reading_is_a_parse_error(client, board_key):
    deep = b"[" * 200_000 + b"]" * 200_000
    reply = client.post(ROUTE, content=deep, headers=_json_headers(board_key["key"]))
    assert reply.status_code == 200
    assert reply.json() == {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "invalid JSON"}}


def test_run_action_takes_only_a_name_shaped_like_an_actions(client, board_key):
    from modules.tools.execution.unified_executor import UnifiedToolExecutor
    from services.mcp_server.caller import ACTION_NOT_A_NAME

    not_names = ("platform_list_tasks\n[tool-trace forged] ok", "Platform_List_Tasks", "platform list tasks",
                 "platform_list_tasks;--", "p" * 101, "1task")
    with patch.object(UnifiedToolExecutor, "execute_tool", new=AsyncMock(return_value={"success": True})) as ran:
        for name in not_names:
            reply = call_tool(client, board_key["key"], "run_action", {"action": name})
            assert (reply["isError"], tool_text(reply)) == (True, ACTION_NOT_A_NAME), name
        ran.assert_not_awaited()
        call_tool(client, board_key["key"], "run_action", {"action": "  platform_list_tasks  "})
    assert ran.await_args.kwargs["parameters"] == {"action": "platform_list_tasks", "params": {}}
    assert ran.await_args.kwargs["trace_id"] == f"mcp:sdk:{board_key['id']}:platform_list_tasks"


def test_a_calls_arguments_past_the_bound_are_refused_before_anything_runs(client, board_key):
    from modules.tools.execution.unified_executor import UnifiedToolExecutor
    from services.mcp_server.caller import ARGUMENTS_TOO_LONG, MAX_ARGUMENTS_CHARS

    long_text = "x" * MAX_ARGUMENTS_CHARS
    calls = (("platform_list_tasks", {"search": long_text}),
             ("run_action", {"action": "platform_list_tasks", "params": {"search": long_text}}),
             ("find_action", {"query": long_text}))
    with patch.object(UnifiedToolExecutor, "execute_tool", new=AsyncMock(return_value={"success": True})) as ran:
        for name, arguments in calls:
            reply = call_tool(client, board_key["key"], name, arguments)
            assert (reply["isError"], tool_text(reply)) == (True, ARGUMENTS_TOO_LONG), name
    ran.assert_not_awaited()


def test_a_key_that_may_call_nothing_has_nothing_searched_for_it(new_session, workspace, client, monkeypatch):
    from modules.tools.discovery import action_semantic_index

    asked = []

    class _Ranker:
        async def rank_actions(self, **kwargs):
            asked.append(kwargs)
            return []

    monkeypatch.setattr(action_semantic_index, "get_action_semantic_index", lambda: _Ranker())
    key = mint_server_key(new_session, workspace, ("mcp:connect",))
    found = json.loads(tool_text(call_tool(client, key["key"], "find_action", {"query": "list the board"})))
    assert found["matches"] == [] and found["catalog_size"] == 0 and asked == []


# ── US-104: a key's read leaves nothing behind but its row in the tool log ──

def test_a_keys_read_runs_as_a_call_that_may_only_read(client, board_key):
    from core.read_only_call import only_reading
    from modules.tools.discovery.action_registry import get_action_registry
    from modules.tools.execution.unified_executor import UnifiedToolExecutor
    from services.mcp_server import runner

    seen = []

    async def recorded(self, **kwargs):
        seen.append(only_reading())
        return {"success": True, "result": "ok"}

    with patch.object(UnifiedToolExecutor, "execute_tool", new=recorded):
        call_tool(client, board_key["key"], "platform_list_tasks")
        call_tool(client, board_key["key"], "run_action", {"action": "platform_get_task", "params": {"task_id": 1}})
    assert seen == [True, True] and only_reading() is False
    registry = get_action_registry()
    a_write = next(action.name for action in registry.get_all() if action.permission_level != "read")
    with runner._as_a_read_unless_it_writes(a_write):
        assert only_reading() is False
    with runner._as_a_read_unless_it_writes("platform_prd299_no_such_action"):
        assert only_reading() is True
    for name in sorted(OFFERED):  # Wave 2: every offered read is held to reading, and no offered write is
        with runner._as_a_read_unless_it_writes(name):
            assert only_reading() is (registry.get(name).permission_level == "read"), name


def test_a_keys_call_leaves_no_tool_gap_even_when_it_is_refused(client, board_key, monkeypatch):
    """The executor keeps a search for tools as a gap (a model hunting for a capability it was not given). A
    key's call, refused or not, keeps none; any other turn's is kept as before."""
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution import telemetry

    gaps = []

    async def write(**kwargs):
        gaps.append(kwargs["query"])

    monkeypatch.setattr(telemetry, "write_tool_gap", write)
    reply = call_tool(client, board_key["key"], "run_action",
                      {"action": "platform_find_tools", "params": {"query": "what the caller typed"}})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL) and gaps == []

    async def on_and_off_the_turn():
        with turn_surface(SERVER_KEY, BOARD):
            telemetry.fire_tool_gap(query="a key's", workspace_id=None, gap_source="find_tools")
        telemetry.fire_tool_gap(query="an agent's", workspace_id=None, gap_source="find_tools")
        await asyncio.sleep(0.01)

    asyncio.run(on_and_off_the_turn())
    assert gaps == ["an agent's"]


def test_a_call_cancelled_as_it_ends_still_gives_its_connection_back(monkeypatch):
    """The session's close is shielded: cancelled again while the close still waits for a worker thread, the
    call ends cancelled and the session is closed all the same."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from modules.tools.execution.unified_executor import UnifiedToolExecutor
    from services.mcp_server import runner
    from services.mcp_server.caller import KeyCaller

    closed, worker_free = threading.Event(), threading.Event()

    class _Session:
        def close(self):
            closed.set()

    async def never_ends(self, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr("core.database.database.SessionLocal", _Session)
    monkeypatch.setattr(UnifiedToolExecutor, "__init__", lambda self, db: None)
    monkeypatch.setattr(UnifiedToolExecutor, "execute_tool", never_ends)
    caller = KeyCaller(workspace_id=None, scopes=BOARD, principal="sdk:test")

    async def cancelled_twice():
        pool = ThreadPoolExecutor(max_workers=1)
        asyncio.get_running_loop().set_default_executor(pool)
        pool.submit(worker_free.wait)  # the one worker is taken, so the close waits its turn
        call = asyncio.create_task(runner._execute("platform_list_tasks", {}, caller))
        await asyncio.sleep(0.01)
        call.cancel()  # lands in the call
        await asyncio.sleep(0.01)
        call.cancel()  # lands on the close, still waiting for the worker
        await asyncio.sleep(0.01)
        worker_free.set()
        await asyncio.to_thread(closed.wait, 2)
        return call.cancelled()

    assert asyncio.run(cancelled_twice()) is True
    assert closed.is_set()
