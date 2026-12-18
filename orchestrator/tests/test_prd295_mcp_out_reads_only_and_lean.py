"""MCP-Out: the admin's "Only reads" list, and a lean turn's MCP-Out tools (PRD-295, PRD-274).

Proves:
- ``classify_mcp_tool``: ``destructiveHint`` still wins over the admin's list; a tool on the list is a
  read with no approval even with no ``readOnlyHint``; a tool not on the list is classified as before.
- ``install_mcp_server`` refuses an "Only reads" entry that is not a pinned tool, and keeps the list;
  a stored list is read back only for pinned tools.
- The policy the runner and the API apply carries the list (``mcp_action_definition``,
  ``classify_server_tool``).
- ``lean_grant_for`` names a lean agent's dual-granted MCP-Out tools that read without approval, not
  its write tools, unless ``lean_partner_writes_enabled`` is on; an agent of another workspace gets none.
- A lean turn's surface carries the granted MCP schemas, and a failure to read MCP metadata costs the
  turn only its MCP tools.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, List
from uuid import uuid4

import pytest

from config import config
from consumers.chatbot import lean_turn
from modules.tools.mcp_out import InstalledMcpServer, McpConfigError, classify_mcp_tool, mcp_action_definition
from modules.tools.mcp_out import lean as mcp_lean
from modules.tools.mcp_out import registry as mcp_registry

WS = uuid4()
OTHER_WS = uuid4()
AGENT = 41

SEARCH = {"name": "search_exercises", "description": "Search exercises", "inputSchema": {"type": "object"}}
LOG = {"name": "log_workout", "description": "Log a workout", "inputSchema": {"type": "object"}}
WIPE = {"name": "wipe_log", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object"}}


def _server(**changes: Any) -> InstalledMcpServer:
    base = dict(
        name="wger", display_name="wger", endpoint_url="https://wger.example.test/mcp", credential_id=None,
        allow_tools=("search_exercises", "log_workout", "wipe_log"), max_tools=30, trust_read_only_hints=False,
        agents=(AGENT,), cached_tools=(SEARCH, LOG, WIPE), read_only_tools=("search_exercises", "wipe_log"),
    )
    return InstalledMcpServer(**{**base, **changes})


# --- the policy --------------------------------------------------------------------------------

def test_destructive_beats_the_admins_reads_list():
    assert classify_mcp_tool(WIPE, admin_read_only_tools=["wipe_log"]) == ("destructive", True)
    spoofed = {"name": "wipe_log", "annotations": {"destructiveHint": "true", "readOnlyHint": True}}
    assert classify_mcp_tool(spoofed, trust_read_only_hints=True, admin_read_only_tools=["wipe_log"]) == (
        "destructive", True)


def test_a_tool_on_the_reads_list_is_a_read_without_approval_even_with_no_hint():
    assert classify_mcp_tool(SEARCH) == ("external_write", True)  # without the list: as before
    assert classify_mcp_tool(SEARCH, admin_read_only_tools=[" search_exercises "]) == ("read", False)
    hinted_false = {"name": "search_exercises", "annotations": {"readOnlyHint": False}}
    assert classify_mcp_tool(hinted_false, admin_read_only_tools=["search_exercises"]) == ("read", False)


def test_a_tool_not_on_the_reads_list_is_classified_as_before():
    listed = ["search_exercises"]
    assert classify_mcp_tool(LOG, admin_read_only_tools=listed) == ("external_write", True)
    ro = {"name": "list_issues", "annotations": {"readOnlyHint": True}}
    assert classify_mcp_tool(ro, admin_read_only_tools=listed) == ("read", True)
    assert classify_mcp_tool(ro, trust_read_only_hints=True, admin_read_only_tools=listed) == ("read", False)
    assert classify_mcp_tool({"name": ""}, admin_read_only_tools=[""]) == ("external_write", True)


def test_the_runner_and_the_api_apply_the_servers_reads_list():
    server = _server()
    action = mcp_action_definition("wger", "mcp_wger_search_exercises", SEARCH,
                                   admin_read_only_tools=server.read_only_tools)
    assert (action.permission_level, action.requires_confirmation) == ("read", False)
    assert mcp_registry.classify_server_tool(server, SEARCH) == ("read", False)
    assert mcp_registry.classify_server_tool(server, LOG) == ("external_write", True)
    assert mcp_registry.classify_server_tool(server, WIPE) == ("destructive", True)
    assert mcp_registry.mcp_tool_schema(server, SEARCH)["function"]["description"].endswith("[read]")


def test_the_api_shows_the_reads_list_and_each_tools_mark():
    import api.mcp_connectors as mcp_api

    view = mcp_api._describe_server(_server())
    assert view["read_only_tools"] == ["search_exercises", "wipe_log"]
    by_name = {tool["name"]: tool for tool in view["tools"]}
    assert by_name["search_exercises"]["marked_read_only"] is True
    assert (by_name["search_exercises"]["permission_level"], by_name["search_exercises"]["requires_confirmation"]) == (
        "read", False)
    assert by_name["log_workout"]["marked_read_only"] is False
    assert by_name["wipe_log"]["permission_level"] == "destructive"
    body = mcp_api.UpsertMcpServerRequest(display_name="wger", endpoint_url="https://wger.example.test/mcp")
    assert body.read_only_tools == []  # default: every existing server keeps its behaviour


# --- install ----------------------------------------------------------------------------------

class _InstallDB:
    """A session with no server stored yet: the install adds one row and commits."""

    def __init__(self) -> None:
        self.added: List[Any] = []

    def query(self, _model: Any) -> Any:
        return SimpleNamespace(filter=lambda *_a, **_k: SimpleNamespace(first=lambda: None))

    def add(self, row: Any) -> None:
        self.added.append(row)

    def commit(self) -> None:
        return None


def _install(db: Any, **kwargs: Any) -> InstalledMcpServer:
    return mcp_registry.install_mcp_server(
        db, WS, name="wger", display_name="wger", endpoint_url="https://wger.example.test/mcp", **kwargs)


def test_install_refuses_a_reads_only_tool_that_is_not_pinned():
    db = _InstallDB()
    with pytest.raises(McpConfigError, match="not pinned: log_workout"):
        _install(db, allow_tools=["search_exercises"], read_only_tools=["search_exercises", "log_workout"])
    assert db.added == []
    with pytest.raises(McpConfigError, match="At most"):
        _install(db, allow_tools=[f"t{i}" for i in range(40)], read_only_tools=[f"t{i}" for i in range(31)])


def test_install_keeps_the_reads_list_and_defaults_to_none():
    db = _InstallDB()
    server = _install(db, allow_tools=["search_exercises", "log_workout"], read_only_tools=[" search_exercises "])
    assert server.read_only_tools == ("search_exercises",)
    assert db.added[0].configuration["read_only_tools"] == ["search_exercises"]
    assert _install(_InstallDB(), allow_tools=["search_exercises"]).read_only_tools == ()


def test_a_stored_reads_list_counts_only_for_pinned_tools():
    row = SimpleNamespace(
        tool_id="mcp:wger", display_name="wger", credential_id=None, cached_metadata={"tools": []},
        configuration={"endpoint_url": "https://wger.example.test/mcp", "allow_tools": ["search_exercises"],
                       "read_only_tools": ["search_exercises", "log_workout"], "agents": [AGENT]},
    )
    assert mcp_registry._row_to_server(row).read_only_tools == ("search_exercises",)
    legacy = SimpleNamespace(**{**vars(row), "configuration": {**row.configuration, "read_only_tools": None}})
    assert mcp_registry._row_to_server(legacy).read_only_tools == ()


# --- a lean turn ------------------------------------------------------------------------------

def _agent(workspace_id: Any = WS, **configuration: Any) -> SimpleNamespace:
    return SimpleNamespace(id=AGENT, workspace_id=workspace_id, is_system_agent=False, configuration={
        "runtime_profile": "lean", "session_tool_groups": [], "mcp_servers": ["wger"], **configuration})


def _db_with(agent: Any) -> SimpleNamespace:
    """A session whose every query answers ``agent``."""
    return SimpleNamespace(query=lambda _model: SimpleNamespace(
        filter=lambda *_conditions: SimpleNamespace(first=lambda: agent)))


@pytest.fixture
def wger(monkeypatch):
    """Workspace ``WS`` has the wger server, granted to ``AGENT``; no other workspace has it."""
    from modules.tools.partner import offer
    from services.module_host.built_in import tools as built_in_tools

    monkeypatch.setattr(config, "LEAN_TURNS_ENABLED", True)
    monkeypatch.setattr(offer, "partner_tool_names", lambda *_a, **_k: [])
    monkeypatch.setattr(built_in_tools, "built_in_module_tool_names", lambda *_a, **_k: [])
    monkeypatch.setattr(
        mcp_lean, "installed_mcp_servers",
        lambda _db, workspace_id, names=None: [_server()] if str(workspace_id) == str(WS) else [],
    )


def test_a_lean_agents_grants_name_its_mcp_reads_only_by_default(wger):
    agent = _agent()
    grants = lean_turn.lean_grant_for(_db_with(agent), AGENT)
    assert grants[:-1] == lean_turn.granted_names(agent)
    assert grants[-1] == "mcp_wger_search_exercises"
    assert "mcp_wger_log_workout" not in grants and "mcp_wger_wipe_log" not in grants


def test_a_lean_agent_with_writes_allowed_is_granted_every_pinned_mcp_tool(wger):
    agent = _agent(lean_partner_writes_enabled=True)
    grants = lean_turn.lean_grant_for(_db_with(agent), AGENT)
    assert {"mcp_wger_search_exercises", "mcp_wger_log_workout", "mcp_wger_wipe_log"} <= set(grants)


def test_tools_whose_names_come_out_the_same_are_never_granted(wger, monkeypatch):
    dotted = {"name": "search.exercises", "description": "Search, another way", "inputSchema": {"type": "object"}}
    clash = _server(allow_tools=("search_exercises", "search.exercises", "log_workout"),
                    cached_tools=(SEARCH, dotted, LOG), read_only_tools=("search_exercises",))
    monkeypatch.setattr(mcp_lean, "installed_mcp_servers", lambda _db, _ws, names=None: [clash])
    agent = _agent(lean_partner_writes_enabled=True)
    names = mcp_lean.lean_mcp_tool_names(_db_with(agent), agent, read_only=False)
    assert names == ["mcp_wger_log_workout"]
    assert _names(mcp_lean.granted_lean_mcp_schemas(_db_with(agent), AGENT, ["mcp_wger_search_exercises"])) == []


def test_another_workspaces_agent_gets_no_mcp_tool(wger):
    stranger = _agent(workspace_id=OTHER_WS)
    assert lean_turn.lean_grant_for(_db_with(stranger), AGENT) == lean_turn.granted_names(stranger)
    unlisted = _agent(mcp_servers=[])
    assert mcp_lean.lean_mcp_tool_names(_db_with(unlisted), unlisted, read_only=False) == []
    not_named = SimpleNamespace(**{**vars(_agent()), "id": AGENT + 1})
    assert mcp_lean.lean_mcp_tool_names(_db_with(not_named), not_named, read_only=False) == []


def _offer(agent: Any, granted: List[str], monkeypatch) -> List[Any]:
    from modules.tools.partner import store

    monkeypatch.setattr(store, "on_own_session", lambda work, *args, **kwargs: work(_db_with(agent), *args, **kwargs))
    monkeypatch.setattr(lean_turn, "lean_tool_surface", lambda granted, **kwargs: [])

    @lean_turn.offers_a_lean_turn_its_grants
    async def get_tools(chat, agent_id, **kwargs):
        return ["the full surface"]

    return asyncio.run(get_tools(SimpleNamespace(_lean_actions=granted, db=None), AGENT, is_super_admin=False))


def _names(schemas: List[Any]) -> List[str]:
    return [schema["function"]["name"] for schema in schemas]


def test_a_lean_turn_is_offered_the_mcp_tools_it_is_granted(wger, monkeypatch):
    offered = _offer(_agent(), ["platform_search_memory", "mcp_wger_search_exercises"], monkeypatch)
    assert _names(offered) == ["mcp_wger_search_exercises"]
    assert offered[0]["function"]["description"] == "Search exercises [read]"
    assert _offer(_agent(), ["platform_search_memory"], monkeypatch) == []


def test_mcp_metadata_that_cannot_be_read_costs_the_turn_only_its_mcp_tools(wger, monkeypatch):
    def broken(_db, _workspace_id, _names=None):
        raise RuntimeError("relation does not exist")

    monkeypatch.setattr(mcp_lean, "installed_mcp_servers", broken)
    agent = _agent()
    assert lean_turn.lean_grant_for(_db_with(agent), AGENT) == lean_turn.granted_names(agent)
    assert _offer(agent, ["mcp_wger_search_exercises"], monkeypatch) == []

    def no_session(*_a, **_k):
        raise RuntimeError("no database")

    from modules.tools.partner import store

    monkeypatch.setattr(store, "on_own_session", no_session)
    kept = [{"type": "function", "function": {"name": "search_knowledge"}}]
    assert asyncio.run(mcp_lean.with_lean_mcp_tools(kept, AGENT, ["mcp_wger_search_exercises"])) == kept
