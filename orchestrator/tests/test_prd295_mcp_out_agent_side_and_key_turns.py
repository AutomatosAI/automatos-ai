"""MCP-Out: the server form sets both sides of the dual grant, and a server key's turn runs ticked reads
(PRD-295, PRD-299).

Proves:
- ``install_mcp_server`` (the PUT route) names the server on each agent it lists, keeping the rest of
  each agent's configuration and replacing it with a new dict; listing the agent again adds no repeat;
  an agent dropped from the list loses the server and keeps its other servers.
- An agent id of another workspace, or one that names no agent, is refused before anything is written,
  and the route answers 422.
- ``remove_mcp_server`` takes the server off every agent of its workspace that lists it, and no other
  workspace's agent.
- On a server key's turn, an MCP tool the turn's agent is granted and an admin ticked "Only reads" runs
  (reaches the call); a read only by the server's trusted ``readOnlyHint`` (still run on a lean turn off
  the key), a write, a destructive tool on the "Only reads" list, a tool not granted to this agent, and a
  platform action the key's scopes do not open are refused as before. The lean gate still refuses what a
  lean turn was not granted.
- A server key's lean turn is offered only the admin's ticked reads, even when the agent's writes are
  switched on.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from typing import Any, Dict, List
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from modules.tools.mcp_out import InstalledMcpServer, McpConfigError
from modules.tools.mcp_out import lean as mcp_lean
from modules.tools.mcp_out import registry as mcp_registry
from modules.tools.mcp_out import runner as mcp_runner

WS = uuid4()
OTHER_WS = uuid4()
AGENT = 41
URL = "https://wger.example.test/mcp"
NO_GRANT = ("mcp:connect",)

SEARCH = {"name": "search_exercises", "description": "Search exercises", "inputSchema": {"type": "object"}}
LOG = {"name": "log_workout", "description": "Log a workout", "inputSchema": {"type": "object"}}
WIPE = {"name": "wipe_log", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object"}}
HINTED = {"name": "list_muscles", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object"}}


# --- a session that answers SQLAlchemy equality and IN filters over rows it holds ---------------

def _matches(row: Any, criterion: Any) -> bool:
    actual, value = getattr(row, criterion.left.key, None), criterion.right.value
    return actual in value if criterion.operator.__name__ == "in_op" else actual == value


class _Query:
    def __init__(self, db: "_DB", model: Any, criteria: tuple = ()) -> None:
        self.db, self.model, self.criteria = db, model, criteria

    def filter(self, *criteria: Any) -> "_Query":
        return _Query(self.db, self.model, (*self.criteria, *criteria))

    def all(self) -> List[Any]:
        return [row for row in self.db.rows(self.model) if all(_matches(row, c) for c in self.criteria)]

    def with_for_update(self) -> "_Query":
        self.db.locked.append(self.model)
        return self

    def first(self) -> Any:
        found = self.all()
        return found[0] if found else None

    def delete(self, synchronize_session: Any = None) -> int:
        doomed = self.all()
        self.db.stored[self.model] = [row for row in self.db.rows(self.model) if row not in doomed]
        return len(doomed)


class _DB:
    def __init__(self, *agents: Any, servers: tuple = ()) -> None:
        from core.models import Agent
        from core.models.tool_assignments import WorkspaceToolConfig

        self.stored: Dict[Any, List[Any]] = {Agent: list(agents), WorkspaceToolConfig: list(servers)}
        self.commits = 0
        self.locked: List[Any] = []

    def rows(self, model: Any) -> List[Any]:
        return self.stored.setdefault(model, [])

    def query(self, model: Any) -> _Query:
        return _Query(self, model)

    def add(self, row: Any) -> None:
        self.rows(type(row)).append(row)

    def commit(self) -> None:
        self.commits += 1


def _agent(agent_id: int, workspace_id: Any = WS, **configuration: Any) -> NS:
    return NS(id=agent_id, workspace_id=workspace_id, configuration=configuration or None)


def _install(db: Any, agent_ids: List[int]) -> InstalledMcpServer:
    return mcp_registry.install_mcp_server(db, WS, name="wger", display_name="wger", endpoint_url=URL,
                                           allow_tools=["search_exercises"], agent_ids=agent_ids)


# --- the form's agent list sets the agent side ------------------------------------------------

def test_install_names_the_server_on_each_listed_agent_and_keeps_the_rest():
    first_config = {"runtime_profile": "lean", "mcp_servers": ["github"], "temperature": 0.2}
    first, second = _agent(1, **first_config), _agent(2)
    db = _DB(first, second)
    server = _install(db, [1, 2])
    assert server.agents == (1, 2)
    assert first.configuration == {"runtime_profile": "lean", "mcp_servers": ["github", "wger"], "temperature": 0.2}
    assert first_config["mcp_servers"] == ["github"]  # a new dict: the old one is never changed in place
    assert second.configuration == {"mcp_servers": ["wger"]}
    assert db.commits == 1
    _install(db, [1, 2])
    assert first.configuration["mcp_servers"] == ["github", "wger"]  # listed again: no repeat
    assert mcp_registry.granted_mcp_servers(db, 1, WS) == ("github", "wger")


def test_an_agent_dropped_from_the_list_loses_the_server_and_keeps_its_others():
    kept, dropped = _agent(1, mcp_servers=["wger"]), _agent(2, mcp_servers=["github", " WGER "])
    db = _DB(kept, dropped)
    _install(db, [1, 2])
    _install(db, [1])
    assert kept.configuration == {"mcp_servers": ["wger"]}
    assert dropped.configuration == {"mcp_servers": ["github"]}


def test_another_workspaces_agent_or_a_missing_one_is_refused_before_anything_is_written():
    mine, theirs = _agent(1), _agent(3, workspace_id=OTHER_WS)
    db = _DB(mine, theirs)
    for ids in ([1, 3], [1, 99]):
        with pytest.raises(McpConfigError, match="name no agent of this workspace"):
            _install(db, ids)
    assert (mine.configuration, theirs.configuration, db.commits) == (None, None, 0)
    from core.models.tool_assignments import WorkspaceToolConfig

    assert db.rows(WorkspaceToolConfig) == []


def test_the_agents_written_are_locked_for_the_transaction():
    from core.models import Agent

    db = _DB(_agent(1), _agent(2, mcp_servers=["wger"]))
    _install(db, [1, 2])
    _install(db, [1])
    assert db.locked and set(db.locked) == {Agent}
    db.locked.clear()
    mcp_registry.remove_mcp_server(db, WS, "wger")
    assert db.locked == [Agent]


def test_an_agent_deleted_since_does_not_stop_the_form_being_saved():
    from core.models import Agent

    db = _DB(_agent(1), _agent(2))
    _install(db, [1, 2])
    db.stored[Agent] = [row for row in db.rows(Agent) if row.id != 2]
    server = _install(db, [1, 2])
    assert server.agents == (1,)
    with pytest.raises(McpConfigError, match="name no agent of this workspace: 7"):
        _install(db, [1, 7])


def test_the_route_answers_422_for_another_workspaces_agent():
    from fastapi import HTTPException

    import api.mcp_connectors as mcp_api

    db = _DB(_agent(3, workspace_id=OTHER_WS))
    body = mcp_api.UpsertMcpServerRequest(display_name="wger", endpoint_url=URL, agents=[3])
    with pytest.raises(HTTPException) as refused:
        mcp_api.upsert_mcp_server("wger", body, ctx=NS(workspace_id=WS), db=db)
    assert refused.value.status_code == 422


def test_removing_a_server_takes_it_off_every_agent_of_its_workspace_only():
    listed, by_hand = _agent(1, mcp_servers=["wger", "github"]), _agent(2, mcp_servers=["Wger"])
    unrelated, stranger = _agent(4, runtime_profile="lean"), _agent(5, workspace_id=OTHER_WS, mcp_servers=["wger"])
    db = _DB(listed, by_hand, unrelated, stranger)
    _install(db, [1])
    assert mcp_registry.remove_mcp_server(db, WS, "wger") is True
    assert listed.configuration == {"mcp_servers": ["github"]}
    assert by_hand.configuration == {"mcp_servers": []}
    assert unrelated.configuration == {"runtime_profile": "lean"}
    assert stranger.configuration == {"mcp_servers": ["wger"]}
    assert mcp_registry.remove_mcp_server(db, WS, "wger") is False


# --- a server key's turn ----------------------------------------------------------------------

def _server(**changes: Any) -> InstalledMcpServer:
    base = dict(
        name="wger", display_name="wger", endpoint_url=URL, credential_id=None,
        allow_tools=("search_exercises", "log_workout", "wipe_log", "list_muscles"), max_tools=30,
        trust_read_only_hints=True, agents=(AGENT,), cached_tools=(SEARCH, LOG, WIPE, HINTED),
        read_only_tools=("search_exercises", "wipe_log"),
    )
    return InstalledMcpServer(**{**base, **changes})


@pytest.fixture
def key_turn(monkeypatch):
    """The wger server granted both ways to ``AGENT`` in ``WS``; the call itself is a stand-in."""
    from config import config

    monkeypatch.setattr(config, "AUTOMATOS_POLICY_PLANE", "off", raising=False)
    agents = {AGENT: _agent(AGENT, mcp_servers=["wger"]), AGENT + 1: _agent(AGENT + 1, mcp_servers=["wger"])}
    db = NS(query=lambda _model: NS(filter=lambda *c: NS(first=lambda: agents.get(c[0].right.value))))
    monkeypatch.setattr(mcp_runner, "on_own_session", lambda work, *a, **kw: work(db, *a, **kw))
    monkeypatch.setattr(mcp_runner, "installed_mcp_servers",
                        lambda _db, workspace_id, names=None: [_server()] if workspace_id == WS else [])
    ran = AsyncMock(return_value={"success": True, "ran": True})
    monkeypatch.setattr(mcp_runner, "run_mcp_tool", ran)
    return ran


def _execute(tool_name: str, *, keyed: bool = True, agent_id: int = AGENT, workspace_id: Any = WS) -> Dict[str, Any]:
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    executor = UnifiedToolExecutor(db_session=None)
    with turn_surface(SERVER_KEY if keyed else None, NO_GRANT if keyed else ()):
        return asyncio.run(executor.execute_tool(tool_name, {}, agent_id=agent_id, workspace_id=workspace_id))


def test_a_server_key_turn_runs_a_granted_ticked_read(key_turn):
    reply = _execute("mcp_wger_search_exercises")
    assert reply == {"success": True, "ran": True}
    key_turn.assert_awaited_once()
    assert key_turn.await_args.args[0].full_name == "mcp_wger_search_exercises"


def test_a_server_key_turn_refuses_a_write_and_a_destructive_tool(key_turn):
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL

    for tool in ("mcp_wger_log_workout", "mcp_wger_wipe_log"):
        reply = _execute(tool)
        assert reply["error"] == SERVER_KEY_REFUSAL and reply["permission_denied"] is True, tool
    key_turn.assert_not_awaited()


def test_a_read_only_by_the_servers_hint_is_refused_on_a_key_turn_and_runs_on_a_lean_turn(key_turn):
    from core.security.lean_grants import lean_grants
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL

    assert mcp_registry.classify_server_tool(_server(), HINTED) == ("read", False)  # a read, by the hint alone
    assert not mcp_registry.admin_marked_read(_server(), HINTED)
    with lean_grants(["mcp_wger_list_muscles"]):
        assert _execute("mcp_wger_list_muscles")["error"] == SERVER_KEY_REFUSAL
        key_turn.assert_not_awaited()
        assert _execute("mcp_wger_list_muscles", keyed=False) == {"success": True, "ran": True}
    key_turn.assert_awaited_once()


def test_a_server_key_turn_refuses_an_mcp_read_not_granted_to_its_agent(key_turn):
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL

    assert _execute("mcp_wger_search_exercises", agent_id=AGENT + 1)["error"] == SERVER_KEY_REFUSAL  # server side
    assert _execute("mcp_wger_search_exercises", workspace_id=OTHER_WS)["error"] == SERVER_KEY_REFUSAL
    key_turn.assert_not_awaited()


def test_a_server_key_turn_still_refuses_an_unoffered_platform_action_and_a_lean_turns_ungranted_tool(key_turn):
    from core.security.lean_grants import LEAN_REFUSAL, lean_grants
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    executor = object.__new__(UnifiedToolExecutor)
    executor.composio_actions = {}
    with turn_surface(SERVER_KEY, NO_GRANT):
        refused = executor._widget_gate("platform_execute", {"action": "platform_create_agent", "params": {}}, "t")
        assert refused["error"] == SERVER_KEY_REFUSAL
        with lean_grants(["platform_list_playbooks"]):
            reply = _execute("mcp_wger_search_exercises")
    assert reply["error"] == LEAN_REFUSAL
    key_turn.assert_not_awaited()


def test_off_a_key_turn_nothing_changes(key_turn):
    assert _execute("mcp_wger_search_exercises", keyed=False) == {"success": True, "ran": True}


# --- what a server key's lean turn is offered ---------------------------------------------------

def test_a_server_key_turn_is_offered_only_the_admins_ticked_reads(monkeypatch):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.partner import store

    agent = NS(id=AGENT, workspace_id=WS, is_system_agent=False, configuration={
        "runtime_profile": "lean", "mcp_servers": ["wger"], "lean_partner_writes_enabled": True})
    db = NS(query=lambda _model: NS(filter=lambda *_c: NS(first=lambda: agent)))
    monkeypatch.setattr(store, "on_own_session", lambda work, *a, **kw: work(db, *a, **kw))
    monkeypatch.setattr(mcp_lean, "installed_mcp_servers", lambda _db, _ws, names=None: [_server()])
    granted = ["mcp_wger_search_exercises", "mcp_wger_log_workout", "mcp_wger_wipe_log", "mcp_wger_list_muscles"]

    def offered() -> List[str]:
        return [s["function"]["name"] for s in asyncio.run(mcp_lean.with_lean_mcp_tools([], AGENT, granted))]

    assert offered() == granted
    with turn_surface(SERVER_KEY, NO_GRANT):
        assert offered() == ["mcp_wger_search_exercises"]
