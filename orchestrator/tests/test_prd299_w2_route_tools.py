"""PRD-299 wave 2: the route's own tools that one key scope opens (services/mcp_server/route_tools.py).

``find_action`` and ``run_action`` are every key's. A scoped tool is the route's own as well, and one
key scope opens it (the approval reads under ``approvals:read``, the chat turn under ``agents:chat``).
Two probes stand in for them here, so these tests hold the rule whatever tools the route ships:

- a scoped tool is listed only to a key holding its scope, after the actions and before the route's own
  two; a key whose scopes open no action is listed its scoped tools alone;
- it runs on the key's turn, with the call's arguments and the key's caller;
- a key without the scope is refused in the executor's words and nothing runs, and ``run_action`` runs
  no scoped tool;
- its arguments are bounded as a read's unless it names a bound of its own.

And over the tools the route really ships: each names a real key scope and a name no action has.
"""
from __future__ import annotations

import pytest

from core.auth.scopes import VALID_PERMISSIONS
from core.security.server_key_actions import SCOPE_OF
from core.security.server_key_excluded import EXCLUDED
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.mcp_server import route_tools
from services.mcp_server.caller import (
    ARGUMENTS_BOUND,
    ARGUMENTS_TOO_LONG,
    MAX_ARGUMENTS_CHARS,
    MAX_WRITE_ARGUMENTS_CHARS,
    WRITE_ARGUMENTS_TOO_LONG,
    KeyCaller,
    KeyCallRefused,
    KeyTool,
)
from services.mcp_server.catalogue import ROUTE_TOOLS
from services.mcp_server.route_tools import RouteTool
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

PROBE_SCOPE = "approvals:read"
HOLDER = ("mcp:connect", PROBE_SCOPE)
READER = ("mcp:connect", "tasks:read")
BOTH = ("mcp:connect", "tasks:read", PROBE_SCOPE)
PROBE, LONG_PROBE = "prd299_probe", "prd299_long_probe"
LONG_BOUND = 20_000
OWN_TWO = ["find_action", "run_action"]


@pytest.fixture
def probes(monkeypatch):
    """Two scoped tools in place of the route's own; what each call was given, and on whose turn."""
    calls = []

    async def run(arguments, caller):
        from core.security.surface import server_key_principal, server_key_turn

        calls.append((dict(arguments), server_key_turn(), server_key_principal() == caller.principal))
        return {"success": True, "result": {"heard": sorted(arguments)}}

    tools = (
        RouteTool(name=PROBE, scope=PROBE_SCOPE, description="A probe.", run=run,
                  properties={"note": {"type": "string"}}, required=("note",)),
        RouteTool(name=LONG_PROBE, scope=PROBE_SCOPE, description="A probe that takes more.", run=run,
                  read_only=False, max_arguments_chars=LONG_BOUND),
    )
    monkeypatch.setattr(route_tools, "scoped_route_tools", lambda: tools)
    return calls


def _refusal(name, arguments):
    with pytest.raises(KeyCallRefused) as refused:
        KeyCaller(workspace_id=None, scopes=HOLDER, principal="sdk:test").resolve_parameters(KeyTool(name), arguments)
    return str(refused.value)


def test_a_scoped_tools_arguments_are_bounded_as_a_reads_unless_it_names_its_own(probes):
    past_a_read = {"note": "x" * (MAX_ARGUMENTS_CHARS + 1)}
    caller = KeyCaller(workspace_id=None, scopes=HOLDER, principal="sdk:test")
    assert _refusal(PROBE, past_a_read) == ARGUMENTS_TOO_LONG
    assert caller.resolve_parameters(KeyTool(LONG_PROBE), past_a_read) == past_a_read
    assert _refusal(LONG_PROBE, {"note": "x" * (LONG_BOUND + 1)}) == ARGUMENTS_BOUND.format(bound=LONG_BOUND)
    assert _refusal(LONG_PROBE, {"note": "x" * (MAX_WRITE_ARGUMENTS_CHARS + 1)}) == WRITE_ARGUMENTS_TOO_LONG
    assert probes == []


def test_every_scoped_tool_names_a_real_key_scope_and_a_name_no_action_has():
    tools = route_tools.scoped_route_tools()
    names = [tool.name for tool in tools]
    assert len(names) == len(set(names))
    for tool in tools:
        assert tool.scope in VALID_PERMISSIONS, tool.name
        assert tool.name not in ROUTE_TOOLS and tool.name not in SCOPE_OF and tool.name not in EXCLUDED, tool.name
        assert not tool.name.startswith("platform_") and tool.description.strip(), tool.name
        assert route_tools.route_tool(tool.name) is tool


# ── through the route, with a real key ──────────────────────────────────────

@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = make_workspace(new_session, "prd299-w2-route-tools")
    yield ws
    drop_workspace(new_session, ws)


@pytest.fixture
def client(monkeypatch):
    return route_client(monkeypatch)


def _names(client, key, list_all=False):
    return [tool["name"] for tool in list_tools(client, key, list_all=list_all)]


def test_a_scoped_tool_is_listed_only_to_a_key_holding_its_scope_before_the_routes_own_two(new_session, workspace,
                                                                                         client, probes):
    holder = list_tools(client, mint_server_key(new_session, workspace, HOLDER)["key"])
    assert [tool["name"] for tool in holder] == [PROBE, LONG_PROBE]  # no action is open, so not the route's own two
    assert holder[0]["description"] == "A probe."
    assert holder[0]["inputSchema"] == {"type": "object", "properties": {"note": {"type": "string"}},
                                        "required": ["note"]}
    assert [tool["annotations"]["readOnlyHint"] for tool in holder] == [True, False]

    both = mint_server_key(new_session, workspace, BOTH)["key"]
    for list_all in (False, True):
        listed = _names(client, both, list_all=list_all)
        assert listed[-4:] == [PROBE, LONG_PROBE, *OWN_TWO], listed
        assert all(name.startswith("platform_") for name in listed[:-4]), listed
    assert _names(client, both, list_all=True)[:-4]

    reader = _names(client, mint_server_key(new_session, workspace, READER)["key"], list_all=True)
    assert reader[-2:] == OWN_TWO and PROBE not in reader and LONG_PROBE not in reader


def test_a_scoped_tool_runs_on_the_keys_turn_with_the_calls_arguments(new_session, workspace, client, probes):
    key = mint_server_key(new_session, workspace, HOLDER)["key"]
    reply = call_tool(client, key, PROBE, {"note": "hello"})
    assert reply["isError"] is False and tool_json(reply) == {"heard": ["note"]}
    assert probes == [({"note": "hello"}, True, True)]


def test_a_key_without_the_scope_is_refused_in_the_executors_words_and_nothing_runs(new_session, workspace, client,
                                                                                  probes):
    reader = mint_server_key(new_session, workspace, READER)["key"]
    for name in (PROBE, LONG_PROBE):
        reply = call_tool(client, reader, name, {"note": "hello"})
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name
    assert probes == []


def test_run_action_runs_no_scoped_tool(new_session, workspace, client, probes):
    """A scoped tool is called by its own name: it is no action, so run_action finds none of that name."""
    for scopes in (HOLDER, BOTH):
        key = mint_server_key(new_session, workspace, scopes)["key"]
        reply = call_tool(client, key, "run_action", {"action": PROBE, "params": {"note": "hello"}})
        assert reply["isError"] is True, scopes
    assert probes == []


def test_a_long_call_is_refused_before_the_tool_runs(new_session, workspace, client, probes):
    key = mint_server_key(new_session, workspace, HOLDER)["key"]
    reply = call_tool(client, key, PROBE, {"note": "x" * (MAX_ARGUMENTS_CHARS + 1)})
    assert (reply["isError"], tool_text(reply)) == (True, ARGUMENTS_TOO_LONG)
    assert probes == []
