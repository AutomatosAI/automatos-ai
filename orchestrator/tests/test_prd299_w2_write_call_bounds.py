"""PRD-299 wave 2 (US-201): what a key may send with a call that changes something.

A read's arguments are an id, a name, a filter or a query, and stay at most 8,000 characters of JSON
(tests/test_prd299_w1_mcp_route.py). A write carries what it writes (a document's text, a Playbook's
steps, an agent's persona), so an offered action the registry labels as other than a read has a bound of
its own (``services.mcp_server.caller.MAX_WRITE_ARGUMENTS_CHARS``). Nothing else gets it: a read, the
route's own tools, an action no key is offered and a name the registry does not hold keep the read's
bound, whether called as a tool or through run_action. Each is refused before anything runs.

And a write is not held to reading: only a read runs under ``core.read_only_call``.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from services.mcp_server.caller import (
    ARGUMENTS_TOO_LONG,
    MAX_ARGUMENTS_CHARS,
    MAX_WRITE_ARGUMENTS_CHARS,
    WRITE_ARGUMENTS_TOO_LONG,
    KeyCaller,
    KeyCallRefused,
    KeyTool,
)
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_text

WRITER = ("mcp:connect", "tasks:read", "tasks:write")
A_WRITE = "platform_create_task"
A_READ = "platform_list_tasks"
PAST_A_READ = "x" * (MAX_ARGUMENTS_CHARS + 1)
PAST_A_WRITE = "x" * (MAX_WRITE_ARGUMENTS_CHARS + 1)


def _caller():
    return KeyCaller(workspace_id=None, scopes=WRITER, principal="sdk:test")


def _resolve(name, arguments):
    return _caller().resolve_parameters(KeyTool(name), arguments)


def _refusal(name, arguments):
    with pytest.raises(KeyCallRefused) as refused:
        _resolve(name, arguments)
    return str(refused.value)


def test_a_writes_arguments_may_be_longer_than_a_reads():
    body = {"title": "Restock", "description": PAST_A_READ}
    assert _resolve(A_WRITE, body) == body
    assert _resolve("run_action", {"action": A_WRITE, "params": body}) == {"action": A_WRITE, "params": body}


def test_a_writes_arguments_past_its_own_bound_are_refused():
    body = {"title": "Restock", "description": PAST_A_WRITE}
    assert _refusal(A_WRITE, body) == WRITE_ARGUMENTS_TOO_LONG
    assert _refusal("run_action", {"action": A_WRITE, "params": body}) == WRITE_ARGUMENTS_TOO_LONG


@pytest.mark.parametrize("name", [
    A_READ,                             # a read
    "find_action",                      # the route's own search
    "platform_wait_for_task",           # a read no key is offered
    "platform_update_workspace_settings",  # a write no key is offered
    "platform_prd299_no_such_action",   # a name the registry does not hold
])
def test_only_an_offered_write_gets_the_writes_bound(name):
    assert _refusal(name, {"query": PAST_A_READ}) == ARGUMENTS_TOO_LONG
    if name != "find_action":
        assert _refusal("run_action", {"action": name, "params": {"query": PAST_A_READ}}) == ARGUMENTS_TOO_LONG


def test_run_action_itself_is_bounded_as_what_it_runs():
    """The bound is the inner action's: run_action's own name opens nothing."""
    assert _refusal("run_action", {"action": A_READ, "params": {"search": PAST_A_READ}}) == ARGUMENTS_TOO_LONG
    assert _refusal("run_action", {"action": "run_action", "params": {"x": PAST_A_READ}}) == ARGUMENTS_TOO_LONG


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
    ws = make_workspace(new_session, "prd299-w2-bounds")
    yield ws
    drop_workspace(new_session, ws)


@pytest.fixture
def client(monkeypatch):
    return route_client(monkeypatch)


def test_the_route_refuses_a_long_write_before_anything_runs_and_runs_one_within_its_bound(new_session, workspace,
                                                                                         client):
    from core.read_only_call import only_reading
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    key = mint_server_key(new_session, workspace, WRITER)
    seen = []

    async def recorded(self, **kwargs):
        seen.append((kwargs["parameters"]["action"], only_reading()))
        return {"success": True, "result": "ok"}

    with patch.object(UnifiedToolExecutor, "execute_tool", new=recorded):
        long_write = call_tool(client, key["key"], A_WRITE, {"title": "Restock", "description": PAST_A_WRITE})
        assert (long_write["isError"], tool_text(long_write)) == (True, WRITE_ARGUMENTS_TOO_LONG)
        long_read = call_tool(client, key["key"], A_READ, {"search": PAST_A_READ})
        assert (long_read["isError"], tool_text(long_read)) == (True, ARGUMENTS_TOO_LONG)
        assert seen == []
        call_tool(client, key["key"], A_WRITE, {"title": "Restock", "description": PAST_A_READ})
        call_tool(client, key["key"], A_READ)
    assert seen == [(A_WRITE, False), (A_READ, True)]  # a write is not held to reading; a read is


def test_a_key_without_the_write_scope_is_refused_the_write_by_the_executor(new_session, workspace, client):
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    key = mint_server_key(new_session, workspace, ("mcp:connect", "tasks:read"))
    with patch.object(PlatformActionExecutor, "execute", new=AsyncMock(return_value={"success": True})) as ran:
        reply = call_tool(client, key["key"], A_WRITE, {"title": "Restock"})
        via_run = call_tool(client, key["key"], "run_action", {"action": A_WRITE, "params": {"title": "Restock"}})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL)
    ran.assert_not_awaited()
