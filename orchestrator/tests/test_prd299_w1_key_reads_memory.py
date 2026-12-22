"""PRD-299 US-103 (memory): a server key holding memory:read reads its workspace's memory as GET /api/memory does.

GET /api/memory and GET /api/memory/search (api/widget_memory.py, PRD-274 Wave 1) give a server key the
workspace's own tier, less every fact an audience limits and every fact private to a person. Through
POST /api/v1/mcp:

- platform_search_memory and platform_browse_memories read that and nothing more: never an agent's tier,
  never another workspace's, never a fact an audience limits or one private to a person;
- a key's turn reads no person's standing rules, even with a person's id in the call;
- platform_get_memory_stats is left out (it samples every tier and no keyed route gives counts): not listed,
  and refused by name and through run_action;
- a key without memory:read is listed neither read and is refused both;
- a widget turn still reaches no memory tool, and a member's turn reads as before.

The patterns are tests/test_prd299_w1_key_reads_tasks.py (the route, real keys, real handlers) and
tests/test_f325_a_auto_never_cites_an_agents_report_from_memory.py, which stands in for the memory store at
modules.memory.unified_memory_service.get_unified_memory_service, as this file does.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.mcp_server.caller import UNKNOWN_TOOL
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

MEMORY = ("mcp:connect", "memory:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
OFFERED_HERE = ("platform_browse_memories", "platform_search_memory")
OWNER = "user:42"

PLAIN = "The shop opens at nine on Saturdays."
LEGACY = "Deliveries come on Tuesdays."
LIMITED = "The finance team's payment terms are 30 days."
PRIVATE = "My own note: ask about the rent rise."
RULE = "Always sign letters from the shop, not from me."
AGENTS = "The recruiter kept the chef's salary hopes."
THEIRS = "Another workspace's opening hours."


def _row(memory_id, memory, **metadata):
    return {"id": memory_id, "memory": memory, "metadata": metadata, "score": 0.9, "created_at": "2026-12-01"}


class _Memories:
    """The memory store: each workspace's tier and each agent's, every read it was asked for, and the
    standing-rules read (a scroll for the owner's rows)."""

    is_durable_configured = True

    def __init__(self, tiers):
        self.tiers = tiers
        self.reads = []
        self.limits = []
        self.rule_reads = []
        self._durable = self

    async def search_long_term(self, workspace_id, query, agent_id=None, limit=10):
        self.reads.append((str(workspace_id), agent_id))
        self.limits.append(limit)
        return [dict(row) for row in self.tiers.get((str(workspace_id), agent_id), [])]

    async def get_all_memories(self, workspace_id, agent_id=None, limit=20):
        return await self.search_long_term(workspace_id, "", agent_id, limit)

    @staticmethod
    def namespace(workspace_id):
        return NS(resolve=lambda agent_id: f"mem:{workspace_id}")

    async def get_where_any(self, namespace, any_of, limit=100, where=None):
        self.rule_reads.append(namespace)
        owner = (where or {}).get("metadata.owner")
        return [dict(row) for row in self.tiers.get((namespace[len("mem:"):], None), [])
                if row["metadata"].get("owner") == owner]


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _an_agent(new_session, ws):
    s = new_session()
    try:
        agent = s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                               "VALUES ('Recruiter', 'custom', CAST(:w AS uuid), 'active') RETURNING id"),
                          {"w": ws}).scalar()
        s.commit()
        return agent
    finally:
        s.close()


@pytest.fixture
def memory(new_session, monkeypatch):
    from modules.memory import unified_memory_service

    ws, other = make_workspace(new_session, "prd299-memory"), make_workspace(new_session, "prd299-memory-other")
    agent = _an_agent(new_session, ws)
    store = _Memories({
        (ws, None): [_row("m-plain", PLAIN, scope="workspace"), _row("m-legacy", LEGACY),
                     _row("m-limited", LIMITED, audience=["finance"]),
                     _row("m-private", PRIVATE, scope="private", owner=OWNER),
                     _row("m-rule", RULE, scope="private", owner=OWNER, stated_by="owner")],
        (ws, agent): [_row("m-agent", AGENTS)],
        (other, None): [_row("m-theirs", THEIRS)],
    })
    monkeypatch.setattr(unified_memory_service, "get_unified_memory_service", lambda: store)
    key = mint_server_key(new_session, ws, MEMORY)
    yield NS(ws=ws, other=other, agent=agent, store=store, key=key["key"], client=route_client(monkeypatch))
    drop_workspace(new_session, ws)
    drop_workspace(new_session, other)


def _call(memory, name, arguments=None, key=None):
    reply = call_tool(memory.client, key or memory.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _never_shown(answer):
    shown = str(answer)
    return not any(text_ in shown for text_ in (LIMITED, PRIVATE, RULE, AGENTS, THEIRS))


def test_a_key_searches_only_its_workspaces_shared_memories(memory):
    found = _call(memory, "platform_search_memory", {"query": "shop"})
    assert [row["memory"] for row in found["results"]] == [PLAIN, LEGACY]
    assert (found["total"], found["global_count"], found["agent_count"]) == (2, 2, 0)
    assert _never_shown(found)
    via_run = _call(memory, "run_action", {"action": "platform_search_memory", "params": {"query": "shop"}})
    assert [row["memory"] for row in via_run["results"]] == [PLAIN, LEGACY] and _never_shown(via_run)
    assert memory.store.reads == [(memory.ws, None), (memory.ws, None)]       # no agent's tier, no other workspace


def test_a_key_browses_only_its_workspaces_shared_memories(memory):
    browsed = _call(memory, "platform_browse_memories")
    assert [row["content"] for row in browsed["memories"]] == [PLAIN, LEGACY] and browsed["total"] == 2
    assert not any(row.get("standing_rule") for row in browsed["memories"]) and _never_shown(browsed)
    searched = _call(memory, "run_action", {"action": "platform_browse_memories", "params": {"query": "shop"}})
    assert [row["content"] for row in searched["memories"]] == [PLAIN, LEGACY] and _never_shown(searched)
    assert set(memory.store.reads) == {(memory.ws, None)}


def test_a_browse_asks_the_store_for_a_page_at_most(memory):
    from modules.tools.discovery.handlers_search import BROWSE_DEFAULT, BROWSE_MAX

    _call(memory, "platform_browse_memories", {"limit": 10_000_000})
    _call(memory, "platform_browse_memories")
    assert memory.store.limits == [BROWSE_MAX, BROWSE_DEFAULT] == [200, 20]


def test_a_keys_turn_reads_no_persons_standing_rules(new_session, memory):
    """The route passes no person (caller_context None); the handler reads none even when one is named."""
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_search import browse_memories

    s = new_session()
    try:
        with turn_surface(SERVER_KEY, MEMORY):
            browsed = asyncio.run(browse_memories(s, UUID(memory.ws), {"_driving_user_id": 42}))
    finally:
        s.close()
    assert [row["content"] for row in browsed["memories"]] == [PLAIN, LEGACY] and _never_shown(browsed)
    assert memory.store.rule_reads == []


def test_memory_stats_is_left_out(memory):
    by_name = call_tool(memory.client, memory.key, "platform_get_memory_stats")
    assert (by_name["isError"], tool_text(by_name)) == (True, UNKNOWN_TOOL)
    via_run = call_tool(memory.client, memory.key, "run_action", {"action": "platform_get_memory_stats"})
    assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL)
    listed = {tool["name"] for tool in list_tools(memory.client, memory.key, list_all=True)}
    assert set(OFFERED_HERE) <= listed and "platform_get_memory_stats" not in listed
    assert memory.store.reads == []


def test_a_key_without_memory_read_is_listed_neither_and_refused_both(new_session, memory):
    board = mint_server_key(new_session, memory.ws, BOARD_ONLY)["key"]
    listed = {tool["name"] for tool in list_tools(memory.client, board, list_all=True)}
    assert listed.isdisjoint(OFFERED_HERE)
    for name in OFFERED_HERE:
        by_name = call_tool(memory.client, board, name, {"query": "shop"})
        assert (by_name["isError"], tool_text(by_name)) == (True, SERVER_KEY_REFUSAL), name
        via_run = call_tool(memory.client, board, "run_action", {"action": name, "params": {"query": "shop"}})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
    assert memory.store.reads == []


def test_a_widget_turn_still_reaches_no_memory_tool():
    """Stays as it was: no widget key scope grants a memory tool (core.security.widget_scopes)."""
    from core.security.widget_scopes import SCOPE_TOOLS, widget_may_call

    every_scope = (*SCOPE_TOOLS, "memory:read")
    for name in (*OFFERED_HERE, "platform_get_memory_stats"):
        assert not widget_may_call(name, every_scope), name


def test_a_members_turn_reads_as_before(new_session, memory):
    """Stays as it was: off a key's turn the search reads the agents' tiers and the browse gives the
    asking person's standing rules first."""
    from modules.tools.discovery.handlers_search import browse_memories, search_memory

    s = new_session()
    try:
        found = asyncio.run(search_memory(s, UUID(memory.ws), {"query": "shop"}))
        browsed = asyncio.run(browse_memories(s, UUID(memory.ws), {"_driving_user_id": 42}))
    finally:
        s.close()
    assert (memory.ws, memory.agent) in memory.store.reads
    assert AGENTS in [row["memory"] for row in found["results"]] and found["agent_count"] == 1
    assert browsed["memories"][0]["content"] == RULE and browsed["memories"][0]["standing_rule"] is True
